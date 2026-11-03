import math
from dataclasses import replace
import torch
from torch import nn
from .losses import auxiliary, entropy, valid_rows


def topk_gate(probabilities, k):
    """Eq. 15: softmax -> keep top-k probabilities -> softmax (not renormalize)."""
    values, indices = probabilities.topk(k, dim=-1)
    return torch.zeros_like(probabilities).scatter(-1, indices, values.softmax(-1))


def layer_alpha(layer, count, cfg):
    denominator = max(count - 1, 1) if cfg.layer_denominator == "last_index" else count
    z = -cfg.epsilon + 2 * cfg.epsilon * layer / denominator + cfg.mu
    return z, 1 / (1 + math.exp(-max(-700, min(700, z))))


class HybridRouter(nn.Module):
    def __init__(self, input_dim, task_dim, layer, count, cfg):
        super().__init__()
        self.cfg = cfg
        self.layer = layer
        z, alpha = layer_alpha(layer, count, cfg)
        self.mode = ("token" if not cfg.use_task else "task" if cfg.task_only else
                     "token" if alpha < cfg.beta_low else "task" if alpha > cfg.beta_high else "hybrid")
        self.register_buffer("initial_alpha", torch.tensor(alpha))
        if self.mode == "hybrid" and cfg.semantics == "official":
            self.alpha_logit = nn.Parameter(torch.tensor(z))
        else:
            self.register_parameter("alpha_logit", None)
        self.dropout = nn.Dropout(cfg.dropout)
        self.token = nn.Linear(input_dim, cfg.experts) if self.mode != "task" else None
        self.task = nn.Linear(task_dim, cfg.experts) if self.mode != "token" else None
        self.clear()

    def clear(self):
        self.task_p = None
        self.token_p = None
        self.gate = None

    def set_task(self, h):
        if self.task is not None:
            logits = self.task(self.dropout(h))
            self.task_p = (logits if self.cfg.semantics == "official" else logits.float()).softmax(-1)

    def forward(self, x):
        # One cache per forward: shared QKV/up-gate receive exactly the same gates,
        # including the same dropout sample. The wrapper clears it before every call.
        if self.gate is not None:
            return self.gate
        if self.token is not None:
            logits = self.token(self.dropout(x))
            self.token_p = (logits if self.cfg.semantics == "official" else logits.float()).softmax(-1)
        if self.mode == "token":
            p = self.token_p
        else:
            if self.task_p is None:
                raise RuntimeError("Task representation was not set")
            task = self.task_p[:, None, :].expand(*x.shape[:-1], self.cfg.experts)
            if self.mode == "task":
                p = task
            else:
                alpha = self.alpha_logit.sigmoid() if self.alpha_logit is not None else self.initial_alpha
                p = alpha * task + (1 - alpha) * self.token_p
        # Matches authors' gate order: combine dense distributions, then sparsify.
        self.gate = topk_gate(p, self.cfg.top_k) if self.cfg.routing == "topk" else p
        return self.gate

    def token_loss(self, mask):
        if self.token_p is None:
            return self.initial_alpha * 0
        return auxiliary(self.token_p, self.cfg, mask, self.gate)

    def task_loss(self):
        if self.task_p is None:
            return self.initial_alpha * 0
        kind = self.cfg.task_aux
        if kind == "inherit":
            # The official package applies balance loss only to token routers.
            kind = "none" if self.cfg.aux == "balance" else self.cfg.aux
        cfg = replace(self.cfg, aux=kind,
                      gamma_b=self.cfg.gamma_b if self.cfg.task_gamma_b is None else self.cfg.task_gamma_b,
                      gamma_c=self.cfg.gamma_c if self.cfg.task_gamma_c is None else self.cfg.task_gamma_c)
        gate = topk_gate(self.task_p, cfg.top_k) if cfg.routing == "topk" else self.task_p
        return auxiliary(self.task_p, cfg, gate=gate)

    def statistics(self, mask=None):
        result = {"layer": self.layer, "mode": self.mode,
                  "alpha": float(self.alpha_logit.sigmoid().detach() if self.alpha_logit is not None else self.initial_alpha)}
        for name, p, m in [("token", self.token_p, mask), ("task", self.task_p, None), ("gate", self.gate, mask)]:
            if p is not None:
                q = valid_rows(p.detach(), m)
                result[name] = {"mean_entropy": entropy(q).mean().item(),
                                "marginal_entropy": entropy(q.mean(0)).item(),
                                "mean_probability": q.mean(0).cpu().tolist(), "n": len(q)}
        return result
