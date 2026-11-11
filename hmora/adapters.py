import math
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def sparse_expert_delta(flat, gate, lora_a, lora_b, shared_a):
    """Pure expert math: no dropout, router cache, hooks or mutable state.

    Rematerialize this operation in backward instead of retaining one
    selected-token x output-width tensor per expert and projection.
    """
    delta = flat.new_zeros(flat.shape[0], lora_b.shape[1])
    for i in range(gate.shape[-1]):
        rows = torch.where(gate[:, i] != 0)[0]
        if rows.numel():
            a = lora_a[0 if shared_a else i]
            y = F.linear(F.linear(flat[rows], a), lora_b[i])
            delta = delta.index_add(0, rows, y * gate[rows, i, None])
    return delta


class AdapterLinear(nn.Module):
    """Frozen dense projection plus single LoRA or a mixture of low-rank experts."""
    def __init__(self, base, cfg, router=None, single=False):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        # Transformers accesses .weight on some projection paths.
        self.router = router
        self.single = single
        self.cfg = cfg
        self.dropout = nn.Dropout(cfg.dropout)
        self.e = 1 if single else cfg.experts
        self.shared_a = cfg.hydra and not single
        self.lora_a = nn.Parameter(torch.empty(1 if self.shared_a else self.e, cfg.rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.e, self.out_features, cfg.rank))
        for a in self.lora_a:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.scaling = {"none": 1.0, "lora": cfg.lora_alpha / cfg.rank,
                        "rslora": cfg.lora_alpha / math.sqrt(cfg.rank)}[cfg.scaling]

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        gate = self.router(x) if not self.single and self.cfg.semantics == "official" else None
        residual = self.base(x)
        z = self.dropout(x).to(self.lora_a.dtype)
        if self.single:
            delta = F.linear(F.linear(z, self.lora_a[0]), self.lora_b[0])
        elif self.cfg.semantics == "official":
            # Authors project all experts densely, gate rank channels, then apply B.
            gate = gate.to(z.dtype)
            a = self.lora_a.reshape(-1, self.in_features)
            hidden = F.linear(z, a)
            shape = (*z.shape[:-1], self.e, self.cfg.rank)
            hidden = hidden.unsqueeze(-2).expand(shape) if self.shared_a else hidden.reshape(shape)
            hidden = (hidden * gate.unsqueeze(-1)).reshape(*z.shape[:-1], -1)
            b = self.lora_b.permute(1, 0, 2).reshape(self.out_features, -1)
            delta = F.linear(hidden, b)
        else:
            gate = self.router(x).reshape(-1, self.e).to(z.dtype)
            flat = z.reshape(-1, self.in_features)
            # Actual sparse dispatch: do not evaluate an expert on unassigned tokens.
            # Soft routing intentionally dispatches all tokens to all experts.
            args = (flat, gate, self.lora_a, self.lora_b, self.shared_a)
            if torch.is_grad_enabled() and any(t.requires_grad for t in args[:4]):
                # Routing/dropout have already run once outside this pure function.
                # Non-reentrant checkpoint also supports telemetry's autograd.grad.
                delta = checkpoint(sparse_expert_delta, *args,
                                   use_reentrant=False, preserve_rng_state=False)
            else:
                delta = sparse_expert_delta(*args)
            delta = delta.reshape(*x.shape[:-1], self.out_features)
        return residual + (delta * self.scaling).to(residual.dtype)
