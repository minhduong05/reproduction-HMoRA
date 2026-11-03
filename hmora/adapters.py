import math
import torch
import torch.nn.functional as F
from torch import nn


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
            delta = flat.new_zeros(flat.shape[0], self.out_features)
            # Actual sparse dispatch: do not evaluate an expert on unassigned tokens.
            # Soft routing intentionally dispatches all tokens to all experts.
            for i in range(self.e):
                rows = torch.where(gate[:, i] != 0)[0]
                if rows.numel():
                    a = self.lora_a[0 if self.shared_a else i]
                    y = F.linear(F.linear(flat[rows], a), self.lora_b[i])
                    delta = delta.index_add(0, rows, y * gate[rows, i, None])
            delta = delta.reshape(*x.shape[:-1], self.out_features)
        return residual + (delta * self.scaling).to(residual.dtype)
