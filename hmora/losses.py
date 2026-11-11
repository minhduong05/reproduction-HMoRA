"""Float32 entropy; padding is excluded before every statistic."""
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def entropy(p):
    p = p.float()
    return -(p * p.clamp_min(1e-9).log()).sum(-1)


def valid_rows(p, mask=None):
    p = p.reshape(-1, p.shape[-1]).float()
    if mask is not None:
        p = p[mask.reshape(-1).bool()]
    if p.shape[0] == 0:
        raise ValueError("Cannot compute routing statistics on an empty mask")
    return p


def cgjs_loss(p, mask=None, gamma_b=1.0, gamma_c=0.4, semantics="paper"):
    if semantics == "official":
        # Preserve source dtype and log(p + 1e-9), including bf16 reductions.
        p = p.reshape(-1, p.shape[-1])
        if mask is not None:
            weights = mask.reshape(-1).to(p.dtype)
            count = weights.sum()
            if count == 0:
                raise ValueError("Cannot compute routing statistics on an empty mask")
            p = p * weights[:, None]
            m = p.sum(0) / count
        elif len(p):
            m = p.mean(0)
        else:
            raise ValueError("Cannot compute routing statistics on an empty mask")
        scale = p.new_tensor(p.shape[-1]).log()
        ceiling, floor = gamma_b * scale, gamma_c * scale
        balance = -(m * (m + 1e-9).log()).sum()
        balance = balance.clamp(max=ceiling)
        certainty = -(p * (p + 1e-9).log()).sum(-1)
        certainty = certainty.clamp(min=floor)
        certainty = (certainty * weights).sum() / count if mask is not None else certainty.mean()
        return F.relu((ceiling - floor) - (balance - certainty)) / scale
    p = valid_rows(p, mask)
    scale = math.log(p.shape[-1])
    balance = entropy(p.mean(0)).clamp(max=gamma_b * scale)
    per_sample = entropy(p)
    # Eq. 11 clamps the mean; the repository clamps each example before mean.
    certainty = (per_sample.mean().clamp(min=gamma_c * scale) if semantics == "paper"
                 else per_sample.clamp(min=gamma_c * scale).mean())
    return F.relu((gamma_b - gamma_c) * scale - balance + certainty) / scale


def balance_loss(p, gate, top_k, mask=None):
    p = valid_rows(p, mask)
    gate = valid_rows(gate, mask)
    indices = gate.topk(top_k, dim=-1).indices
    freq = F.one_hot(indices, p.shape[-1]).float().sum(1).mean(0) / top_k
    return p.shape[-1] * (freq.detach() * p.mean(0)).sum()


def auxiliary(p, cfg, mask=None, gate=None):
    if cfg.aux == "none":
        return p.sum() * 0
    if cfg.aux == "balance":
        return balance_loss(p, p if gate is None else gate, cfg.top_k, mask)
    return cgjs_loss(p, mask, cfg.gamma_b if cfg.aux == "cgjs" else 1.0,
                     cfg.gamma_c if cfg.aux == "cgjs" else 0.0, cfg.semantics)


def causal_lm_loss(logits, labels, smoothing=0.1, chunk_size=128):
    """Exact token-mean CE, with bounded FP32 softmax workspace.

    Ignore prompt/padding BEFORE casting/gathering vocabulary rows. Recompute
    only the pure CE operation during backward, never the backbone or routers.
    Chunk sums are divided by the global valid-token count, not chunk means.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    count = (labels[:, 1:] != -100).sum()
    if not count:
        raise ValueError("Batch contains no target tokens after shifting")

    def chunk_sum(row_logits, positions, targets):
        return F.cross_entropy(row_logits.index_select(0, positions).float(),
                               targets, reduction="sum", label_smoothing=smoothing)

    total = logits.new_zeros((), dtype=torch.float32)
    for row in range(labels.shape[0]):
        shifted = labels[row, 1:]
        positions = torch.nonzero(shifted != -100, as_tuple=True)[0]
        for start in range(0, positions.numel(), chunk_size):
            selected = positions[start:start + chunk_size]
            targets = shifted.index_select(0, selected)
            if torch.is_grad_enabled() and logits.requires_grad:
                part = checkpoint(chunk_sum, logits[row], selected, targets,
                                  use_reentrant=False, preserve_rng_state=False)
            else:
                part = chunk_sum(logits[row], selected, targets)
            total = total + part
    return total / count
