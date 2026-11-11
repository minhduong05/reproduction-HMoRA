"""Sparse-expert rematerialization must preserve routing, RNG and gradients."""
import copy
from contextlib import nullcontext
from unittest.mock import patch
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from hmora.adapters import AdapterLinear
from hmora.config import AdapterConfig
from hmora.routing import HybridRouter


def original_sparse_delta(flat, gate, lora_a, lora_b, shared_a):
    # Independent reference to the pre-fix, non-checkpointed implementation.
    result = flat.new_zeros(flat.shape[0], lora_b.shape[1])
    for i in range(gate.shape[-1]):
        rows = torch.where(gate[:, i] != 0)[0]
        if len(rows):
            a = lora_a[0 if shared_a else i]
            y = F.linear(F.linear(flat[rows], a), lora_b[i])
            result = result.index_add(0, rows, y * gate[rows, i, None])
    return result


def bypass_checkpoint(fn, *args, **kwargs):
    return original_sparse_delta(*args)


@pytest.mark.parametrize('hydra', [False, True])
@pytest.mark.parametrize('routing', ['topk', 'soft'])
@pytest.mark.parametrize('autocast', [False, True])
def test_rematerialized_experts_preserve_outputs_gradients_and_rng(hydra, routing, autocast):
    torch.manual_seed(27)
    cfg = AdapterConfig(experts=4, rank=3, use_task=False, dropout=.2,
                        hydra=hydra, routing=routing)
    reference = AdapterLinear(nn.Linear(16, 24), cfg, HybridRouter(16, 16, 0, 2, cfg))
    nn.init.normal_(reference.lora_b, std=.1)
    actual = copy.deepcopy(reference)
    source = torch.randn(2, 7, 16)
    results = []
    for module, optimized in [(reference, False), (actual, True)]:
        x = source.clone().requires_grad_()
        module.router.clear()
        torch.manual_seed(61)
        with nullcontext() if optimized else patch('hmora.adapters.checkpoint', bypass_checkpoint):
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
                output = module(x)
                loss = output.float().square().mean()
            grad, = torch.autograd.grad(loss, x, retain_graph=True)
            loss.backward()
        results.append((output.detach(), grad, x.grad,
                        [p.grad.clone() for p in module.parameters() if p.grad is not None],
                        torch.get_rng_state()))
    for a, b in zip(results[0][:3], results[1][:3]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(results[0][3], results[1][3]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(results[0][4], results[1][4])


def test_rematerialization_retains_less_activation_storage():
    from hmora.adapters import sparse_expert_delta
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(4)
    flat = torch.randn(32, 64, requires_grad=True)
    gate = torch.randn(32, 8).softmax(-1).requires_grad_()
    a = torch.randn(8, 4, 64, requires_grad=True)
    b = torch.randn(8, 128, 4, requires_grad=True)
    sizes = []
    for remat in [False, True]:
        saved = []
        def pack(tensor):
            saved.append(tensor.numel() * tensor.element_size())
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            if remat:
                output = checkpoint(sparse_expert_delta, flat, gate, a, b, False,
                                    use_reentrant=False, preserve_rng_state=False)
            else:
                output = original_sparse_delta(flat, gate, a, b, False)
        sizes.append(sum(saved))
        output.sum().backward()
    assert sizes[1] < sizes[0] / 2, sizes
