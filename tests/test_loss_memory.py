"""Chunking must preserve the original masked, smoothed CE and gradients."""
import pytest
import torch
import torch.nn.functional as F
from hmora.losses import causal_lm_loss


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('smoothing', [0., .1])
def test_chunked_loss_and_gradients_match_full_ce(dtype, smoothing):
    torch.manual_seed(19)
    x = torch.randn(3, 11, 47).to(dtype).requires_grad_()
    labels = torch.randint(0, 47, (3, 11))
    labels[0, :7] = -100
    labels[1, 8:] = -100
    labels[2, :] = -100
    ref = F.cross_entropy(x[:, :-1].float().reshape(-1, 47),
                          labels[:, 1:].reshape(-1), ignore_index=-100,
                          label_smoothing=smoothing)
    expected, = torch.autograd.grad(ref, x)
    actual = causal_lm_loss(x, labels, smoothing, chunk_size=3)
    # The tracking collector queries autograd.grad before ordinary backward.
    observed, = torch.autograd.grad(actual, x, retain_graph=True)
    torch.testing.assert_close(actual, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(observed, expected, rtol=1e-6, atol=1e-7)
    actual.backward()
    torch.testing.assert_close(x.grad, expected, rtol=1e-6, atol=1e-7)
    with torch.no_grad():
        torch.testing.assert_close(causal_lm_loss(x, labels, smoothing, 3), ref,
                                   rtol=1e-6, atol=1e-6)


def test_empty_target_and_invalid_chunk_are_rejected():
    logits = torch.zeros(2, 3, 5)
    labels = torch.full((2, 3), -100)
    with pytest.raises(ValueError, match='no target'):
        causal_lm_loss(logits, labels)
    with pytest.raises(ValueError, match='positive'):
        causal_lm_loss(logits, labels, chunk_size=0)
