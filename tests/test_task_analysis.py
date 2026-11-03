import pytest
import torch
from hmora.task_analysis import pair_statistics
from hmora.config import AdapterConfig
from hmora.routing import HybridRouter


def test_mep_aggregation_distinguishes_collapse_from_balance():
    p = torch.tensor([[.6, .4, 0, 0]] * 10 + [[0, 0, .6, .4]] * 10)
    r = pair_statistics(p, ["a"] * 10 + ["b"] * 10)
    assert r["table12_activation_proportion"] == [.25] * 4
    assert r["table13_fraction_tasks"]["1.0"] == 1.
    assert len(r["tables14_15_main_pair_groups"]) == 2
    collapsed = pair_statistics(p[:10].repeat(2, 1), ["a"] * 10 + ["b"] * 10)
    assert len(collapsed["tables14_15_main_pair_groups"]) == 1
    assert collapsed["table13_fraction_tasks"]["1.0"] == 1.


def test_disable_only_task_auxiliary_and_enable_task_balance():
    cfg = AdapterConfig(experts=4, rank=2, task_heads=4, dropout=0., task_only=True, task_aux="none")
    r = HybridRouter(16, 16, 0, 2, cfg)
    h = torch.randn(12, 16)
    r.set_task(h)
    assert r.task_loss().item() == 0.
    cfg.task_aux = "balance"
    assert r.task_loss().item() > 0.


def test_effective_batch_aux_differs_from_mean_single_example_aux():
    from hmora.losses import cgjs_loss
    balanced = torch.eye(4)
    joint = cgjs_loss(balanced)
    separate = torch.stack([cgjs_loss(p[None]) for p in balanced]).mean()
    assert joint.item() == pytest.approx(0.)
    assert separate.item() == pytest.approx(1.)
