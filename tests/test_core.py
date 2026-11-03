import copy
import math
import pytest
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM
from hmora import HMoRA, AdapterConfig
from hmora.adapters import AdapterLinear
from hmora.routing import topk_gate, HybridRouter, layer_alpha
from hmora.losses import cgjs_loss, balance_loss, causal_lm_loss
from hmora.checkpoint import save_checkpoint, restore_weights
from hmora.benchmarks import disjoint_indices, score_predictions, format_row
from hmora.train import parameter_groups


torch.set_num_threads(1)


def tiny(cfg=None, layers=3):
    backbone = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=256, attention_dropout=0.0))
    cfg = cfg or AdapterConfig(experts=4, rank=2, task_heads=4, dropout=0.)
    return HMoRA(backbone, cfg, question_id=3)


def inputs():
    ids = torch.tensor([[4, 5, 6, 7], [8, 9, 10, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    task = torch.tensor([[4, 5], [8, 9]])
    return ids, mask, task, torch.ones_like(task)


def test_topk_matches_eq15_not_normalized_probabilities():
    p = torch.tensor([[.7, .2, .08, .02]], requires_grad=True)
    g = topk_gate(p, 2)
    assert torch.allclose(g[:, :2], torch.tensor([[.7, .2]]).softmax(-1))
    assert torch.equal(g[:, 2:], torch.zeros(1, 2))
    assert not torch.allclose(g[:, :2], p[:, :2] / .9)
    g[0, 0].backward()
    assert p.grad[0, 0] != 0


def test_cgjs_extremes_and_padding():
    uniform = torch.full((8, 4), .25)
    balanced_certain = torch.eye(4).repeat(2, 1)
    collapsed = torch.tensor([[1., 0, 0, 0]]).repeat(8, 1)
    assert cgjs_loss(uniform).item() == pytest.approx(.6)
    assert cgjs_loss(balanced_certain).item() == pytest.approx(0.)
    assert cgjs_loss(collapsed).item() == pytest.approx(1.)
    padded = torch.cat([balanced_certain, uniform])
    assert cgjs_loss(padded, torch.tensor([1] * 8 + [0] * 8)).item() == pytest.approx(0.)
    with pytest.raises(ValueError):
        cgjs_loss(uniform, torch.zeros(8))


def test_paper_vs_official_clipping_are_explicit():
    p = torch.cat([torch.eye(4), torch.full((4, 4), .25)])
    assert cgjs_loss(p, semantics="official") > cgjs_loss(p, semantics="paper")


def test_balance_loss_balanced_is_one():
    p = torch.eye(4)
    assert balance_loss(p, p, 1).item() == pytest.approx(1.)


@pytest.mark.parametrize("hydra", [False, True])
def test_sparse_adapter_matches_explicit_dense_sum(hydra):
    cfg = AdapterConfig(experts=4, rank=2, use_task=False, dropout=0., hydra=hydra)
    router = HybridRouter(6, 6, 0, 2, cfg)
    layer = AdapterLinear(nn.Linear(6, 5), cfg, router)
    nn.init.normal_(layer.lora_b)
    x = torch.randn(2, 3, 6)
    y = layer(x)
    gate = router.gate
    ref = layer.base(x)
    for i in range(4):
        a = layer.lora_a[0 if hydra else i]
        ref = ref + ((x @ a.T) @ layer.lora_b[i].T) * gate[:, :, i, None]
    assert torch.allclose(y, ref, atol=1e-6)
    y.sum().backward()
    assert layer.lora_b.grad.abs().sum() > 0


def test_zero_init_preserves_base_and_freezing():
    model = tiny()
    model.eval()
    ids, mask, task, tm = inputs()
    with torch.no_grad():
        reference = copy.deepcopy(model.backbone)
        for layer in reference.model.layers:
            for section in [layer.self_attn, layer.mlp]:
                for name, module in list(section.named_children()):
                    if isinstance(module, AdapterLinear):
                        setattr(section, name, module.base)
        actual = model(ids, mask, task, tm).logits
        expected = reference(input_ids=ids, attention_mask=mask).logits
    assert torch.equal(actual, expected)
    assert all(not p.requires_grad for n, p in model.named_parameters() if ".base." in n)
    assert not model.backbone.get_input_embeddings().weight.requires_grad


def test_task_representation_has_no_target_dependency():
    model = tiny()
    model.eval()
    ids, mask, task, tm = inputs()
    model(ids, mask, task, tm)
    first = {k: r.task_p.detach().clone() for k, r in model.routers.items() if r.task_p is not None}
    ids[:, -1] = 33  # alter decoder target only
    model(ids, mask, task, tm)
    assert all(torch.equal(p, model.routers[k].task_p) for k, p in first.items())


def test_gradients_reach_adapters_routers_and_task_encoder():
    torch.manual_seed(8)
    model = tiny()
    ids, mask, task, tm = inputs()
    out = model(ids, mask, task, tm)
    labels = ids.clone()
    labels[:, :2] = -100
    labels[mask == 0] = -100
    loss = causal_lm_loss(out.logits, labels) + .003 * model.auxiliary_loss(mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if "lora_b" in n)
    assert model.task_encoder.task_embedding.grad.abs().sum() > 0
    assert any(r.token is not None and r.token.weight.grad is not None and r.token.weight.grad.abs().sum() > 0 for r in model.routers.values())


def test_router_sharing_reuses_gates_and_counts_unique_routers():
    cfg = AdapterConfig(experts=4, rank=2, task_heads=4, dropout=.5, share_qkv=True, share_up_gate=True,
                        hydra=True, single_modules=["o_proj", "down_proj"])
    model = tiny(cfg)
    assert len(model.routers) == 6
    layer = model.backbone.model.layers[0]
    assert layer.self_attn.q_proj.router is layer.self_attn.k_proj.router
    model(*inputs())
    g = layer.self_attn.q_proj.router.gate
    assert g is layer.self_attn.k_proj.router.gate
    assert layer.self_attn.o_proj.single


def test_checkpoint_roundtrip(tmp_path):
    model = tiny()
    model.eval()
    # Randomize nonzero updates to test more than identity restoration.
    for n, p in model.named_parameters():
        if "lora_b" in n:
            nn.init.normal_(p, std=.02)
    expected = model(*inputs()).logits.detach().clone()
    class DummyTokenizer:
        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, DummyTokenizer(), tmp_path, {}, 4, .5)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(1.)
    restore_weights(model, tmp_path)
    assert torch.equal(expected, model(*inputs()).logits)


def test_hierarchy_thresholds_and_official_trainable_alpha():
    cfg = AdapterConfig()
    assert layer_alpha(0, 28, cfg)[1] < .2
    assert layer_alpha(27, 28, cfg)[1] > .8
    assert HybridRouter(16, 16, 0, 28, cfg).mode == "token"
    assert HybridRouter(16, 16, 27, 28, cfg).mode == "task"
    r = HybridRouter(16, 16, 18, 28, cfg)
    assert r.mode == "hybrid" and r.alpha_logit is None
    cfg.semantics = "official"
    assert HybridRouter(16, 16, 18, 28, cfg).alpha_logit.requires_grad


def test_disjoint_subsets_and_macro_accuracy():
    val, test = disjoint_indices(1221, 300, 900, 42)
    assert not set(val) & set(test)
    assert (val, test) == disjoint_indices(1221, 300, 900, 42)
    rows = [{"subject": "small", "answer": 0, "prediction": 0}]
    rows += [{"subject": "large", "answer": 0, "prediction": 1} for _ in range(9)]
    scores = score_predictions(rows)
    assert scores["macro_accuracy"] == .5 and scores["accuracy"] == .1


def test_arc_numeric_label_maps_to_displayed_letter():
    r = format_row("arc_c", {"question": "q", "choices": {"text": ["x", "y"], "label": ["1", "2"]}, "answerKey": "2"})
    assert r["answer"] == 1 and "B. y" in r["source"]


def test_loraplus_b_lr_and_no_duplicate_parameters():
    model = tiny(AdapterConfig(experts=4, rank=2, task_heads=4, eta_b=2., share_qkv=True))
    groups = parameter_groups(model, 2e-5, .01)
    assigned = [p for g in groups for p in g["params"]]
    assert len(assigned) == len({id(p) for p in assigned})
    assert {g["lr"] for g in groups} == {2e-5, 4e-5}
    assert sum(p.numel() for p in assigned) == model.counts()["trainable"]


def test_full_finetuning_has_no_adapter_and_all_base_parameters_trainable():
    source = tiny()
    backbone = Qwen2ForCausalLM(source.backbone.config)
    model = HMoRA(backbone, full_ft=True)
    assert len(model.routers) == 0 and model.task_encoder is None
    assert all(p.requires_grad for p in model.parameters())
    assert model.counts()["trainable_percent_of_base"] == pytest.approx(100.)
    ids, mask, _, _ = inputs()
    assert model(ids, mask).logits.shape == (2, 4, 64)
