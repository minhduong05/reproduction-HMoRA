"""Offline checks for public README/run_train profiles."""
import json
from pathlib import Path
import runpy
import torch
import pytest
from hmora.config import AdapterConfig, load_config
from hmora.data import OfficialSFTCollator, training_dataset
from hmora.official_data import format_training_row, prepare_official_multitask
from hmora.train import train, build_model, parameter_groups


def local_tokenizer(root):
    # Reuse the tiny offline model factory, never download a pretrained model.
    factory = runpy.run_path(str(Path(__file__).with_name("test_pipeline.py")))["make_local_model"]
    return factory(root)


def test_official_profiles_are_the_published_commands():
    readme = load_config("configs/official_readme.yaml")
    run = load_config("configs/official_run_train.yaml")
    alias = load_config("configs/hmora_official_semantics.yaml")
    assert readme == alias
    a = readme["adapter"]
    assert (a["epsilon"], a["mu"], a["gamma_b"], a["gamma_c"], a["aux_weight"], a["eta_b"]) == (2, 0, .98, .5, .005, 1.2)
    assert a["single_modules"] == ["o_proj", "down_proj"]
    assert all(a[k] for k in ["hydra", "share_qkv", "share_up_gate", "use_task"])
    assert a["scaling"] == "rslora" and a["semantics"] == "official"
    assert run["adapter"] == a
    for cfg, batch, accum, steps, epochs in [(readme, 1, 12, 10000, 1), (run, 8, 2, 100000, 2)]:
        t = cfg["training"]
        assert (t["batch_size"], t["accumulation_steps"], t["max_steps"], t["num_epochs"]) == (batch, accum, steps, epochs)
        assert t["lr"] == 5e-5 and t["max_grad_norm"] is None
        assert t["implementation"] == "official" and t["checkpoint_selection"] == "last"


def test_official_collator_matches_pair_tokenization_and_left_padding(tmp_path):
    tok = local_tokenizer(tmp_path / "base")
    tok.padding_side = "left"
    rows = [{"source": "Question ?", "target": "yes"}, {"source": "Question one two three ?", "target": "no"}]
    from hmora.data import wrap_prompt
    expected = tok([wrap_prompt(r["source"]) for r in rows], [r["target"] + "<|endoftext|>" for r in rows],
                   padding=True, truncation=True, max_length=64, return_token_type_ids=True,
                   add_special_tokens=False, return_tensors="pt")
    batch = OfficialSFTCollator(tok, 64)(rows)
    labels = expected.input_ids.clone()
    labels[expected.token_type_ids == 0] = -100
    assert torch.equal(batch["input_ids"], expected.input_ids)
    assert torch.equal(batch["labels"], labels)
    assert batch["attention_mask"][0, 0] == 0
    assert batch["task_attention_mask"][0, 0] == 0
    assert batch["input_ids"].shape[1] <= 64
    assert OfficialSFTCollator(tok, 30)(rows)["input_ids"].shape[1] <= 30


def test_official_training_stops_at_epoch_limit_without_benchmarks(tmp_path):
    local_tokenizer(tmp_path / "base")
    path = tmp_path / "train.jsonl"
    rows = [{"source": "Question one ?", "target": "yes" if i % 2 else "no"} for i in range(5)]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    cfg = {"model": {"name": str(tmp_path / "base"), "revision": "local"}, "device": "cpu", "precision": "fp32",
           "seed": 42, "adapter": {"experts": 4, "rank": 2, "task_heads": 4, "semantics": "official", "dropout": 0.},
           "output": str(tmp_path / "run"), "data": {"train": str(path), "max_length": 64},
           "training": {"implementation": "official", "checkpoint_selection": "last", "lr": .001,
                        "max_steps": 10, "num_epochs": 1, "batch_size": 2, "accumulation_steps": 2, "warmup_steps": 0}}
    model, tok, _ = build_model(cfg)
    assert tok.padding_side == "left"
    assert all(g["weight_decay"] == .01 for g in parameter_groups(model, .001, .01))
    assert train(cfg) is None
    result = json.loads((tmp_path / "run/result.json").read_text())
    assert result["completed_steps"] == 1  # 3 microbatches, one full accumulation
    assert result["test"] is None
    assert not (tmp_path / "run/best").exists()
    # Match the upstream strict '>' stopping condition when enough epochs exist.
    cfg["output"] = str(tmp_path / "maxsteps")
    cfg["training"].update(max_steps=1, num_epochs=3)
    train(cfg)
    result = json.loads((tmp_path / "maxsteps/result.json").read_text())
    assert result["completed_steps"] == 2


def test_official_multitask_keeps_numeric_arc_targets_and_boolq_format():
    arc = format_training_row("arc-e", {"question": "q", "choices": {"text": ["x", "y"], "label": ["1", "2"]}, "answerKey": "2"})
    assert arc["target"] == "2" and "B. y" in arc["source"]
    boolq = format_training_row("boolq", {"question": "q", "answer": True, "passage": "unused"})
    assert boolq["target"] == "A" and "unused" not in boolq["source"]


def test_official_multitask_preparation(tmp_path, monkeypatch):
    import datasets
    from hmora.official_data import TASKS
    raw = {
        "arc-e": {"question": "q", "choices": {"text": ["x", "y"], "label": ["A", "B"]}, "answerKey": "A"},
        "boolq": {"question": "q", "answer": False},
        "obqa": {"question_stem": "q", "choices": {"text": ["x", "y"], "label": ["A", "B"]}, "answerKey": "B"},
        "piqa": {"goal": "g", "sol1": "x", "sol2": "y", "label": 1}}
    raw["arc-c"] = raw["arc-e"]
    sources = {}
    for task in TASKS:
        p = tmp_path / f"{task}.parquet"
        p.write_bytes(task.encode())
        sources[task] = str(p)
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, data_files, **kw: [raw[Path(data_files[0]).stem]])
    out = tmp_path / "train.jsonl"
    prepare_official_multitask(sources, out)
    assert len(training_dataset(out)) == 5
    first = out.read_bytes()
    prepare_official_multitask(sources, out)
    assert out.read_bytes() == first


def test_evaluator_uses_final_real_token_with_left_padding(tmp_path):
    from types import SimpleNamespace
    from hmora.evaluate import evaluate_benchmark
    tok = local_tokenizer(tmp_path / "base")
    tok.padding_side = "left"
    class PositionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
        def clear(self):
            pass
        def forward(self, ids, mask, *args):
            logits = torch.zeros(*ids.shape, len(tok))
            logits[..., tok.convert_tokens_to_ids("B")] = 1
            # Both examples end with '?'; only its logits favor A.
            logits[..., tok.convert_tokens_to_ids("A")] = (ids == tok.convert_tokens_to_ids("?")).float() * 2
            return SimpleNamespace(logits=logits)
    path = tmp_path / "eval.jsonl"
    rows = [{"source": s, "num_choices": 2, "answer": 0, "subject": "s"}
            for s in ["Question ?", "Question one two three ?"]]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert evaluate_benchmark(PositionModel(), tok, path, batch_size=2, prompt_style="plain")["accuracy"] == 1.


def test_task_router_uses_its_own_entropy_thresholds():
    from hmora.routing import HybridRouter
    from hmora.losses import cgjs_loss
    cfg = AdapterConfig(experts=4, task_only=True, semantics="official", gamma_b=.98, gamma_c=.5,
                        task_gamma_b=.7, task_gamma_c=.1)
    router = HybridRouter(16, 16, 0, 2, cfg)
    router.task_p = torch.full((12, 4), .25)
    torch.testing.assert_close(router.task_loss(), cgjs_loss(router.task_p, gamma_b=.7, gamma_c=.1, semantics="official"))


def test_official_trainer_sums_microbatch_gradients(tmp_path, monkeypatch):
    from hmora.data import seed_everything
    from hmora.losses import causal_lm_loss
    local_tokenizer(tmp_path / "base")
    rows = [{"source": "Question ?", "target": target} for target in ["yes", "no"]]
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    cfg = {"model": {"name": str(tmp_path / "base"), "revision": "local"}, "device": "cpu", "precision": "fp32",
           "seed": 42, "adapter": {"experts": 4, "rank": 2, "use_task": False, "semantics": "official", "dropout": 0., "aux": "none"},
           "output": str(tmp_path / "run"), "data": {"train": str(path), "max_length": 64},
           "training": {"implementation": "official", "checkpoint_selection": "last", "lr": .001,
                        "max_steps": 10, "num_epochs": 1, "batch_size": 1, "accumulation_steps": 2, "warmup_steps": 0}}
    seed_everything(42)
    reference, tok, _ = build_model(cfg)
    reference.train()
    for row in rows:
        batch = OfficialSFTCollator(tok, 64)([row])
        batch.pop("sources")
        labels = batch.pop("labels")
        causal_lm_loss(reference(**batch).logits, labels, .1).backward()
        reference.clear()
    key = "backbone.model.layers.0.self_attn.q_proj.lora_b"
    expected = dict(reference.named_parameters())[key].grad.clone()
    assert expected.abs().sum() > 0
    captured = []
    original_step = torch.optim.AdamW.step
    def step(optimizer, *args, **kwargs):
        # Capture the same parameter by optimizer traversal order, not its value
        # after Adam normalizes the first update.
        params = [p for g in optimizer.param_groups for p in g["params"]]
        reference_params = [p for g in parameter_groups(reference, .001, .01) for p in g["params"]]
        target = dict(reference.named_parameters())[key]
        index = next(i for i, p in enumerate(reference_params) if p is target)
        captured.append(params[index].grad.clone())
        return original_step(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    train(cfg)
    assert len(captured) == 1
    torch.testing.assert_close(captured[0], expected, rtol=1e-5, atol=1e-7)
