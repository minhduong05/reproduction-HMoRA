import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from hmora.config import AdapterConfig
from hmora.data import SFTCollator
from hmora.benchmarks import SPECS
from hmora.train import train


def make_local_model(root):
    words = ["[UNK]", "[PAD]", "[EOS]", "?", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
             "Question", "Answer", ":", "one", "two", "three", "four", "yes", "no", "."]
    tokenizer = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    tok.save_pretrained(root)
    torch.manual_seed(123)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(words), hidden_size=32, intermediate_size=64,
                        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
    model.save_pretrained(root)
    return tok


def test_collator_masks_prompt_and_padding(tmp_path):
    tok = make_local_model(tmp_path / "base")
    batch = SFTCollator(tok, 50, 10, "plain")([{"source": "Question ?", "target": "yes"},
                                                            {"source": "Question one two ?", "target": "no"}])
    assert (batch["labels"][0, :2] == -100).all()
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    assert batch["task_input_ids"].shape[1] == 4
    assert batch["labels"][0, 2].item() == tok.encode("yes")[0]


def test_prepare_flan_real_source_names_and_mixture_quotas(tmp_path, monkeypatch):
    from hmora.data import prepare_flan, JsonlDataset
    from collections import Counter
    import datasets
    rows = [{"source": "Question?", "target": "yes", "task_source": name, "split": "train", "task_name": name}
            for name in ["P3", "Flan2021", "NIv2", "CoT"]]
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: rows)
    prepare_flan(tmp_path, "mock-commit", seed=42, rows=1000)
    ds = JsonlDataset(tmp_path / "train.jsonl")
    assert len(ds) == 1000
    counts = Counter(ds[i]["task_source"] for i in range(len(ds)))
    assert counts == {"P3": 525, "Flan2021": 315, "NIv2": 104, "CoT": 56}
    manifest = json.loads((tmp_path / "train_manifest.json").read_text())
    assert manifest["revision"] == "mock-commit"
    assert len(manifest["sha256"]) == 64


def test_offline_end_to_end_train_select_test_and_resume(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    base = tmp_path / "base"
    make_local_model(base)
    train_file = tmp_path / "train.jsonl"
    train_file.write_text("\n".join(json.dumps({"source": "Question one ?", "target": "yes" if i % 2 else "no"}) for i in range(24)) + "\n")
    bench = tmp_path / "benchmarks"
    for split in ["validation", "test"]:
        (bench / split).mkdir(parents=True)
        for name in SPECS:
            rows = [{"source": "Question one ? Answer :", "num_choices": 4, "answer": i % 4,
                     "subject": "s1" if i % 2 else "s2"} for i in range(4)]
            (bench / split / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    cfg = {"model": {"name": str(base), "revision": "local"}, "device": "cpu", "precision": "fp32", "seed": 42,
           "adapter": {"experts": 4, "rank": 2, "task_heads": 4, "dropout": .1}, "output": str(tmp_path / "run"),
           "data": {"train": str(train_file), "benchmarks": str(bench), "max_source_length": 32,
                    "max_target_length": 8, "train_prompt": "plain", "eval_prompt": "plain"},
           "training": {"lr": .001, "max_steps": 3, "batch_size": 4, "accumulation_steps": 3,
                        "warmup_steps": 0, "eval_every": 1, "patience": 10, "eval_batch_size": 3}}
    import hmora.train as module
    original = module.save_checkpoint
    # Simulate a crash immediately AFTER writing a complete optimizer checkpoint at step 1.
    class Interrupted(RuntimeError):
        pass
    original_save = torch.save
    def interrupted_save(obj, file, *args, **kwargs):
        original_save(obj, file, *args, **kwargs)
        if str(file).endswith("training_state.pt") and obj["step"] == 1:
            raise Interrupted()
    monkeypatch.setattr(torch, "save", interrupted_save)
    import pytest
    with pytest.raises(Interrupted):
        train(cfg)
    monkeypatch.setattr(torch, "save", original_save)
    result = train(cfg, str(tmp_path / "run" / "last"))
    assert "average_accuracy" in result
    assert (tmp_path / "run" / "best" / "adapter.safetensors").is_file()
    summary = json.loads((tmp_path / "run" / "result.json").read_text())
    assert summary["completed_steps"] == 3
    # Compare resumed run to uninterrupted run at the same seed and model weights.
    from safetensors.torch import load_file
    resumed = load_file(str(tmp_path / "run" / "last" / "adapter.safetensors"))
    cfg["output"] = str(tmp_path / "uninterrupted")
    train(cfg)
    uninterrupted = load_file(str(tmp_path / "uninterrupted" / "last" / "adapter.safetensors"))
    assert resumed.keys() == uninterrupted.keys()
    assert all(torch.equal(resumed[k], uninterrupted[k]) for k in resumed)
