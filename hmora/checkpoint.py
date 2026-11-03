from dataclasses import asdict
from pathlib import Path
import json
import torch
from safetensors.torch import save_file, load_file
from .config import write_json


def save_checkpoint(model, tokenizer, path, run_config, step, score=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tensors = {n: p.detach().cpu().contiguous().clone() for n, p in model.named_parameters() if p.requires_grad}
    # True safetensors, not torch.save under a .safetensors extension.
    save_file(tensors, str(path / "adapter.safetensors"))
    write_json(path / "checkpoint.json", {"adapter": asdict(model.adapter_config), "question_id": model.question_id,
               "full_ft": model.full_ft, "run_config": run_config, "step": step, "validation_score": score})
    tokenizer.save_pretrained(path / "tokenizer")


def restore_weights(model, path):
    tensors = load_file(str(Path(path) / "adapter.safetensors"))
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(tensors) != set(params):
        raise ValueError(f"Checkpoint key mismatch: missing={set(params)-set(tensors)}, extra={set(tensors)-set(params)}")
    with torch.no_grad():
        for name, value in tensors.items():
            params[name].copy_(value)
    model.clear()


def checkpoint_metadata(path):
    return json.loads((Path(path) / "checkpoint.json").read_text(encoding="utf-8"))
