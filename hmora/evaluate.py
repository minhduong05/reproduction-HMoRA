import json
from pathlib import Path
import torch
from .data import JsonlDataset, encode_source, wrap_prompt
from .benchmarks import LETTERS, SPECS, score_predictions
from .config import write_json


@torch.no_grad()
def evaluate_benchmark(model, tokenizer, path, batch_size=4, max_length=1024,
                       prompt_style="official_eval_human", predictions_path=None, num_choices=None, calibration_bins=0):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    ds = JsonlDataset(path)
    predictions = []
    try:
        for start in range(0, len(ds), batch_size):
            rows = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
            sources = [r["source"] for r in rows]
            tokens = encode_source(tokenizer, [wrap_prompt(s, prompt_style) for s in sources], max_length).to(device)
            task = encode_source(tokenizer, sources, max_length).to(device)
            outputs = model(tokens.input_ids, tokens.attention_mask, task.input_ids, task.attention_mask)
            # Supports both left padding (official) and right padding (paper).
            positions = torch.arange(tokens.input_ids.shape[1], device=device)
            last = positions.expand_as(tokens.attention_mask).masked_fill(tokens.attention_mask == 0, -1).max(1).values
            logits = outputs.logits[torch.arange(len(rows), device=device), last]
            for i, row in enumerate(rows):
                ids = [tokenizer.encode(ch, add_special_tokens=False) for ch in LETTERS[:num_choices or row["num_choices"]]]
                if any(len(v) != 1 for v in ids):
                    raise ValueError("Letter-logit evaluation requires single-token option labels for this tokenizer")
                scores = logits[i, [v[0] for v in ids]].float()
                predictions.append({**row, "prediction": int(scores.argmax()), "scores": scores.cpu().tolist()})
            model.clear()
    finally:
        model.clear()
        model.train(was_training)
    if predictions_path:
        path = Path(predictions_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in predictions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = score_predictions(predictions)
    if calibration_bins:
        from .telemetry import calibration_metrics
        result['calibration'] = calibration_metrics(predictions, calibration_bins)
    return result


def evaluate_suite(model, tokenizer, root, split="validation", out_dir=None, **kwargs):
    results = {}
    for name in SPECS:
        path = Path(root) / split / f"{name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing benchmark {path}; all seven are required for checkpoint selection")
        options = dict(kwargs)
        if model.adapter_config.semantics == "official":
            options["max_length"] = None  # public evaluator does not truncate
            options["num_choices"] = 10 if name == "mmlu_pro" else 5 if name == "commonsenseqa" else 4
        results[name] = evaluate_benchmark(model, tokenizer, path, predictions_path=(
            Path(out_dir) / f"{name}.jsonl" if out_dir else None), **options)
        results[name]["selection_accuracy"] = results[name]["macro_accuracy" if name in {"mmlu", "mmlu_pro"} else "accuracy"]
    results["average_accuracy"] = sum(r["selection_accuracy"] for r in results.values()) / len(SPECS)
    if out_dir:
        write_json(Path(out_dir) / "metrics.json", results)
    return results
