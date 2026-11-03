"""Collect routing diagnostics and aggregate independently trained seeds."""
from pathlib import Path
import json
import math
import statistics
import torch
from .config import write_json
from .data import JsonlDataset, encode_source, wrap_prompt
from .benchmarks import SPECS


def summarize_runs(paths, output):
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if any(r.get("test") is None for r in runs):
        raise ValueError("These runs have no test metrics. Evaluate official last checkpoints before summarizing accuracies.")
    seeds = [r["seed"] for r in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Repeated seeds: refuse to treat same seed as independent runs")
    result = {"n_seeds": len(runs), "seeds": seeds, "files": list(map(str, paths)), "metrics": {}}
    for name in [*SPECS, "average_accuracy"]:
        vals = [r["test"][name] if name == "average_accuracy" else r["test"][name]["selection_accuracy"] for r in runs]
        result["metrics"][name] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else None,
                                   "values": vals}
    write_json(output, result)
    return result


@torch.no_grad()
def collect_routing(model, tokenizer, path, output, limit=100, max_length=1024, style="official_eval_human"):
    model.eval()
    device = next(model.parameters()).device
    ds = JsonlDataset(path)
    records = []
    # Preserve joint marginal distribution across samples rather than average
    # per-sample marginal entropies (which would lose the balancing signal).
    totals = {}
    for i in range(min(limit, len(ds))):
        row = ds[i]
        ids = encode_source(tokenizer, [wrap_prompt(row["source"], style)], max_length).to(device)
        task = encode_source(tokenizer, [row["source"]], max_length).to(device)
        model(ids.input_ids, ids.attention_mask, task.input_ids, task.attention_mask)
        record = {"index": i, "subject": row.get("subject"), "routers": {}}
        for key, router in model.routers.items():
            stats = router.statistics(ids.attention_mask)
            record["routers"][key] = stats
            for branch in ["token", "task", "gate"]:
                if branch in stats:
                    v = stats[branch]
                    total = totals.setdefault(f"{key}/{branch}", {"n": 0, "entropy_sum": 0.0,
                                                       "p_sum": [0.0] * model.adapter_config.experts})
                    total["n"] += v["n"]
                    total["entropy_sum"] += v["mean_entropy"] * v["n"]
                    total["p_sum"] = [a + b * v["n"] for a, b in zip(total["p_sum"], v["mean_probability"])]
        records.append(record)
        model.clear()
    summary = {}
    for key, total in totals.items():
        marginal = [p / total["n"] for p in total["p_sum"]]
        summary[key] = {"mean_entropy": total["entropy_sum"] / total["n"],
                        "marginal_entropy": -sum(p * math.log(max(p, 1e-9)) for p in marginal),
                        "mean_probability": marginal, "n": total["n"]}
    write_json(output, {"input": str(path), "n_examples": len(records), "summary": summary, "examples": records})


def plot_routing(path, output):
    import matplotlib.pyplot as plt
    data = json.loads(Path(path).read_text(encoding="utf-8"))["summary"]
    keys = list(data)
    fig, ax = plt.subplots(figsize=(max(10, len(keys) * .12), 5))
    ax.plot([data[k]["mean_entropy"] for k in keys], label="Mean entropy: uncertainty")
    ax.plot([data[k]["marginal_entropy"] for k in keys], label="Marginal entropy: balance")
    ax.set(xlabel="Router / branch (decoder order)", ylabel="Entropy (nats)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
