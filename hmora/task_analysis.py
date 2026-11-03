"""Appendix E.8: per-subject main expert pairs and activation frequencies."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random
import torch
from .benchmarks import format_row
from .config import write_json
from .data import JsonlDataset, encode_source, file_sha256

SIX_SUBJECTS = ["high_school_computer_science", "college_computer_science", "high_school_mathematics",
                "college_mathematics", "high_school_psychology", "professional_psychology"]


def prepare_task_probe(output, revision, seed=42, per_subject=100):
    from datasets import load_dataset
    data = load_dataset("cais/mmlu", "all", split="test", revision=revision)
    grouped = defaultdict(list)
    for i, row in enumerate(data):
        grouped[row["subject"]].append(i)
    if len(grouped) != 57:
        raise ValueError(f"Expected 57 MMLU subjects; got {len(grouped)}")
    selected = {}
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with open(dest, "w", encoding="utf-8") as f:
        for subject in sorted(grouped):
            indices = rng.sample(grouped[subject], per_subject)
            selected[subject] = indices
            for index in indices:
                row = format_row("mmlu", data[index])
                row["original_index"] = index
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(dest.with_suffix(".manifest.json"), {"dataset": "cais/mmlu", "revision": revision, "split": "test",
                 "seed": seed, "per_subject": per_subject, "indices": selected, "sha256": file_sha256(dest)})


def pair_statistics(probabilities, subjects, top_k=2):
    if top_k != 2:
        raise ValueError("E.8 defines expert pairs (top_k must be 2)")
    if probabilities.ndim != 2 or len(probabilities) != len(subjects) or not len(subjects):
        raise ValueError("Invalid routing matrix/subject count")
    selected = probabilities.topk(2, dim=-1).indices.tolist()
    per_subject = defaultdict(Counter)
    activations = Counter()
    for subject, pair in zip(subjects, selected):
        pair = tuple(sorted(pair))
        per_subject[subject][pair] += 1
        activations.update(pair)
    n = len(subjects)
    tasks = {}
    groups = {}
    for subject, counter in sorted(per_subject.items()):
        pair, freq = sorted(counter.items(), key=lambda v: (-v[1], v[0]))[0]
        total = sum(counter.values())
        proportion = freq / total
        tasks[subject] = {"main_expert_pair": pair, "proportion": proportion, "n": total,
                          "pair_counts": {str(k): v for k, v in sorted(counter.items())}}
        group = groups.setdefault(str(pair), {"all_tasks": 0, "recognizable_tasks": 0})
        group["all_tasks"] += 1
        group["recognizable_tasks"] += int(proportion >= .8)
    thresholds = {str(t): sum(r["proportion"] >= t for r in tasks.values()) / len(tasks) for t in [.7, .8, .9, 1.]}
    for group in groups.values():
        group["ratio"] = group["recognizable_tasks"] / group["all_tasks"]
    return {"table12_activation_proportion": [activations[i] / (2 * n) for i in range(probabilities.shape[1])],
            "table13_fraction_tasks": thresholds, "tables14_15_main_pair_groups": groups,
            "per_subject": tasks, "n_subjects": len(tasks), "n_samples": n,
            "warning": "High MEP consistency alone does not imply task differentiation; check global collapse."}


@torch.no_grad()
def collect_task_pairs(model, tokenizer, data_path, output, router_key=None, batch_size=4, max_length=1024):
    model.eval()
    candidates = [key for key, r in model.routers.items() if r.task is not None]
    if not candidates:
        raise ValueError("This checkpoint has no task router")
    router_key = router_key or candidates[-1]
    if router_key not in candidates:
        raise ValueError(f"Choose a task router from: {candidates}")
    device = next(model.parameters()).device
    router = model.routers[router_key]
    ds = JsonlDataset(data_path)
    ps, subjects = [], []
    for start in range(0, len(ds), batch_size):
        rows = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        tokens = encode_source(tokenizer, [r["source"] for r in rows], max_length).to(device)
        h = model.encode_task(tokens.input_ids, tokens.attention_mask)
        router.set_task(h)
        ps.append(router.task_p.cpu())
        subjects.extend(r["subject"] for r in rows)
        model.clear()
    matrix = torch.cat(ps)
    result = pair_statistics(matrix, subjects)
    write_json(output, {"router_key": router_key, "statistics": result,
                       "subjects": subjects, "probabilities": matrix.tolist()})


def plot_task_tsne(path, output, seed=42):
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = [i for i, s in enumerate(data["subjects"]) if s in SIX_SUBJECTS]
    if len(selected) < 4:
        raise ValueError("Probe must contain the six Figure 4 MMLU subjects")
    p = np.asarray(data["probabilities"])[selected]
    embedding = TSNE(n_components=2, random_state=seed, perplexity=min(30, len(p)-1), init="random").fit_transform(p)
    labels = [data["subjects"][i] for i in selected]
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, subject in enumerate(SIX_SUBJECTS):
        points = embedding[np.array(labels) == subject]
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], s=15, marker=["o", "o", "^", "^", "s", "s"][i],
                       label=subject.replace("_", " "), alpha=.7)
    ax.legend(fontsize=8)
    ax.set_title(f"Task-router distributions: {data['router_key']} (t-SNE seed={seed})")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
