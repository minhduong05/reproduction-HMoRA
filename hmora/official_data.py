"""Prepare the five-task proportional mixture used by upstream train.py.

Inputs are local train-split parquet files, replacing upstream's /path/to/your/data
placeholders. Keep original row order; the mixture is shuffled once with seed 42.
"""
import json
import random
from pathlib import Path
from .benchmarks import format_row
from .config import write_json
from .data import file_sha256

TASKS = ["arc-e", "arc-c", "boolq", "obqa", "piqa"]


def format_training_row(task, row):
    if task in {"arc-e", "arc-c"}:
        source = format_row(task.replace("-", "_"), row)["source"]
        target = row["answerKey"]  # upstream keeps numeric ARC labels as targets
    elif task == "obqa":
        source = "Please choose the correct answer to the question: " + row["question_stem"] + "\nOptions:\n"
        source += "".join(f"{label}. {text}\n" for label, text in zip(row["choices"]["label"], row["choices"]["text"]))
        source += "Answer: "
        target = row["answerKey"]
    elif task == "boolq":
        source = ("Please answer the following question with true or false:\nQuestion: " + row["question"]
                  + "\nOptions:\nA. true\nB. false\nAnswer: ")
        target = "A" if row["answer"] else "B"
    elif task == "piqa":
        source = ("Below is a common task along with two possible solutions. Please select the appropriate solution to achieve the task:\n"
                  + "Task: " + row["goal"] + "\nOptions:\nA. " + row["sol1"] + "\nB. " + row["sol2"] + "\nAnswer: ")
        target = ["A", "B"][row["label"]]
    else:
        raise ValueError(task)
    return {"source": source, "target": target, "task": task}


def prepare_official_multitask(sources, output, seed=42):
    """sources maps each task to one parquet filename or a list of train shards."""
    from datasets import load_dataset
    if set(sources) != set(TASKS):
        raise ValueError(f"Supply exactly these tasks: {TASKS}")
    rows, counts, hashes = [], {}, {}
    for task in TASKS:
        files = sources[task] if isinstance(sources[task], list) else [sources[task]]
        hashes[task] = {str(p): file_sha256(p) for p in files}
        ds = load_dataset("parquet", split="train", data_files=files)
        counts[task] = len(ds)
        rows.extend(format_training_row(task, row) for row in ds)
    random.Random(seed).shuffle(rows)
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(dest.with_suffix(".manifest.json"), {"tasks": TASKS, "counts": counts, "seed": seed,
               "sampling": "proportional; concatenate all rows then shuffle once", "input_sha256": hashes,
               "sha256": file_sha256(dest)})
