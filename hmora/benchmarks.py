"""Fixed public labelled splits; test/validation never overlap within a benchmark."""
import json
from pathlib import Path
import random
from .config import write_json
from .data import file_sha256

LETTERS = "ABCDEFGHIJ"
SPECS = {
    "mmlu": ("cais/mmlu", "all", "validation", 300, "test", 2000),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", None, "validation", 70, "test", 2000),
    "arc_c": ("allenai/ai2_arc", "ARC-Challenge", "validation", 299, "test", 1172),
    "arc_e": ("allenai/ai2_arc", "ARC-Easy", "validation", 570, "test", 2376),
    "openbookqa": ("allenai/openbookqa", "main", "validation", 500, "test", 500),
    "swag": ("allenai/swag", "regular", "validation", 300, "validation", 2000),
    "commonsenseqa": ("tau/commonsense_qa", None, "validation", 300, "validation", 900),
}


def format_row(name, r):
    subject = name
    if name == "mmlu":
        subject = r["subject"]
        intro = f"Below is a multiple-choice question about {subject.replace('_', ' ').lower()}. Please choose the correct answer.\n"
        question, options, answer = r["question"], r["choices"], int(r["answer"])
    elif name == "mmlu_pro":
        subject = r["category"]
        # Authors' format_subject returns a leading space and preserves case.
        title = " " + subject.replace("_", " ")
        intro = f"Below is a multiple-choice question about {title}. Please choose the correct answer.\n"
        question, options, answer = r["question"], r["options"], int(r["answer_index"])
    elif name.startswith("arc_"):
        intro = "Below is a multiple-choice question. Please choose the correct answer.\n"
        question, options = r["question"], r["choices"]["text"]
        answer = r["choices"]["label"].index(r["answerKey"])
    elif name == "openbookqa":
        intro = "Please choose the correct answer to the question: "
        question, options = r["question_stem"], r["choices"]["text"]
        answer = r["choices"]["label"].index(r["answerKey"])
    elif name == "commonsenseqa":
        intro = "Below is a multiple-choice question. Please choose the correct answer.\n"
        question, options = r["question"], r["choices"]["text"]
        answer = r["choices"]["label"].index(r["answerKey"])
    elif name == "swag":
        intro = "Choose the sentence that best completes the start phrase below:\nstart phrase: "
        question = r["startphrase"]
        options, answer = [r[f"ending{i}"] for i in range(4)], int(r["label"])
    else:
        raise ValueError(name)
    if not 0 <= answer < len(options) <= len(LETTERS):
        raise ValueError(f"Invalid options/answer in {name}")
    if name in {"openbookqa", "commonsenseqa", "swag"}:
        prompt = intro + question + "\nOptions:\n" + "\n".join(f"{LETTERS[i]}. {v}" for i, v in enumerate(options)) + "\nAnswer: "
    else:
        prompt = intro + question + "\nOptions:" + "".join(f"\n{LETTERS[i]}. {v}" for i, v in enumerate(options)) + "\nAnswer: "
    return {"source": prompt, "answer": answer, "subject": subject, "num_choices": len(options)}


def disjoint_indices(n, first, second, seed):
    if first + second > n:
        raise ValueError("Not enough examples for disjoint split")
    values = list(range(n))
    random.Random(seed).shuffle(values)
    return values[:first], values[first:first + second]


def prepare_benchmarks(out_dir, revisions, seed=42):
    from datasets import load_dataset
    out = Path(out_dir)
    if set(revisions) != set(SPECS):
        raise ValueError("Supply a revision for each of the seven benchmarks")
    manifest = {"seed": seed, "subsets": {}, "note": "Reconstructed subsets; authors' row indices unavailable"}
    for name, (repo, config, vs, vn, ts, tn) in SPECS.items():
        revision = revisions[name]
        val = load_dataset(repo, config, split=vs, revision=revision)
        test = val if vs == ts else load_dataset(repo, config, split=ts, revision=revision)
        if vs == ts:
            vi, ti = disjoint_indices(len(val), vn, tn, seed)
        else:
            vi, _ = disjoint_indices(len(val), vn, 0, seed)
            ti, _ = disjoint_indices(len(test), tn, 0, seed + 1)
        for split, ds, indices, origin in [("validation", val, vi, vs), ("test", test, ti, ts)]:
            dest = out / split / f"{name}.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "w", encoding="utf-8") as f:
                for index in indices:
                    row = format_row(name, ds[index])
                    row["original_index"] = index
                    row["original_split"] = origin
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest["subsets"][f"{split}/{name}"] = {"repo": repo, "config": config, "revision": revision,
                  "fingerprint": ds._fingerprint, "original_split": origin, "indices": indices,
                  "sha256": file_sha256(dest), "count": len(indices)}
    write_json(out / "benchmark_manifest.json", manifest)


def score_predictions(rows):
    grouped = {}
    for row in rows:
        group = grouped.setdefault(row["subject"], [0, 0])
        group[0] += int(row["prediction"] == row["answer"])
        group[1] += 1
    if not grouped:
        raise ValueError("Empty predictions")
    macro = sum(correct / total for correct, total in grouped.values()) / len(grouped)
    micro = sum(a for a, _ in grouped.values()) / sum(b for _, b in grouped.values())
    return {"macro_accuracy": macro, "accuracy": micro, "subjects": grouped, "n": sum(b for _, b in grouped.values())}
