import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset


MIX_WEIGHTS = {"T0-SF": .525, "Muffin": .315, "SNI": .104, "CoT": .056}
# Verify against the actual dataset before preparing; unknown values are errors.
SOURCE_MAP = {"P3": "T0-SF", "T0": "T0-SF", "T0-SF": "T0-SF", "Flan2021": "Muffin", "Muffin": "Muffin",
              "NIv2": "SNI", "SNI": "SNI", "CoT": "CoT"}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def wrap_prompt(source, style="qwen_user"):
    if style == "plain":
        return source
    if style not in {"qwen_user", "official_eval_human"}:
        raise ValueError("Unknown prompt style")
    role = "human" if style == "official_eval_human" else "user"
    return ("<|im_start|>system\nYou are a helpful assistant.\n<|im_end|>\n"
            f"<|im_start|>{role}\n{source}\n<|im_end|>\n<|im_start|>assistant\n")


def encode_source(tokenizer, sources, max_length=1024):
    return tokenizer(list(sources), padding=True, truncation=max_length is not None, max_length=max_length,
                     add_special_tokens=False, return_tensors="pt")


class OfficialSFTCollator:
    """Public example_train.py: tokenize source/target pairs with one total budget."""
    def __init__(self, tokenizer, max_length=1024, task_max_length=1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.task_max_length = task_max_length

    def __call__(self, rows):
        sources = [r["source"] for r in rows]
        task = encode_source(self.tokenizer, sources, self.task_max_length)
        tokens = self.tokenizer([wrap_prompt(s, "qwen_user") for s in sources],
                                [str(r["target"]) + "<|endoftext|>" for r in rows],
                                padding=True, truncation=True, return_token_type_ids=True,
                                return_tensors="pt", max_length=self.max_length, add_special_tokens=False)
        labels = tokens.input_ids.clone()
        labels[tokens.token_type_ids == 0] = -100
        return {"input_ids": tokens.input_ids, "attention_mask": tokens.attention_mask,
                "labels": labels, "task_input_ids": task.input_ids,
                "task_attention_mask": task.attention_mask, "sources": sources}


def training_dataset(path):
    if Path(path).suffix.lower() == ".parquet":
        from datasets import load_dataset
        return load_dataset("parquet", split="train", data_files=str(path))
    return JsonlDataset(path)


class SFTCollator:
    def __init__(self, tokenizer, source_max=1024, target_max=512, style="qwen_user"):
        self.tokenizer = tokenizer
        self.source_max, self.target_max, self.style = source_max, target_max, style

    def __call__(self, rows):
        tok = self.tokenizer
        sources = [row["source"] for row in rows]
        task = encode_source(tok, sources, self.source_max)
        encoded = []
        for row in rows:
            prompt = tok.encode(wrap_prompt(row["source"], self.style), add_special_tokens=False)
            prompt = prompt[:self.source_max]
            target = tok.encode(str(row["target"]), add_special_tokens=False)[:self.target_max - 1]
            if tok.eos_token_id is None:
                raise ValueError("Tokenizer must provide eos_token_id")
            target += [tok.eos_token_id]
            encoded.append((prompt + target, [-100] * len(prompt) + target))
        width = max(len(ids) for ids, _ in encoded)
        ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, (tokens, targets) in enumerate(encoded):
            ids[i, :len(tokens)] = torch.tensor(tokens)
            labels[i, :len(tokens)] = torch.tensor(targets)
            mask[i, :len(tokens)] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels,
                "task_input_ids": task.input_ids, "task_attention_mask": task.attention_mask,
                "sources": sources}


class JsonlDataset(Dataset):
    """Offsets, not 10M Python row dictionaries. UTF-8 binary offsets are stable."""
    def __init__(self, path):
        self.path = str(path)
        self.offsets = []
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f"Empty JSONL: {path}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with open(self.path, "rb") as f:
            f.seek(self.offsets[index])
            return json.loads(f.readline())


def prepare_flan(out_dir, revision, seed=42, rows=10_000_000, split_train_only=False):
    """One pass partitions the public dataset; another deterministic pass remixes it.

    No hidden replacement of an unknown mixture. Small pools may be cycled with
    replacement; counts and original pool sizes are written to the manifest.
    """
    from datasets import load_dataset
    from .config import write_json
    if rows < 1:
        raise ValueError("rows must be positive")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    handles = {key: open(out / f"pool_{key}.jsonl", "w", encoding="utf-8") for key in MIX_WEIGHTS}
    counts = dict.fromkeys(MIX_WEIGHTS, 0)
    try:
        data = load_dataset("sordonia/flan-10k-flat", revision=revision, split="train", streaming=True)
        for row in data:
            if split_train_only and row.get("split") != "train":
                continue
            raw = row.get("task_source")
            if raw not in SOURCE_MAP:
                raise ValueError(f"Unrecognized task_source {raw!r}; inspect metadata and update explicit mapping")
            key = SOURCE_MAP[raw]
            obj = {k: row[k] for k in ["source", "target", "task_name", "task_source", "split"] if k in row}
            handles[key].write(json.dumps(obj, ensure_ascii=False) + "\n")
            counts[key] += 1
    finally:
        for h in handles.values():
            h.close()
    if not all(counts.values()):
        raise ValueError(f"Missing mixture(s): {counts}")
    pools = {key: JsonlDataset(out / f"pool_{key}.jsonl") for key in counts}
    rng = random.Random(seed)
    quotas = {key: int(rows * weight) for key, weight in MIX_WEIGHTS.items()}
    quotas["T0-SF"] += rows - sum(quotas.values())
    # Shuffle mixture labels and sample within pools with replacement. Explicitly
    # a reconstruction policy, since the original authors' 10M indices are absent.
    labels = np.concatenate([np.full(n, i, dtype=np.uint8) for i, n in enumerate(quotas.values())])
    np.random.default_rng(seed).shuffle(labels)
    keys = list(quotas)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for label in labels:
            pool = pools[keys[int(label)]]
            f.write(json.dumps(pool[rng.randrange(len(pool))], ensure_ascii=False) + "\n")
    write_json(out / "train_manifest.json", {"dataset": "sordonia/flan-10k-flat", "revision": revision,
               "seed": seed, "pool_counts": counts, "mixture_quotas": quotas,
               "sampling": "within-mixture sampling WITH replacement", "split_train_only": split_train_only,
               "sha256": file_sha256(out / "train.jsonl")})
