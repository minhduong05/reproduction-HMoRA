"""Compare newly prepared benchmark/probe bytes to the verified manifests."""
import argparse
import json
from pathlib import Path
from hmora.data import file_sha256

parser = argparse.ArgumentParser()
parser.add_argument("--benchmarks", default="data/benchmarks")
parser.add_argument("--reference", default="manifests/benchmarks.seed42.json")
args = parser.parse_args()
reference = json.loads(Path(args.reference).read_text())
for key, record in reference["subsets"].items():
    path = Path(args.benchmarks) / f"{key}.jsonl"
    actual = file_sha256(path)
    if actual != record["sha256"]:
        raise ValueError(f"Mismatch: {path}. Use the same dataset revisions and subset seed.")
    print(f"OK {key}: {record['count']} rows")
