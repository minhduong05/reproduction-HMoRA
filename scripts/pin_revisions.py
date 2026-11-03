"""Resolve moving HF branches ONCE, before preparing data or training."""
import argparse
from pathlib import Path
import json
import yaml
from huggingface_hub import HfApi
from hmora.benchmarks import SPECS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hmora_base.yaml")
    parser.add_argument("--output", default="configs/pinned_hmora_base.yaml")
    parser.add_argument("--data-output", default="configs/pinned_data_revisions.json")
    parser.add_argument("--benchmark-output", default="configs/pinned_benchmark_revisions.json")
    args = parser.parse_args()
    api = HfApi()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg["model"]["revision"] = api.model_info(cfg["model"]["name"], revision=cfg["model"].get("revision", "main")).sha
    benchmarks = {name: api.dataset_info(spec[0]).sha for name, spec in SPECS.items()}
    for path in [args.output, args.data_output, args.benchmark_output]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(yaml.safe_dump(cfg, sort_keys=False))
    Path(args.data_output).write_text(json.dumps({"flan": api.dataset_info("sordonia/flan-10k-flat").sha}, indent=2) + "\n")
    Path(args.benchmark_output).write_text(json.dumps(benchmarks, indent=2) + "\n")
    print(f"Pinned model and dataset revisions: {args.output}")


if __name__ == "__main__":
    main()
