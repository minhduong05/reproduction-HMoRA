"""Sequential runs; same prepared subsets across all training seeds."""
import argparse
import subprocess
import sys
from pathlib import Path
from hmora.config import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--output-root", required=True)
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
args = parser.parse_args()
for seed in args.seeds:
    subprocess.run([sys.executable, "-m", "hmora.cli", "train", "--config", args.config,
                    "--seed", str(seed), "--output", str(Path(args.output_root) / f"seed{seed}")], check=True)
subprocess.run([sys.executable, "-m", "hmora.cli", "summarize", "--results",
               *[str(Path(args.output_root) / f"seed{s}" / "result.json") for s in args.seeds],
               "--output", str(Path(args.output_root) / "summary.json")], check=True)
