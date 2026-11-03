"""Figure 2(c)/E.6 measurements from real run logs, excluding eval/checkpoint I/O."""
import argparse
import json
from pathlib import Path
from hmora.config import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--output", required=True)
args = parser.parse_args()
rows = []
for name in args.runs:
    root = Path(name)
    env = json.loads((root / "environment.json").read_text())
    history = {}
    for line in (root / "history.jsonl").read_text().splitlines():
        record = json.loads(line)
        history[record["step"]] = record
    required = list(range(1, args.steps + 1))
    if any(step not in history for step in required):
        raise ValueError(f"{name} does not contain the first {args.steps} complete steps")
    rows.append({"run": name, "steps": args.steps,
                 "training_seconds": sum(history[s]["training_step_seconds"] for s in required),
                 "trainable_percent_of_base": env["parameters"]["trainable_percent_of_base"],
                 "gpu": env["gpu"], "torch": env["torch"], "effective_batch_size": env["effective_batch_size"]})
write_json(args.output, {"note": "Compare only identical hardware, batch sizes, data order, precision and lengths. Sparse execution differs from authors' dense kernels.",
                         "runs": rows})
