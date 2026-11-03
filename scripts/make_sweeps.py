"""Generate Table 8/9/10 and E.7 configs; does not start expensive runs."""
import argparse
import copy
from pathlib import Path
import yaml
from hmora.config import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="configs/hmora_base.yaml")
parser.add_argument("--output", default="configs/sweeps")
args = parser.parse_args()
base = load_config(args.base)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)


def emit(name, patch, training=None):
    cfg = copy.deepcopy(base)
    cfg["adapter"].update(patch)
    cfg["output"] = f"runs/{name}/seed42"
    if training:
        cfg["training"].update(training)
    (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


for routing in ["soft", "topk"]:
    for gamma_c in [0., .2, .4, .6, .8]:
        emit(f"table8_{routing}_gc{gamma_c:.1f}", {"routing": routing, "gamma_c": gamma_c, "use_task": False})
for epsilon, mu in [(0., -2.), (0., -1.35), (0., -.4), (0., .4), (0., 1.35), (0., 2.),
                    (-4., 0.), (4., 0.), (4., -2.), (4., 2.)]:
    emit(f"table9_eps{epsilon:g}_mu{mu:g}", {"epsilon": epsilon, "mu": mu})
for eta_b in [1.2, 1.4, 1.6, 1.8, 2.]:
    emit(f"table10_hydra_eta{eta_b:.1f}", {"hydra": True, "eta_b": eta_b})
emit("table3_no_task_aux", {"task_aux": "none"})
emit("e8_task_load_balance", {"task_aux": "balance"})
for light in [False, True]:
    cfg = copy.deepcopy(base)
    cfg["model"] = {"name": "meta-llama/Llama-3.2-1B", "revision": "main"}
    cfg["adapter"].update({"gamma_c": .8, "eta_b": 4.})
    if light:
        cfg["adapter"].update({"hydra": True, "share_qkv": True, "share_up_gate": True,
                               "single_modules": ["o_proj", "down_proj"]})
    # LLaMA prompt formatting is not specified in the paper and the current public
    # training script calls the Qwen formatter. Do not silently claim equivalence.
    cfg["data"].update({"train_prompt": "plain", "eval_prompt": "plain"})
    cfg["training"].update({"max_steps": 20000, "eval_every": 1000})
    cfg["output"] = f"runs/e7_llama_light{light}/seed42"
    (out / f"e7_llama_light{light}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"Wrote {len(list(out.glob('*.yaml')))} sweep configs to {out}")
