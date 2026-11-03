from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import yaml

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class AdapterConfig:
    rank: int = 8
    experts: int = 8
    dropout: float = 0.1
    routing: str = "topk"
    top_k: int = 2
    use_task: bool = True
    task_only: bool = False
    epsilon: float = 4.0
    mu: float = -2.0
    beta_low: float = 0.2
    beta_high: float = 0.8
    # paper: Eq. 8 fixed; official: trainable logit as in authors' implementation.
    semantics: str = "paper"
    layer_denominator: str = "last_index"
    aux: str = "cgjs"
    task_aux: str = "inherit"
    gamma_b: float = 1.0
    gamma_c: float = 0.4
    task_gamma_b: float | None = None
    task_gamma_c: float | None = None
    aux_weight: float = 0.003
    hydra: bool = False
    share_qkv: bool = False
    share_up_gate: bool = False
    single_modules: list = field(default_factory=list)
    target_modules: list = field(default_factory=lambda: list(ALL))
    # Eq. 3 has no multiplier. Authors' implementation always uses alpha/sqrt(r).
    scaling: str = "none"
    lora_alpha: float = 8.0
    task_heads: int = 16
    task_layers: int = 1
    eta_b: float = 1.0

    def __post_init__(self):
        if self.rank < 1 or self.experts < 2:
            raise ValueError("rank >= 1 and experts >= 2 required")
        if self.routing not in {"soft", "topk"} or not 1 <= self.top_k <= self.experts:
            raise ValueError("Invalid routing/top_k")
        if self.aux not in {"cgjs", "gjs", "balance", "none"}:
            raise ValueError("Invalid auxiliary loss")
        if self.task_aux not in {"inherit", "cgjs", "gjs", "balance", "none"}:
            raise ValueError("Invalid task auxiliary loss")
        if self.semantics not in {"paper", "official"}:
            raise ValueError("semantics must be paper or official")
        if not 0 <= self.gamma_c <= 1 or not 0 <= self.gamma_b <= 1:
            raise ValueError("gamma values must be in [0,1]")
        if any(v is not None and not 0 <= v <= 1 for v in (self.task_gamma_b, self.task_gamma_c)):
            raise ValueError("task gamma values must be in [0,1]")
        if not 0 <= self.beta_low <= self.beta_high <= 1:
            raise ValueError("Invalid beta bounds")
        if not 0 <= self.dropout < 1 or self.eta_b <= 0:
            raise ValueError("Invalid dropout/eta_b")
        if not set(self.target_modules) <= set(ALL) or not set(self.single_modules) <= set(self.target_modules):
            raise ValueError("Invalid target/single modules")
        if self.scaling not in {"none", "lora", "rslora"}:
            raise ValueError("Invalid scaling")
        if self.layer_denominator not in {"last_index", "layer_count"}:
            raise ValueError("Invalid layer denominator")


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["adapter"] = asdict(AdapterConfig(**cfg.get("adapter", {})))
    return cfg


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
