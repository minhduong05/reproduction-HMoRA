import math
import torch
from torch import nn
from .config import AdapterConfig
from .routing import HybridRouter
from .adapters import AdapterLinear


class TaskEncoder(nn.Module):
    def __init__(self, embedding, question_id, cfg):
        super().__init__()
        d = embedding.embedding_dim
        if d % cfg.task_heads:
            raise ValueError("hidden_size must be divisible by task_heads")
        self.task_embedding = nn.Parameter(embedding.weight[question_id].detach().clone().float())
        self.official = cfg.semantics == "official"
        layer = nn.TransformerEncoderLayer(d, cfg.task_heads, d * 2, cfg.dropout,
                                           batch_first=not self.official, activation="relu")
        self.encoder = nn.TransformerEncoder(layer, cfg.task_layers, enable_nested_tensor=False)

    def forward(self, embeddings, mask):
        x = embeddings.to(self.task_embedding.dtype)
        length, d = x.shape[1:]
        # Position range is independent of batch padding length for right-padded prompts.
        if self.official and length > 5000:
            raise ValueError("Official task positional encoding supports at most 5000 source tokens")
        start = 5000 - length if self.official else 0
        pos = torch.arange(start, start + length, device=x.device).float()[:, None]
        freq = torch.exp(torch.arange(0, d, 2, device=x.device).float() * (-math.log(10000.0) / d))
        pe = torch.zeros(length, d, device=x.device)
        pe[:, 0::2] = (pos * freq).sin()
        pe[:, 1::2] = (pos * freq[:d // 2]).cos()
        x = x + pe.to(x.dtype)
        task = self.task_embedding[None, None].expand(x.shape[0], 1, -1)
        x = torch.cat([x, task], dim=1)
        valid = torch.cat([mask.bool(), torch.ones(mask.shape[0], 1, device=mask.device, dtype=torch.bool)], dim=1)
        if self.official:
            return self.encoder(x.transpose(0, 1), src_key_padding_mask=~valid)[-1]
        return self.encoder(x, src_key_padding_mask=~valid)[:, -1]


class HMoRA(nn.Module):
    """Wrapper supports Qwen2 and LLaMA dense decoders. No global monkey-patching."""
    def __init__(self, backbone, cfg=None, question_id=0, full_ft=False):
        super().__init__()
        self.backbone = backbone
        self.adapter_config = cfg or AdapterConfig()
        self.question_id = question_id
        self.full_ft = full_ft
        self.routers = nn.ModuleDict()
        self.task_encoder = None
        self.backbone.config.use_cache = False
        if getattr(backbone, "is_gradient_checkpointing", False):
            raise ValueError("Disable backbone gradient checkpointing: routing cache would be replayed incorrectly")
        if full_ft:
            self.backbone.requires_grad_(True)
            return
        if backbone.config.model_type not in {"qwen2", "llama"}:
            raise ValueError("Only qwen2/llama dense decoder layouts supported")
        self.backbone.requires_grad_(False)
        layers = self.backbone.model.layers
        d = backbone.config.hidden_size
        cfg = self.adapter_config
        for index, layer in enumerate(layers):
            for section, names in [("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                                   ("mlp", ["gate_proj", "up_proj", "down_proj"])]:
                parent = getattr(layer, section)
                for name in names:
                    if name not in cfg.target_modules:
                        continue
                    base = getattr(parent, name)
                    single = name in cfg.single_modules
                    router = None
                    if not single:
                        group = ("qkv" if cfg.share_qkv and name in {"q_proj", "k_proj", "v_proj"} else
                                 "up_gate" if cfg.share_up_gate and name in {"up_proj", "gate_proj"} else name)
                        key = f"layer_{index}_{group}"
                        if key not in self.routers:
                            self.routers[key] = HybridRouter(base.in_features, d, index, len(layers), cfg)
                        router = self.routers[key]
                    adapter = AdapterLinear(base, cfg, router, single)
                    # Keep adapters in fp32; autocast handles compute; base remains in loaded dtype.
                    setattr(parent, name, adapter)
        if any(r.task is not None for r in self.routers.values()):
            self.task_encoder = TaskEncoder(self.backbone.get_input_embeddings(), question_id, cfg)

    def clear(self):
        for router in self.routers.values():
            router.clear()

    def encode_task(self, input_ids, attention_mask):
        if self.task_encoder is None:
            return None
        # Only source IDs are accepted here, never concatenated targets.
        with torch.no_grad():
            x = self.backbone.get_input_embeddings()(input_ids)
        return self.task_encoder(x, attention_mask)

    def set_tasks(self, input_ids, attention_mask):
        h = self.encode_task(input_ids, attention_mask)
        if h is not None:
            for router in self.routers.values():
                router.set_task(h)
        return h

    def forward(self, input_ids, attention_mask, task_input_ids=None, task_attention_mask=None):
        self.clear()
        if self.task_encoder is not None:
            if task_input_ids is None or task_attention_mask is None:
                raise ValueError("Explicit prompt-only task_input_ids and task_attention_mask required")
            self.set_tasks(task_input_ids, task_attention_mask)
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    def auxiliary_loss(self, mask, include_task=True):
        result = next(self.parameters()).new_zeros((), dtype=torch.float32)
        for r in self.routers.values():
            result = result + r.token_loss(mask)
            if include_task:
                result = result + r.task_loss()
        return result

    def task_auxiliary(self, ids, mask):
        self.clear()
        self.set_tasks(ids, mask)
        result = next(self.parameters()).new_zeros((), dtype=torch.float32)
        for r in self.routers.values():
            result = result + r.task_loss()
        return result

    def counts(self):
        parameters = list(self.parameters())
        trainable = sum(p.numel() for p in parameters if p.requires_grad)
        base = sum(p.numel() for n, p in self.backbone.named_parameters() if ".base." in n or
                   not ("lora_" in n or ".router." in n))
        return {"trainable": trainable, "total": sum(p.numel() for p in parameters),
                "base_parameters": base, "trainable_percent_of_base": 100 * trainable / base,
                "unique_router_count": len(self.routers)}
