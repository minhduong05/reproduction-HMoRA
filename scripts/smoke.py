"""Offline, 2 optimizer steps on random tiny Qwen2; no network or pretrained downloads."""
import json
import tempfile
from pathlib import Path
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from hmora import AdapterConfig, HMoRA
from hmora.losses import causal_lm_loss

torch.set_num_threads(1)
torch.manual_seed(42)
config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
model = HMoRA(Qwen2ForCausalLM(config), AdapterConfig(experts=4, rank=2, dropout=0., task_heads=4), question_id=3)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
for step in range(2):
    ids = torch.randint(4, 128, (4, 12))
    prompt = ids[:, :8]
    labels = ids.clone()
    labels[:, :8] = -100
    out = model(ids, torch.ones_like(ids), prompt, torch.ones_like(prompt))
    loss = causal_lm_loss(out.logits, labels) + .003 * model.auxiliary_loss(torch.ones_like(ids))
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.clear()
    print(json.dumps({"step": step + 1, "loss": loss.item(), "finite": bool(torch.isfinite(loss))}))
print(json.dumps(model.counts(), indent=2))
