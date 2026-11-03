"""Optional numerical parity against a local checkout of the pinned upstream.

Set HMORA_UPSTREAM to the checkout path. No network and no upstream code vendored.
AST loading excludes imports so peft is not needed for the tested native modules.
"""
import ast
import copy
import hashlib
from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path
import re
import types
from typing import Dict, List, Optional
import torch
from torch import nn
import torch.nn.functional as F
import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedModel
from hmora.config import AdapterConfig, load_config
from hmora.model import HMoRA


@pytest.fixture(scope="module")
def upstream():
    path = Path(os.environ.get("HMORA_UPSTREAM", str(Path(__file__).resolve().parents[2] / "HMoRA_author_reference")))
    if not (path / "hmora/model.py").exists():
        pytest.skip("Set HMORA_UPSTREAM to a local LiaoMengqi/HMoRA checkout")
    audit = json.loads((Path(__file__).resolve().parents[1] / "docs/SOURCE_AUDIT.json").read_text(encoding="utf-8"))
    for filename, expected_hash in audit["official_alignment"]["source_sha256"].items():
        assert hashlib.sha256((path / filename).read_bytes()).hexdigest() == expected_hash, f"Upstream source changed: {filename}"
    ns = dict(torch=torch, nn=nn, F=F, math=math, Optional=Optional, Dict=Dict, List=List,
              dataclass=dataclass, asdict=asdict, json=json, os=os, re=re, types=types,
              PreTrainedModel=PreTrainedModel, PeftModel=nn.Module)
    for name in ["config.py", "model.py"]:
        filename = path / "hmora" / name
        tree = ast.parse(filename.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
        exec(compile(tree, str(filename), "exec"), ns)
    return ns


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cgjs_native_dtype_matches_upstream(upstream, dtype):
    from hmora.losses import cgjs_loss
    cfg = upstream["HMoRAConfig"](hidden_size=16, max_llm_layer=2, num_experts=4, torch_dtype=dtype,
                gamma_div_balance_t=.98, gamma_div_certain_t=.5,
                gamma_div_balance_s=.7, gamma_div_certain_s=.1)
    token = upstream["TokenRouter"](cfg, 16, 0)
    p = torch.randn(2, 5, 4).to(dtype).softmax(-1).requires_grad_()
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    token.token_routing_weight = p
    expected = token.divergence_loss(mask)
    actual = cgjs_loss(p, mask, .98, .5, "official")
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, p)[0], torch.autograd.grad(expected, p)[0], rtol=0, atol=0)
    task = upstream["TaskRouter"](cfg)
    task.task_weight = p[:, 0]
    torch.testing.assert_close(cgjs_loss(task.task_weight, gamma_b=.7, gamma_c=.1, semantics="official"),
                               task.divergence_loss(), rtol=0, atol=0)


def test_yaml_values_match_actual_upstream_commands(upstream):
    path = Path(os.environ.get("HMORA_UPSTREAM", str(Path(__file__).resolve().parents[2] / "HMoRA_author_reference")))
    for filename, config in [("README.md", "official_readme"), ("run_train.sh", "official_run_train")]:
        source = (path / filename).read_text(encoding="utf-8")
        if filename == "README.md":
            source = source.split("python example_train.py", 1)[1].split("description of parameters:", 1)[0]
        flags = dict(re.findall(r"^[ \t]*--([a-z_0-9]+)(?:[ \t]+([^\\\r\n#]*))?", source, re.M))
        cfg = load_config(f"configs/{config}.yaml")
        mapping = {"lora_r": "rank", "lora_alpha": "lora_alpha", "epsilon_alpha": "epsilon", "alpha_shift": "mu",
                   "gamma_div_certain_t": "gamma_c", "gamma_div_balance_t": "gamma_b",
                   "gamma_div_certain_s": "task_gamma_c", "gamma_div_balance_s": "task_gamma_b",
                   "lambda_auxiliary": "aux_weight", "eta_b": "eta_b", "num_experts": "experts", "dropout": "dropout"}
        for flag, key in mapping.items():
            assert cfg["adapter"][key] == float(flags[flag].strip()), flag
        for flag, key in {"max_steps": "max_steps", "num_epochs": "num_epochs", "batch_size": "batch_size",
                          "accumulation_steps": "accumulation_steps", "lr": "lr", "label_smoothing": "label_smoothing",
                          "warmup_steps": "warmup_steps"}.items():
            assert cfg["training"][key] == float(flags[flag].strip()), flag
        assert cfg["adapter"]["single_modules"] == flags["target_modules_lora"].split()
        assert cfg["training"]["scheduler"] == flags["schedule_name"].strip()
        assert (cfg["precision"] == "bf16") == ("bf16" in flags)


@pytest.mark.parametrize("hydra", [False, True])
def test_full_model_logits_losses_and_gradients_match_upstream(upstream, hydra):
    torch.manual_seed(42)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
    cfg = AdapterConfig(experts=4, rank=2, task_heads=16, dropout=0., semantics="official", epsilon=2., mu=0.,
                        scaling="rslora", hydra=hydra, share_qkv=True, share_up_gate=True,
                        single_modules=["o_proj", "down_proj"], gamma_b=.98, gamma_c=.5)
    local = HMoRA(copy.deepcopy(base), cfg, question_id=3).eval()
    ref_cfg = upstream["HMoRAConfig"](target_modules=cfg.target_modules, target_modules_lora=cfg.single_modules,
                    dropout=0., top_k_routing_strategy=True, use_task_router=True, share_router_for_qkv=True,
                    share_router_for_w_i=True, epsilon_alpha=2., alpha_shift=0., alpha_low_bound=.2,
                    alpha_up_bound=.8, use_div_loss=True, gamma_div_certain_t=.5, gamma_div_balance_t=.98,
                    gamma_div_certain_s=.5, gamma_div_balance_s=.98, use_hydra_lora=hydra,
                    lora_r=2, lora_alpha=8, num_experts=4, task_token_id=3, padding_side="left")
    ref = upstream["get_peft_model"](copy.deepcopy(base), ref_cfg).eval()
    ref.task_encoder.transformer_encoder.load_state_dict(local.task_encoder.encoder.state_dict())
    with torch.no_grad():
        ref.task_encoder.task_embedding.weight.copy_(local.task_encoder.task_embedding[None])
        for i, (ll, rr) in enumerate(zip(local.backbone.model.layers, ref.model.layers)):
            for section, names in [("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                                   ("mlp", ["gate_proj", "up_proj", "down_proj"])]:
                for name in names:
                    l, r = getattr(getattr(ll, section), name), getattr(getattr(rr, section), name)
                    l.lora_b.normal_(std=.03)  # nonzero updates exercise routing
                    if l.single:
                        r.lora.lora_a.copy_(l.lora_a[0])
                        r.lora.lora_b.copy_(l.lora_b[0])
                    else:
                        r.mora.mora_a.copy_(l.lora_a.reshape(-1, l.in_features))
                        r.mora.mora_b.copy_(l.lora_b.permute(1, 0, 2).reshape(l.out_features, -1))
                        if l.router.token is not None:
                            r.router.mlp[1].load_state_dict(l.router.token.state_dict())
                        if l.router.task is not None:
                            r.router.task_router.mlp[1].load_state_dict(l.router.task.state_dict())
                        if l.router.alpha_logit is not None:
                            r.router.alpha.copy_(l.router.alpha_logit)
    ids = torch.tensor([[0, 0, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13]])
    mask = (ids != 0).long()
    task = torch.tensor([[0, 4, 5], [8, 9, 10]])
    task_mask = (task != 0).long()
    actual = local(ids, mask, task, task_mask).logits
    h = ref.task_encoder(ref.get_input_embeddings()(task), task_mask)
    ref.router_manager.set_task_weight(h)
    expected = ref(input_ids=ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert local.counts()["trainable"] == sum(p.numel() for p in ref.parameters() if p.requires_grad)
    actual_aux = local.auxiliary_loss(mask)
    expected_aux = sum(r.divergence_loss(mask) for r in ref.router_manager.token_routers)
    expected_aux = expected_aux + sum(r.divergence_loss() for r in ref.router_manager.task_routers)
    torch.testing.assert_close(actual_aux, expected_aux, rtol=1e-6, atol=1e-6)
    (actual.square().mean() + .005 * actual_aux).backward()
    (expected.square().mean() + .005 * expected_aux).backward()
    torch.testing.assert_close(local.task_encoder.task_embedding.grad, ref.task_encoder.task_embedding.weight.grad[0],
                               rtol=3e-4, atol=2e-6)
    l = local.backbone.model.layers[1].self_attn.q_proj
    r = ref.model.layers[1].self_attn.q_proj
    torch.testing.assert_close(l.router.alpha_logit.grad, r.router.alpha.grad, rtol=3e-4, atol=2e-6)
    torch.testing.assert_close(l.lora_b.grad.permute(1, 0, 2).reshape(r.mora.mora_b.shape), r.mora.mora_b.grad,
                               rtol=3e-4, atol=2e-6)
