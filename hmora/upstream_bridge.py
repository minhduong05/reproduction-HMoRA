"""Use the actual pinned author modules; expose read-only telemetry views.

No router/expert/task-encoder equations are reimplemented here. Imports use an
isolated package name so our support package cannot shadow the author's hmora.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import sys
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from .config import AdapterConfig


AUTHOR_COMMIT = '71b45b63f58a7ca30d1ec834174eeca16587a694'


def load_author(root, lock):
    root = Path(root).resolve()
    expected = json.loads(Path(lock).read_text(encoding='utf-8'))
    if expected['commit'] != AUTHOR_COMMIT:
        raise ValueError('Unexpected upstream commit lock')
    for name, digest in expected['sha256_lf'].items():
        raw = (root / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f'Author source changed: {name}')
    package = '_hmora_author_' + AUTHOR_COMMIT[:12]
    if package not in sys.modules:
        spec = importlib.util.spec_from_file_location(package, root / 'hmora/__init__.py',
                              submodule_search_locations=[str(root / 'hmora')])
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
    module = sys.modules[package]
    if Path(module.__file__).resolve().parent != root / 'hmora':
        raise ValueError('Author package was previously imported from another path')
    return module


class RouterView:
    """Translate field names for observation; original nn.Module still executes."""
    def __init__(self, router, layer, cfg, max_layer=27):
        self.original, self.layer, self.cfg = router, layer, cfg
        self.mode = 'task' if router.task_router_only else 'token' if router.task_router is None else 'hybrid'
        z = -cfg.epsilon + 2 * cfg.epsilon * layer / max(max_layer, 1) + cfg.mu
        self.initial_alpha = torch.tensor(1 / (1 + math.exp(-z)), device=next(router.parameters()).device)

    @property
    def token(self):
        return self.original.mlp

    @property
    def task(self):
        return self.original.task_router

    @property
    def alpha_logit(self):
        return self.original.alpha

    @property
    def token_p(self):
        return self.original.token_routing_weight

    @property
    def task_p(self):
        return self.original.task_router.task_weight if self.task is not None else None

    @property
    def gate(self):
        return self.original.routing_weight

    @gate.setter
    def gate(self, value):
        self.original.routing_weight = value

    def token_loss(self, mask):
        return self.original.divergence_loss(mask)

    def task_loss(self):
        return self.task.divergence_loss() if self.task is not None else self.initial_alpha * 0

    def register_forward_hook(self, hook):
        return self.original.register_forward_hook(lambda module, args, out: hook(self, args, out))

    def clear(self):
        self.original.clear()


class AdapterView:
    """Non-registering views of the original expert matrices for diagnostics."""
    def __init__(self, module, router):
        self.original, self.router = module, router
        self.in_features, self.out_features = module.in_features, module.out_features
        self.single = module.use_lora
        self.e = 1 if self.single else module.mora.num_experts
        self.shared_a = False if self.single else module.mora.use_hydra_lora
        self.scaling = module.lora.scaling if self.single else module.mora.scaling

    @property
    def lora_a(self):
        if self.single:
            return self.original.lora.lora_a.unsqueeze(0)
        m = self.original.mora
        return m.mora_a.reshape(1 if self.shared_a else self.e, m.rank, self.in_features)

    @property
    def lora_b(self):
        if self.single:
            return self.original.lora.lora_b.unsqueeze(0)
        m = self.original.mora
        return m.mora_b.reshape(self.out_features, self.e, m.rank).permute(1, 0, 2)

    def register_forward_hook(self, hook):
        return self.original.register_forward_hook(lambda module, args, out: hook(self, args, out))


class AuthorModel(nn.Module):
    """Calls the author's model unchanged, adds the old measurement interface."""
    def __init__(self, model, author, cfg, base_count):
        super().__init__()
        self.author_model = model
        self.author_root = str(Path(author.__file__).resolve().parents[1])
        self.source_lock = str(cfg['upstream']['lock'])
        self.full_ft = False
        self.adapter_config = AdapterConfig(**cfg['adapter'])
        self.base_count = base_count
        self._router_views, self.telemetry_adapters = {}, {}
        # All views are ordinary Python objects, never duplicate nn.Parameters.
        for name, module in model.named_modules():
            if not isinstance(module, author.model.AdapterLinear):
                continue
            parts = name.split('.')
            layer = int(parts[parts.index('layers') + 1])
            key = f'layer_{layer}_{parts[-1]}'
            if module.router is not None:
                if id(module.router) not in self._router_views:
                    self._router_views[id(module.router)] = (key, RouterView(module.router, layer, self.adapter_config, model.peft_config.max_llm_layer))
                router = self._router_views[id(module.router)][1]
            else:
                router = None
            view = AdapterView(module, router)
            module._upstream_telemetry_view = view
            self.telemetry_adapters[name] = view

    @property
    def routers(self):
        return {key: view for key, view in self._router_views.values()}

    @property
    def task_encoder(self):
        return self.author_model.task_encoder

    @property
    def question_id(self):
        return self.author_model.peft_config.task_token_id

    def clear(self):
        self.author_model.router_manager.clear()

    def set_tasks(self, input_ids, attention_mask):
        if self.task_encoder is None:
            return None
        hidden = self.author_model.get_input_embeddings()(input_ids)
        task = self.task_encoder(hidden, attention_mask)
        self.author_model.router_manager.set_task_weight(task)
        return task

    def forward(self, input_ids, attention_mask, task_input_ids=None, task_attention_mask=None):
        self.clear()
        if self.task_encoder is not None:
            if task_input_ids is None:
                raise ValueError('Explicit prompt-only task input is required')
            self.set_tasks(task_input_ids, task_attention_mask)
        return self.author_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    def auxiliary_loss(self, mask, include_task=False):
        # Use author functions, same stack/sum ordering as RouterManager.
        terms = [r.divergence_loss(mask) for r in self.author_model.router_manager.token_routers]
        if include_task:
            terms += [r.divergence_loss() for r in self.author_model.router_manager.task_routers]
        return torch.stack(terms).sum() if terms else next(self.parameters()).new_zeros(())

    def task_auxiliary(self, ids, mask):
        self.clear()
        self.set_tasks(ids, mask)
        terms = [r.divergence_loss() for r in self.author_model.router_manager.task_routers]
        return torch.stack(terms).sum() if terms else next(self.parameters()).new_zeros(())

    def counts(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'trainable': trainable, 'total': sum(p.numel() for p in self.parameters()),
                'base_parameters': self.base_count,
                'trainable_percent_of_base': 100 * trainable / self.base_count,
                'unique_router_count': len(self.routers)}


def inject_author(backbone, author, cfg, question_id):
    ac = cfg['adapter']
    if ac.get('semantics') != 'official' or any(ac.get(x) for x in ['hydra', 'share_qkv', 'share_up_gate', 'single_modules']):
        raise ValueError('Notebook 02 runs ONLY original HMoRA without lightweight designs')
    if ac['aux'] != 'cgjs' or ac['task_aux'] != 'inherit' or ac['routing'] != 'topk' or not ac['use_task'] or ac['task_only']:
        raise ValueError('This bridge supports original top-2 task/token CGJS HMoRA only')
    if ac['scaling'] != 'rslora' or ac['task_heads'] != 16 or any(ac[k] is not None for k in ['task_gamma_b', 'task_gamma_c']):
        raise ValueError('Keep native rslora scaling, 16 task heads and identical task/token gammas')
    native = author.HMoRAConfig(
        target_modules=ac['target_modules'], target_modules_lora=None,
        torch_dtype=torch.float32, dropout=ac['dropout'],
        top_k_routing_strategy=True, top_k=ac['top_k'], use_task_router=True,
        share_router_for_qkv=False, share_router_for_w_i=False,
        epsilon_alpha=ac['epsilon'], alpha_shift=ac['mu'],
        alpha_low_bound=ac['beta_low'], alpha_up_bound=ac['beta_high'],
        use_div_loss=True, gamma_div_balance_t=ac['gamma_b'], gamma_div_certain_t=ac['gamma_c'],
        gamma_div_balance_s=ac['gamma_b'], gamma_div_certain_s=ac['gamma_c'],
        lambda_auxiliary=ac['aux_weight'], lambda_lm=1.,
        num_experts=ac['experts'], use_hydra_lora=False,
        lora_r=ac['rank'], lora_alpha=ac['lora_alpha'], task_token_id=question_id,
        padding_side='left', num_encoder_layer=ac['task_layers'])
    count = sum(p.numel() for p in backbone.parameters())
    return AuthorModel(author.get_peft_model(backbone, native), author, cfg, count)


def build_author_model(cfg):
    author = load_author(cfg['upstream']['path'], cfg['upstream']['lock'])
    device = torch.device(cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    numeric = cfg.get('numeric_mode', 'author_fp32')
    if numeric not in {'author_fp32', 'author_bf16'}:
        raise ValueError('Select author_fp32 or author_bf16 explicitly')
    if cfg['precision'] != ('fp32' if numeric == 'author_fp32' else 'bf16'):
        raise ValueError('precision and numeric_mode disagree')
    if cfg['data']['train_prompt'] != 'qwen_user' or cfg['data']['eval_prompt'] != 'official_eval_human':
        raise ValueError('Keep the source-author user training and human evaluation formats')
    if numeric == 'author_bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('author_bf16 needs a BF16 capable CUDA device')
    tokenizer = AutoTokenizer.from_pretrained(cfg['model']['name'], revision=cfg['model']['revision'])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    attention = cfg.get('attention_implementation', 'auto')
    if attention not in {'auto', 'eager', 'sdpa'}:
        raise ValueError('Unknown attention implementation')
    options = {} if attention == 'auto' else {'attn_implementation': attention}
    backbone = AutoModelForCausalLM.from_pretrained(cfg['model']['name'], revision=cfg['model']['revision'],
                        torch_dtype=torch.float32, trust_remote_code=False, **options)
    model = inject_author(backbone, author, cfg, tokenizer.convert_tokens_to_ids('?'))
    model = model.to(device)
    if numeric == 'author_bf16':
        # Matches the explicit whole-model .to(bfloat16) path in author train.py.
        model.to(dtype=torch.bfloat16)
    model.author_model.config.use_cache = False
    return model, tokenizer, device


def native_optimizer_groups(model, cfg):
    regular, b = [], []
    for name, p in model.author_model.named_parameters():
        if p.requires_grad:
            (b if any(x in name for x in ['lora_b', 'mora_b']) else regular).append(p)
    t = cfg['training']
    return [{'params': regular, 'lr': t['lr']},
            {'params': b, 'lr': t['lr'] * cfg['adapter']['eta_b']}]
