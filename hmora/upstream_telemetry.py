"""GENERATED native-author telemetry (build_upstream_support.py).

Measurements inside ONE training run; no optimizer or training restart here.

The notebook exposes this entire file in one TRACKING cell. Hooks read existing
forwards. Optional short probes/ablations run between updates, preserve RNG and
module modes, and never use the benchmark test split or update weights.
"""
TRACKING_CONFIG = {
    "enabled": True,
    "routing_every": 50,
    "early_steps": [1, 2, 5, 10, 20],
    "layers": [0, 4, 8, 12, 16, 20, 24, 27],
    "router_modules": ["q_proj", "gate_proj", "o_proj", "down_proj", "qkv", "up_gate"],
    "record_task_decisions": True,
    "gradient_every": 500,
    "gradient_steps": [1, 10],
    "gradient_max_tensors": 12,
    "expert_every": 1000,
    "expert_layers": [0, 12, 27],
    "expert_modules": ["q_proj", "gate_proj", "o_proj", "down_proj"],
    "expert_max_tokens": 32,
    "rank_every": 2000,
    "probe_every": 1000,
    "probe_rows": 32,
    "probe_scan_rows": 4096,
    "probe_batch_size": 4,
    "probe_max_source_length": 256,
    "probe_max_target_length": 64,
    "probe_seed": 314159,
    "baseline_probe": True,
    "task_variants": ["prepend_neutral", "drop_first_line"],
    "ablation_every": 2000,
    "ablation_layers": [12, 20],
    "ablation_max_routers": 2,
    "ablation_rows": 8,
    "ablation_modes": ["drop_second", "drop_second_renorm", "uniform_selected", "token_only", "task_only"],
    "calibration_bins": 15,
}

from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from .config import write_json
from .data import SFTCollator, SOURCE_MAP, encode_source
from .losses import causal_lm_loss, entropy
from .routing import topk_gate


def calibration_metrics(predictions, bins=15):
    """Conditional probabilities over answer options, not full-vocabulary confidence."""
    if not predictions or bins < 1:
        raise ValueError('Nonempty predictions and positive bins required')
    counts = np.zeros(bins, dtype=np.int64)
    confidence_sum, correct_sum = np.zeros(bins), np.zeros(bins)
    nll, brier, margin = 0., 0., 0.
    for row in predictions:
        scores = np.asarray(row['scores'], dtype=np.float64)
        if scores.ndim != 1 or not np.isfinite(scores).all():
            raise ValueError('Invalid option scores')
        answer = int(row['answer'])
        if not 0 <= answer < len(scores):
            raise ValueError('Answer outside options')
        logp = scores - np.logaddexp.reduce(scores)
        p = np.exp(logp)
        confidence = float(p.max())
        correct = int(p.argmax() == answer)
        index = min(bins - 1, int(confidence * bins))
        counts[index] += 1
        confidence_sum[index] += confidence
        correct_sum[index] += correct
        nll -= float(logp[answer])
        target = np.zeros_like(p)
        target[answer] = 1
        brier += float(np.square(p - target).sum())
        ordered = np.sort(p)
        margin += float(ordered[-1] - ordered[-2]) if len(p) > 1 else 1.
    used = counts > 0
    accuracy = np.divide(correct_sum, counts, out=np.zeros(bins), where=used)
    conf = np.divide(confidence_sum, counts, out=np.zeros(bins), where=used)
    n = len(predictions)
    return {'n': n, 'option_nll': nll / n, 'brier': brier / n,
            'ece': float((counts * np.abs(accuracy - conf)).sum() / n),
            'mean_confidence': float(confidence_sum.sum() / n), 'mean_margin': margin / n,
            'bins': [{'count': int(counts[i]), 'accuracy': float(accuracy[i]),
                      'confidence': float(conf[i])} for i in range(bins)],
            'scope': 'softmax over displayed/scored answer options; no calibration fitting'}


def low_rank_spectrum(a, b):
    """Singular values of B@A via rank-sized core, without materializing B@A."""
    a, b = a.detach().float(), b.detach().float()
    _, ra = torch.linalg.qr(a.T, mode='reduced')
    _, rb = torch.linalg.qr(b, mode='reduced')
    return torch.linalg.svdvals(rb @ ra.T)


def effective_rank(singular_values):
    s = singular_values.detach().double()
    if float(s.sum()) == 0:
        return 0.
    p = s / s.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))


def task_information(pairs, labels):
    """Pair-label association with explicit support; tiny singleton tasks excluded."""
    from sklearn.metrics import mutual_info_score, adjusted_mutual_info_score
    counts = Counter(labels)
    keep = [i for i, label in enumerate(labels) if counts[label] >= 2]
    if len({labels[i] for i in keep}) < 2:
        return {'available': False, 'n': len(keep), 'reason': 'need >=2 labels with >=2 examples each'}
    y, z = [labels[i] for i in keep], [int(pairs[i]) for i in keep]
    return {'available': True, 'n': len(keep), 'labels': len(set(y)),
            'mi_bits': float(mutual_info_score(y, z) / math.log(2)),
            'adjusted_mi': float(adjusted_mutual_info_score(y, z))}


def _parameter_group(name):
    if 'mora_a' in name or 'lora_a' in name:
        return 'A'
    if 'mora_b' in name or 'lora_b' in name:
        return 'B'
    if 'task_encoder' in name:
        return 'task_encoder'
    if '.router.task_router.' in name:
        return 'task_router'
    if '.router.mlp.' in name:
        return 'token_router'
    if name.endswith('.router.alpha'):
        return 'hybrid_alpha'
    return 'other'


@contextmanager
def preserved_diagnostics(model):
    from .colab_runtime import capture_rng, restore_rng
    rng = capture_rng()
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        model.clear()
        for module, training in modes:
            module.training = training
        restore_rng(rng)


@contextmanager
def intervene_router(router, mode):
    """Change one router's gates, including shared cache; remove hook even on error."""
    if mode in {'token_only', 'task_only'} and router.mode != 'hybrid':
        raise ValueError('Branch intervention requires a hybrid router with both branches')
    if router.cfg.routing != 'topk' or router.cfg.top_k != 2:
        raise ValueError('These interventions require top-2 routing')
    def hook(module, inputs, gate):
        if mode == 'drop_second' or mode == 'drop_second_renorm':
            second = gate.topk(2, dim=-1).indices[..., 1:2]
            changed = gate.scatter(-1, second, 0.)
            if mode.endswith('renorm'):
                changed = changed / changed.sum(-1, keepdim=True).clamp_min(1e-20)
        elif mode == 'uniform_selected':
            changed = (gate > 0).to(gate.dtype) / 2
        elif mode == 'token_only':
            changed = topk_gate(module.token_p, 2)
        elif mode == 'task_only':
            changed = topk_gate(module.task_p[:, None, :].expand_as(gate), 2)
        else:
            raise ValueError(mode)
        module.gate = changed
        return changed
    handle = router.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
        router.clear()


class TrainingTelemetry:
    def __init__(self, config):
        self.config = dict(config)
        self.enabled = bool(config.get('enabled', True))
        for key in ['routing_every', 'gradient_every', 'expert_every', 'rank_every', 'probe_every', 'ablation_every']:
            if int(config.get(key, 0)) < 0:
                raise ValueError(f'{key} must be >=0; 0 disables that measurement')
        self.handles = []
        self.previous_probe = {}
        self.last_probe_step = None

    def _due(self, key, step):
        every = int(self.config.get(key, 0))
        return self.enabled and every > 0 and step % every == 0

    def _append(self, name, record):
        self.pending[name].append(record)

    def _flush(self):
        # Batch writes: one open per measurement file, not per router/example.
        for name, records in self.pending.items():
            if records:
                with (self.root / name).open('a', encoding='utf-8') as f:
                    f.write(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in records))
        self.pending.clear()

    def start(self, model, tokenizer, dataset, cfg, out, run, step=0, restored=None):
        self.model, self.tokenizer, self.cfg, self.run = model, tokenizer, cfg, run
        self.root = Path(out) / 'tracking'
        self.root.mkdir(parents=True, exist_ok=True)
        self.pending = defaultdict(list)
        self.device = next(model.parameters()).device
        self.previous_probe = (restored or {}).get('previous_probe', {})
        self.last_probe_step = (restored or {}).get('last_probe_step')
        self.seen_mixtures = Counter((restored or {}).get('seen_mixtures', {}))
        # Discard measurements after the optimizer checkpoint being resumed.
        for file in self.root.glob('*.jsonl'):
            records = [json.loads(x) for x in file.read_text(encoding='utf-8').splitlines() if x.strip()]
            file.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records
                                    if r.get('step', 0) <= step), encoding='utf-8')
        layers = set(self.config.get('layers', []))
        modules = set(self.config.get('router_modules', []))
        self.routers = {key: r for key, r in model.routers.items()
                        if (not layers or r.layer in layers) and (not modules or key.split('_', 2)[2] in modules)}
        candidates = defaultdict(list)
        for name, p in model.named_parameters():
            if p.requires_grad:
                candidates[_parameter_group(name)].append((name, p))
        self.gradient_params = []
        groups = ['token_router', 'task_router', 'task_encoder', 'A', 'B', 'hybrid_alpha']
        cap = int(self.config.get('gradient_max_tensors', 10))
        for i in range(max((len(v) for k, v in candidates.items() if k in groups), default=0)):
            for group in groups:
                if i < len(candidates[group]) and len(self.gradient_params) < cap:
                    name, parameter = candidates[group][i]
                    self.gradient_params.append((name, parameter, group))
            if len(self.gradient_params) >= cap:
                break
        self.adapters = {}
        for name, module in model.named_modules():
            if not hasattr(module, '_upstream_telemetry_view'):
                continue
            module = module._upstream_telemetry_view
            parts = name.split('.')
            layer = int(parts[parts.index('layers') + 1])
            if (layer in self.config.get('expert_layers', []) and parts[-1] in self.config.get('expert_modules', [])):
                self.adapters[name] = module
                self.handles.append(module.register_forward_hook(self._expert_hook(name)))
        self.probe = self._prepare_probe(dataset)
        from .data import file_sha256
        self.probe_sha256 = file_sha256(self.root / 'probe.json')
        if (restored or {}).get('probe_sha256', self.probe_sha256) != self.probe_sha256:
            raise ValueError('Fixed probe checksum changed since the saved optimizer checkpoint')
        write_json(self.root / 'metadata.json', {'config': self.config, 'selected_routers': list(self.routers),
                   'selected_adapters': list(self.adapters), 'gradient_tensors': [n for n, _, _ in self.gradient_params],
                   'gradient_scope': 'representative tensor subset; not full-model LM/aux gradients',
                   'probe_scope': 'fixed, deduplicated TRAIN population examples; not unseen-task evaluation',
                   'probe_rows': len(self.probe), 'probe_sha256': self.probe_sha256, 'diagnostics_update_weights': False,
                   'all_routing_counts_scope': 'scheduled effective batches only; excludes padding'})
        self.step = 0
        self.expert_active = False
        if self.enabled and self.config.get('baseline_probe') and step == 0 and self.probe:
            metrics = self._run_probes(0, ablations=False)
            if run:
                run.log({'global_step': 0, **metrics})
            self._flush()

    def collate(self, rows, collator):
        batch = collator(rows)
        batch['tracking_metadata'] = [
            {'mixture': SOURCE_MAP.get(row.get('task_source'), 'unknown'),
             'task_name': str(row.get('task_name') or 'unknown'), 'original_index': row.get('original_index'),
             'sample_id': hashlib.sha256((str(row['source']) + '\0' + str(row['target'])).encode()).hexdigest()}
            for row in rows]
        return batch

    def capture_data(self, metadata):
        self.batch_metadata = metadata
        self.seen_mixtures.update(row['mixture'] for row in metadata)

    def _prepare_probe(self, dataset):
        path = self.root / 'probe.json'
        if path.exists():
            rows = json.loads(path.read_text(encoding='utf-8'))
            expected = self.config.get('probe_rows', 32)
            if len(rows) > expected:
                raise ValueError('Saved probe exceeds configured row count')
            return rows
        wanted = int(self.config.get('probe_rows', 32))
        if wanted < 1:
            write_json(path, [])
            return []
        rng = np.random.default_rng(self.config.get('probe_seed', 314159))
        indices = rng.choice(len(dataset), min(len(dataset), self.config.get('probe_scan_rows', 4096)), replace=False)
        pools, seen = defaultdict(list), set()
        for index in indices:
            if hasattr(dataset, 'source') and hasattr(dataset, 'indices'):
                original = int(dataset.indices[int(index)])
                row = dataset.source[original]
            else:
                original, row = int(index), dataset[int(index)]
            digest = hashlib.sha256((str(row['source']) + '\0' + str(row['target'])).encode()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            mixture = SOURCE_MAP.get(row.get('task_source'), 'unknown')
            pools[mixture].append({'source': str(row['source']), 'target': str(row['target']),
                                   'task_name': str(row.get('task_name') or 'unknown'), 'mixture': mixture,
                                   'original_index': original, 'sample_id': digest})
        selected = []
        while len(selected) < wanted and any(pools.values()):
            for name in sorted(pools):
                if pools[name] and len(selected) < wanted:
                    selected.append(pools[name].pop())
        write_json(path, selected)
        return selected

    def begin_step(self, step):
        self.step = step
        self.routing_active = self._due('routing_every', step) or (self.enabled and step in self.config.get('early_steps', []))
        self.grad_active = self._due('gradient_every', step) or (self.enabled and step in self.config.get('gradient_steps', []))
        self.expert_active = self._due('expert_every', step)
        self.routing = {}
        self.expert_records = []
        self.lm_grad, self.aux_grad = {}, {}
        self.update_before = {}
        self.gradient_norms = {}
        self.branch_js = defaultdict(lambda: [0., 0])
        self.current_mask = None
        self.aux_values = defaultdict(float)
        self.overhead_started = time.perf_counter()
        self.observation_seconds = 0.

    def before_forward(self, batch):
        self.current_mask = batch['attention_mask']

    @torch.no_grad()
    def capture_micro(self, batch, labels):
        self.current_mask = batch['attention_mask']
        if not self.routing_active:
            return
        started = time.perf_counter()
        valid = batch['attention_mask'].bool()
        for name, router in self.routers.items():
            if router.token_p is not None:
                self._accumulate(name, 'token_pre', router.token_p[valid], router.cfg.top_k)
            if router.task_p is not None:
                self._accumulate(name, 'task_pre', router.task_p, router.cfg.top_k)
                if self.config.get('record_task_decisions'):
                    probabilities = router.task_p.detach().float().cpu()
                    pairs = probabilities.topk(2, dim=-1).indices.sort(-1).values.tolist()
                    for meta, probability, pair in zip(self.batch_metadata, probabilities.tolist(), pairs):
                        self._append('task_decisions.jsonl', {'step': self.step, 'router': name, **meta,
                                                              'probabilities': probability, 'pair': pair})
            if router.gate is None:
                continue
            if router.token_p is None:
                mixed = router.task_p[:, None, :].expand_as(router.gate)
            elif router.task_p is None:
                mixed = router.token_p
            else:
                alpha = router.alpha_logit.sigmoid() if router.alpha_logit is not None else router.initial_alpha
                mixed = alpha * router.task_p[:, None, :] + (1 - alpha) * router.token_p
                midpoint = (router.token_p + router.task_p[:, None, :]) / 2
                js = entropy(midpoint) - (entropy(router.token_p) + entropy(router.task_p[:, None, :])) / 2
                self.branch_js[name][0] += float(js[valid].sum())
                self.branch_js[name][1] += int(valid.sum())
            self._accumulate(name, 'hybrid_pre', mixed[valid], router.cfg.top_k)
            actual_k = router.cfg.top_k if router.cfg.routing == 'topk' else router.cfg.experts
            self._accumulate(name, 'gate_all', router.gate[valid], actual_k)
            for subset, mask in [('prompt', valid & (labels == -100)), ('target', valid & (labels != -100))]:
                if mask.any():
                    self._accumulate(name, 'gate_' + subset, router.gate[mask], actual_k)
            self.aux_values[name] += float(router.token_loss(batch['attention_mask'])) / self.cfg['training']['accumulation_steps']
        self.observation_seconds += time.perf_counter() - started

    def _accumulate(self, router, kind, p, k):
        p = p.detach().float()
        if not len(p):
            return
        e = p.shape[-1]
        values, indices = p.topk(k, dim=-1)
        counts = torch.bincount(indices.flatten(), minlength=e)
        pair_counts = torch.zeros(e * e, device=p.device)
        if k == 2:
            pairs = indices.sort(-1).values
            pair_counts = torch.bincount(pairs[:, 0] * e + pairs[:, 1], minlength=e * e)
        key = router, kind
        stats = self.routing.setdefault(key, {'n': 0, 'entropy_sum': 0., 'p_sum': torch.zeros(e), 'above_floor': 0,
                       'counts': torch.zeros(e), 'pair_counts': torch.zeros(e * e), 'top1_sum': 0.,
                       'second_sum': 0., 'margin_sum': 0., 'k': k})
        top = p.topk(2, dim=-1).values
        stats['n'] += len(p)
        h = entropy(p)
        stats['entropy_sum'] += float(h.sum())
        cfg = self.routers[router].cfg
        gamma_c = cfg.task_gamma_c if kind == 'task_pre' and cfg.task_gamma_c is not None else cfg.gamma_c
        stats['above_floor'] += int((h > gamma_c * math.log(e)).sum())
        stats['p_sum'] += p.sum(0).cpu()
        stats['counts'] += counts.cpu()
        stats['pair_counts'] += pair_counts.cpu()
        stats['top1_sum'] += float(top[:, 0].sum())
        stats['second_sum'] += float(top[:, 1].sum())
        stats['margin_sum'] += float((top[:, 0] - top[:, 1]).sum())

    def capture_gradients(self, lm, weighted_aux):
        if not self.grad_active or not self.gradient_params:
            return
        started = time.perf_counter()
        params = [p for _, p, _ in self.gradient_params]
        for loss, output in [(lm, self.lm_grad), (weighted_aux, self.aux_grad)]:
            if loss.requires_grad:
                gradients = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                for (name, _, _), gradient in zip(self.gradient_params, gradients):
                    if gradient is not None:
                        value = gradient.detach().float()
                        output[name] = output.get(name, torch.zeros_like(value)) + value
        self.observation_seconds += time.perf_counter() - started

    def capture_task_aux(self, weighted_aux):
        if self.routing_active:
            with torch.no_grad():
                for name, router in self.routers.items():
                    if router.task_p is not None:
                        self.aux_values[name] += float(router.task_loss())
        if self.grad_active and weighted_aux.requires_grad:
            started = time.perf_counter()
            gradients = torch.autograd.grad(weighted_aux, [p for _, p, _ in self.gradient_params],
                                            retain_graph=True, allow_unused=True) if self.gradient_params else []
            for (name, _, _), gradient in zip(self.gradient_params, gradients):
                if gradient is not None:
                    value = gradient.detach().float()
                    self.aux_grad[name] = self.aux_grad.get(name, torch.zeros_like(value)) + value
            self.observation_seconds += time.perf_counter() - started

    @torch.no_grad()
    def before_optimizer(self):
        self.expert_active = False
        self.current_mask = None
        if not self.routing_active:
            return
        started = time.perf_counter()
        norms = defaultdict(list)
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                norms[_parameter_group(name)].append(parameter.grad.detach().float().square().sum())
        self.gradient_norms = {name: float(torch.stack(values).sum().sqrt()) for name, values in norms.items()}
        for name, parameter, _ in self.gradient_params:
            self.update_before[name] = parameter.detach().clone()
        self.observation_seconds += time.perf_counter() - started

    def _expert_hook(self, name):
        @torch.no_grad()
        def hook(module, args, output):
            if not getattr(self, 'expert_active', False):
                return
            started = time.perf_counter()
            x = args[0].detach().reshape(-1, module.in_features)
            if self.current_mask is not None:
                valid = self.current_mask.reshape(-1).bool()
                locations = valid.nonzero().flatten()
            else:
                locations = torch.arange(len(x), device=x.device)
            cap = int(self.config.get('expert_max_tokens', 32))
            if cap < 1 or not len(locations):
                return
            locations = locations[torch.linspace(0, len(locations) - 1, min(cap, len(locations)), device=x.device).long()]
            # Deterministic clean-input responses: no dropout calls or RNG consumption.
            with torch.autocast(device_type=x.device.type, enabled=False):
                z = x[locations].float()
                ys = [F.linear(F.linear(z, module.lora_a[0 if module.shared_a else i].float()),
                               module.lora_b[i].float()) for i in range(module.e)]
                flat = torch.stack([y.flatten() for y in ys])
                norms = flat.norm(dim=1)
                normalized = F.normalize(flat, dim=1)
                cosine = normalized @ normalized.T
                grams = torch.stack([y @ y.T for y in ys])
                centered = grams - grams.mean(-1, keepdim=True) - grams.mean(-2, keepdim=True) + grams.mean((-1, -2), keepdim=True)
                centered = F.normalize(centered.flatten(1), dim=1)
                cka = centered @ centered.T
                gate = torch.ones(len(z), 1, device=z.device) if module.single else module.router.gate.reshape(-1, module.e)[locations].float()
                weighted = torch.stack([ys[i] * gate[:, i, None] for i in range(module.e)])
                numerator = weighted.sum(0).norm()
                denominator = weighted.flatten(1).norm(dim=1).sum()
                record = {'step': self.step, 'module': name, 'tokens': len(z), 'experts': module.e,
                          'zero_output_experts': int((norms == 0).sum()),
                          'output_norms': norms.cpu().tolist(), 'cosine': cosine.cpu().tolist(),
                          'linear_cka': cka.cpu().tolist(),
                          'cancellation_ratio': float(numerator / denominator) if float(denominator) else None,
                          'scope': 'clean inputs from current training forward; capped deterministic valid-token sample'}
                self.expert_records.append(record)
            self.observation_seconds += time.perf_counter() - started
        return hook

    def _probe_collator(self):
        data = self.cfg['data']
        return SFTCollator(self.tokenizer, min(data['max_source_length'], self.config.get('probe_max_source_length', 256)),
                           min(data['max_target_length'], self.config.get('probe_max_target_length', 64)), data['train_prompt'])

    def _probe_loss(self, rows):
        from .train import precision_context
        total, tokens = 0., 0
        collator = self._probe_collator()
        width = int(self.config.get('probe_batch_size', 4))
        for start in range(0, len(rows), width):
            batch = collator(rows[start:start + width])
            batch.pop('sources')
            batch = {k: v.to(self.device) for k, v in batch.items()}
            labels = batch.pop('labels')
            count = int((labels[:, 1:] != -100).sum())
            with precision_context(self.device, self.cfg['precision']):
                logits = self.model(**batch).logits
                loss = causal_lm_loss(logits, labels, smoothing=0.)
            total += float(loss) * count
            tokens += count
            self.model.clear()
        return total / tokens

    def _task_matrix(self, sources):
        from .train import precision_context
        vectors = defaultdict(list)
        size = int(self.config.get('probe_batch_size', 4))
        limit = min(self.cfg['data']['max_source_length'], self.config.get('probe_max_source_length', 256))
        for start in range(0, len(sources), size):
            inputs = encode_source(self.tokenizer, sources[start:start + size], limit).to(self.device)
            with precision_context(self.device, self.cfg['precision']):
                self.model.set_tasks(inputs.input_ids, inputs.attention_mask)
            for name, router in self.routers.items():
                if router.task_p is not None:
                    vectors[name].append(router.task_p.detach().float().cpu())
            self.model.clear()
        return {name: torch.cat(parts) for name, parts in vectors.items()}

    def _run_probes(self, step, ablations=True):
        if not self.probe:
            return {}
        started = time.perf_counter()
        self.expert_active = False
        metrics = {}
        with preserved_diagnostics(self.model):
            loss = self._probe_loss(self.probe)
            record = {'step': step, 'train_probe_nll': loss, 'rows': len(self.probe),
                      'max_source_length': min(self.cfg['data']['max_source_length'], self.config.get('probe_max_source_length', 256)),
                      'max_target_length': min(self.cfg['data']['max_target_length'], self.config.get('probe_max_target_length', 64)),
                      'scope': 'fixed TRAIN probe, unsmoothed target-token weighted NLL; not held-out accuracy'}
            self._append('probe_history.jsonl', record)
            metrics['tracking/probe/train_nll'] = loss
            full = self._task_matrix([r['source'] for r in self.probe]) if self.model.task_encoder is not None else {}
            for name, probabilities in full.items():
                e = probabilities.shape[-1]
                pairs = probabilities.topk(2, dim=-1).indices.sort(-1).values
                codes = pairs[:, 0] * e + pairs[:, 1]
                counts = torch.bincount(codes, minlength=e * e).float()
                p = counts[counts > 0] / len(codes)
                item = {'step': step, 'router': name, 'distinct_pairs': int((counts > 0).sum()),
                        'effective_pairs': float(torch.exp(entropy(p))),
                        'mixture_information': task_information(codes.tolist(), [r['mixture'] for r in self.probe]),
                        'task_information': task_information(codes.tolist(), [r['task_name'] for r in self.probe]),
                        'probabilities': probabilities.tolist(), 'pair_codes': codes.tolist()}
                previous = self.previous_probe.get(name)
                if previous is not None:
                    old = previous.topk(2, dim=-1).indices.sort(-1).values
                    item['pair_switch_fraction'] = float((old != pairs).any(-1).float().mean())
                    metrics[f'tracking/probe/{name}/pair_switch_fraction'] = item['pair_switch_fraction']
                metrics[f'tracking/probe/{name}/effective_pairs'] = item['effective_pairs']
                if item['mixture_information']['available']:
                    metrics[f'tracking/probe/{name}/mixture_ami'] = item['mixture_information']['adjusted_mi']
                self._append('task_probe.jsonl', item)
            for variant in self.config.get('task_variants', []):
                sources = [r['source'] for r in self.probe]
                if variant == 'prepend_neutral':
                    changed = ['Please answer carefully.\n' + s for s in sources]
                elif variant == 'drop_first_line':
                    changed = [s.split('\n', 1)[1] if '\n' in s else s for s in sources]
                else:
                    raise ValueError(f'Unknown task-input diagnostic: {variant}')
                transformed = self._task_matrix(changed) if full else {}
                for name, p in full.items():
                    q = transformed[name]
                    mixture = (p + q) / 2
                    js = entropy(mixture) - (entropy(p) + entropy(q)) / 2
                    old = p.topk(2, dim=-1).indices.sort(-1).values
                    new = q.topk(2, dim=-1).indices.sort(-1).values
                    item = {'step': step, 'router': name, 'variant': variant,
                            'changed_rows': sum(a != b for a, b in zip(sources, changed)),
                            'js_nats': float(js.mean().clamp_min(0)),
                            'pair_change_fraction': float((old != new).any(-1).float().mean()),
                            'scope': 'task-encoder input sensitivity only; decoder not evaluated in this measurement'}
                    self._append('task_variants.jsonl', item)
                    metrics[f'tracking/task_variants/{name}/{variant}/js'] = item['js_nats']
            if ablations and self._due('ablation_every', step):
                subset = self.probe[:int(self.config.get('ablation_rows', 8))]
                baseline = self._probe_loss(subset)
                selected = [(name, r) for name, r in self.routers.items()
                            if r.layer in self.config.get('ablation_layers', []) and r.cfg.routing == 'topk' and r.cfg.top_k == 2]
                for name, router in selected[:int(self.config.get('ablation_max_routers', 2))]:
                    for mode in self.config.get('ablation_modes', []):
                        if mode in {'token_only', 'task_only'} and router.mode != 'hybrid':
                            continue
                        with intervene_router(router, mode):
                            changed_loss = self._probe_loss(subset)
                        item = {'step': step, 'router': name, 'mode': mode, 'rows': len(subset),
                                'baseline_nll': baseline, 'intervened_nll': changed_loss,
                                'delta_nll': changed_loss - baseline,
                                'scope': 'one-router intervention, no expert reselection; shared projections affected together'}
                        self._append('ablations.jsonl', item)
                        metrics[f'tracking/ablation/{name}/{mode}/delta_nll'] = item['delta_nll']
            self.previous_probe = full
            self.last_probe_step = step
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        metrics['time/tracking_probe_seconds'] = time.perf_counter() - started
        return metrics

    @torch.no_grad()
    def end_step(self, step, final=False, token_aux=0., task_aux=0.):
        metrics = {}
        self.expert_active = False
        self.current_mask = None
        aggregate = defaultdict(list)
        for (name, kind), stats in self.routing.items():
            n, k = stats['n'], stats['k']
            mean = stats['p_sum'] / n
            hm = float(entropy(mean))
            item = {'step': step, 'router': name, 'kind': kind, 'n': n,
                    'mean_entropy': stats['entropy_sum'] / n, 'marginal_entropy': hm,
                    'effective_experts': math.exp(hm), 'mean_probability': mean.tolist(),
                    'selection_fraction': (stats['counts'] / (n * k)).tolist(),
                    'unselected_expert_fraction': float((stats['counts'] == 0).float().mean()),
                    'pair_counts': stats['pair_counts'].tolist(), 'top1_mean': stats['top1_sum'] / n,
                    'second_mean': stats['second_sum'] / n, 'margin_mean': stats['margin_sum'] / n,
                    'entropy_above_floor_fraction': stats['above_floor'] / n if kind in {'token_pre', 'task_pre'} else None,
                    'scope': 'scheduled effective batch, not cumulative whole-run utilization'}
            self._append('routing.jsonl', item)
            for key in ['mean_entropy', 'marginal_entropy', 'effective_experts', 'second_mean']:
                metrics[f'tracking/routing/{name}/{kind}/{key}'] = item[key]
                aggregate[kind + '/' + key].append(item[key])
        for name, values in aggregate.items():
            metrics['tracking/routing_mean/' + name] = sum(values) / len(values)
        if self.routing_active:
            token_routers = sum(r.token is not None for r in self.model.routers.values())
            task_routers = sum(r.task is not None for r in self.model.routers.values())
            metrics.update({'tracking/token_router_count': token_routers, 'tracking/task_router_count': task_routers,
                            'tracking/global_token_aux_mean': token_aux / max(token_routers, 1),
                            'tracking/global_task_aux_mean': task_aux / max(task_routers, 1),
                            'tracking/observed_aux_sum': sum(self.aux_values.values()),
                            'tracking/observed_aux_mean': sum(self.aux_values.values()) / max(len(self.aux_values), 1)})
            for name, norm in self.gradient_norms.items():
                metrics[f'tracking/train_gradient_norm_preclip/{name}'] = norm
            for name, count in self.seen_mixtures.items():
                metrics[f'tracking/data/examples_seen/{name}'] = count
            for name, (total, count) in self.branch_js.items():
                metrics[f'tracking/branch_disagreement/{name}/js'] = total / max(count, 1)
            groups = defaultdict(list)
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    groups[_parameter_group(name)].append(p.detach().float().square().sum())
            for name, norms in groups.items():
                metrics[f'tracking/parameter_norm/{name}'] = float(torch.stack(norms).sum().sqrt())
            for name, before in self.update_before.items():
                current = dict(self.model.named_parameters())[name].detach()
                denom = float(before.float().norm())
                delta = float((current.float() - before.float()).norm())
                item = {'step': step, 'parameter': name, 'update_norm': delta, 'parameter_norm_before': denom,
                        'relative_update': delta / denom if denom > 0 else None}
                self._append('updates.jsonl', item)
        if self.grad_active:
            for group in ['token_router', 'task_router', 'task_encoder', 'A', 'B', 'hybrid_alpha']:
                names = [name for name, _, kind in self.gradient_params if kind == group]
                lm2, aux2, dot = 0., 0., 0.
                for name in names:
                    lm, aux = self.lm_grad.get(name), self.aux_grad.get(name)
                    lm2 += float(lm.square().sum()) if lm is not None else 0.
                    aux2 += float(aux.square().sum()) if aux is not None else 0.
                    if lm is not None and aux is not None:
                        dot += float((lm * aux).sum())
                ln, an = math.sqrt(lm2), math.sqrt(aux2)
                item = {'step': step, 'group': group, 'tensors': names, 'lm_norm': ln, 'weighted_aux_norm': an,
                        'aux_lm_ratio': an / ln if ln > 1e-20 else None,
                        'cosine': dot / (ln * an) if ln > 1e-20 and an > 1e-20 else None,
                        'scope': 'representative tensor subset; all microbatches plus effective-batch task auxiliary'}
                self._append('gradient_conflict.jsonl', item)
                for key in ['lm_norm', 'weighted_aux_norm', 'aux_lm_ratio', 'cosine']:
                    if item[key] is not None:
                        metrics[f'tracking/gradient/{group}/{key}'] = item[key]
        for item in self.expert_records:
            self._append('experts.jsonl', item)
            e = item['experts']
            if e > 1 and not item['zero_output_experts']:
                cosine = np.asarray(item['cosine'])
                metrics[f'tracking/experts/{item["module"]}/mean_cosine'] = float(cosine[~np.eye(e, dtype=bool)].mean())
                cka = np.asarray(item['linear_cka'])
                metrics[f'tracking/experts/{item["module"]}/mean_linear_cka'] = float(cka[~np.eye(e, dtype=bool)].mean())
            if item['cancellation_ratio'] is not None:
                metrics[f'tracking/experts/{item["module"]}/cancellation_ratio'] = item['cancellation_ratio']
        if self._due('rank_every', step) or (final and self.config.get('rank_every', 0)):
            for name, module in self.adapters.items():
                ranks, norms = [], []
                for i in range(module.e):
                    s = low_rank_spectrum(module.lora_a[0 if module.shared_a else i], module.lora_b[i])
                    item = {'step': step, 'module': name, 'expert': i, 'singular_values': s.cpu().tolist(),
                            'effective_rank': effective_rank(s), 'delta_weight_norm': float(s.norm())}
                    self._append('ranks.jsonl', item)
                    ranks.append(item['effective_rank'])
                    norms.append(item['delta_weight_norm'])
                metrics[f'tracking/rank/{name}/mean_effective_rank'] = sum(ranks) / len(ranks)
                metrics[f'tracking/rank/{name}/mean_delta_weight_norm'] = sum(norms) / len(norms)
        self.lm_grad.clear()
        self.aux_grad.clear()
        self.update_before.clear()
        if self._due('probe_every', step) or self._due('ablation_every', step) or (final and self.config.get('probe_every', 0)):
            metrics.update(self._run_probes(step))
        metrics['time/tracking_observation_seconds'] = self.observation_seconds
        self._flush()
        return metrics

    def state_dict(self):
        return {'previous_probe': self.previous_probe, 'last_probe_step': self.last_probe_step,
                'seen_mixtures': dict(self.seen_mixtures), 'probe_sha256': self.probe_sha256}

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if hasattr(self, 'pending'):
            self._flush()
