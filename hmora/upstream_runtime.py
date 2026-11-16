"""Single-GPU envelope around the ACTUAL pinned author model and losses.

Adds validation/checkpoints/telemetry to author computation. Selection schedule
comes from the paper; the public example script has no validation/early stop.
"""
from pathlib import Path
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import time
import uuid
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .config import write_json
from .data import seed_everything, training_dataset, encode_source, file_sha256, SOURCE_MAP, wrap_prompt
from .colab_data import IndexedFLAN, verify_benchmarks
from .train import precision_context
from .upstream_bridge import build_author_model as build_model, native_optimizer_groups
from .losses import causal_lm_loss
from .upstream_evaluate import evaluate_author_suite as evaluate_suite
from .upstream_training import AuthorSFTCollator, example_functions
from types import SimpleNamespace
from .checkpoint import save_checkpoint, restore_weights, checkpoint_metadata


def config_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def author_seed(cfg):
    seed_everything(cfg['seed'])
    os.environ['PYTHONHASHSEED'] = str(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = cfg.get('allow_tf32', False)


def prepare_author_run(cfg):
    author_seed(cfg)
    model, tokenizer, device = build_model(cfg)
    post_init_rng = capture_rng()
    report = memory_preflight(model, device, cfg, tokenizer=tokenizer)
    write_json(Path(cfg['output']) / 'memory_preflight.json', {**report, 'config_sha256': config_digest(cfg)})
    return {'model': model, 'tokenizer': tokenizer, 'device': device,
            'post_init_rng': post_init_rng, 'config_sha256': config_digest(cfg)}


def native_eval_shapes(tokenizer, root):
    """Inspect lengths only, including test inputs; never score test here."""
    result = {'max_task_tokens': 0, 'max_wrapped_tokens': 0, 'datasets': {}}
    from .benchmarks import SPECS
    from .data import JsonlDataset
    for split in ['validation', 'test']:
        for name in SPECS:
            ds = JsonlDataset(Path(root) / split / f'{name}.jsonl')
            sources = [ds[i]['source'] for i in range(len(ds))]
            raw = tokenizer(sources, add_special_tokens=False, padding=False, truncation=False)['input_ids']
            wrapped = tokenizer([wrap_prompt(s, 'official_eval_human') for s in sources],
                                add_special_tokens=False, padding=False, truncation=False)['input_ids']
            task_max = max(map(len, raw))
            wrapped_max = max(map(len, wrapped))
            result['datasets'][f'{split}/{name}'] = {'rows': len(ds), 'task_max': task_max, 'wrapped_max': wrapped_max}
            result['max_task_tokens'] = max(result['max_task_tokens'], task_max)
            result['max_wrapped_tokens'] = max(result['max_wrapped_tokens'], wrapped_max)
    if result['max_task_tokens'] > 5000:
        raise ValueError('An evaluation input exceeds the native task encoder positional table of 5000; do not silently truncate')
    return result


def memory_preflight(model, device, cfg, tokenizer=None):
    """Worst configured shapes, backward, simulated Adam moments; NO update."""
    if not cfg.get('memory_preflight', True):
        return {}
    rng = capture_rng()
    modes = [(m, m.training) for m in model.modules()]
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('Run memory preflight only before training, with no gradients')
    report = {'numeric_mode': cfg['numeric_mode'], 'changes_weights': False,
              'scope': 'synthetic maximum configured pair/task lengths, not a guarantee against all CUDA OOM'}
    reserve = output = loss = task = ids = mask = labels = None
    try:
        model.train()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            state_bytes = sum(2 * p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
            reserve = torch.empty(state_bytes, dtype=torch.uint8, device=device)
        b = cfg['training']['batch_size']
        length = cfg['data'].get('train_pair_max_length', 1024)
        task_length = cfg['data'].get('task_max_length', 1024)
        ids = torch.full((b, length), model.question_id, dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        task = torch.full((b, task_length), model.question_id, dtype=torch.long, device=device)
        labels = ids.clone()
        labels[:, :max(0, length - min(length, cfg['data']['max_target_length']))] = -100
        with precision_context(device, cfg['precision']):
            output = model(ids, mask, task, torch.ones_like(task))
            if cfg.get('ce_mode', 'native_full') == 'native_full':
                lm = F.cross_entropy(output.logits[:, :-1].reshape(-1, output.logits.shape[-1]),
                          labels[:, 1:].reshape(-1), ignore_index=-100,
                          label_smoothing=cfg['training']['label_smoothing'])
            else:
                lm = causal_lm_loss(output.logits, labels, cfg['training']['label_smoothing'])
            loss = model.author_model.router_manager.get_auxiliary_loss(lm, mask)
        if cfg.get('tracking', {}).get('enabled', False):
            from collections import defaultdict
            from .upstream_telemetry import _parameter_group
            grouped = defaultdict(list)
            for name, p in model.named_parameters():
                if p.requires_grad:
                    grouped[_parameter_group(name)].append(p)
            groups = ['token_router', 'task_router', 'task_encoder', 'A', 'B', 'hybrid_alpha']
            selected = []
            cap = cfg['tracking'].get('gradient_max_tensors', 12)
            for index in range(max((len(grouped[g]) for g in groups), default=0)):
                for group in groups:
                    if index < len(grouped[group]) and len(selected) < cap:
                        selected.append(grouped[group][index])
                if len(selected) >= cap:
                    break
            if selected:
                grads_lm = torch.autograd.grad(lm, selected, retain_graph=True, allow_unused=True)
                raw_aux = model.auxiliary_loss(mask, include_task=False)
                grads_aux = torch.autograd.grad(model.adapter_config.aux_weight * raw_aux, selected,
                                                retain_graph=True, allow_unused=True)
                del grads_lm, grads_aux, raw_aux
                report['representative_gradient_tensors_checked'] = len(selected)
        loss.backward()
        output = loss = lm = None
        model.clear()
        # A later accumulation microbatch keeps the previous gradients allocated.
        with precision_context(device, cfg['precision']):
            output = model(ids, mask, task, torch.ones_like(task))
            if cfg.get('ce_mode', 'native_full') == 'native_full':
                lm = F.cross_entropy(output.logits[:, :-1].reshape(-1, output.logits.shape[-1]),
                          labels[:, 1:].reshape(-1), ignore_index=-100,
                          label_smoothing=cfg['training']['label_smoothing'])
            else:
                lm = causal_lm_loss(output.logits, labels, cfg['training']['label_smoothing'])
            loss = model.author_model.router_manager.get_auxiliary_loss(lm, mask)
        loss.backward()
        output = loss = lm = None
        model.clear()
        task = torch.full((b * cfg['training']['accumulation_steps'], cfg['data'].get('task_aux_max_length', 1000)),
                          model.question_id, dtype=torch.long, device=device)
        with precision_context(device, cfg['precision']):
            raw = model.task_auxiliary(task, torch.ones_like(task))
            (model.adapter_config.aux_weight * raw).backward()
        if tokenizer is not None:
            shapes = native_eval_shapes(tokenizer, cfg['data']['benchmarks'])
            report['native_eval_shapes'] = shapes
            if shapes['max_wrapped_tokens'] > model.author_model.config.max_position_embeddings:
                raise ValueError('Evaluation length exceeds the native backbone context length')
            model.clear()
            for p in model.parameters():
                p.grad = None
            model.eval()
            eb = cfg['training']['eval_batch_size']
            ids = torch.full((eb, shapes['max_wrapped_tokens']), model.question_id, dtype=torch.long, device=device)
            task = torch.full((eb, shapes['max_task_tokens']), model.question_id, dtype=torch.long, device=device)
            with torch.no_grad(), precision_context(device, cfg['precision']):
                output = model(ids, torch.ones_like(ids), task, torch.ones_like(task))
                # Native evaluator retains its previous res until the next call returns.
                following_output = model(ids, torch.ones_like(ids), task, torch.ones_like(task))
                following_output = None
            output = None
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            report['peak_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
            report['device_total_gib'] = torch.cuda.get_device_properties(device).total_memory / 2**30
        else:
            report['device'] = 'cpu'
        print('MEMORY_PREFLIGHT_PASSED', json.dumps(report), flush=True)
        return report
    finally:
        model.clear()
        for p in model.parameters():
            p.grad = None
        for module, mode in modes:
            module.training = mode
        reserve = output = loss = task = ids = mask = labels = None
        restore_rng(rng)
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def audited_collate(rows, collator, telemetry):
    if telemetry is not None:
        batch = telemetry.collate(rows, collator)
    else:
        batch = collator(rows)
        batch['tracking_metadata'] = [
            {'mixture': SOURCE_MAP.get(row.get('task_source'), 'unknown'),
             'task_name': str(row.get('task_name') or 'unknown'), 'original_index': row.get('original_index'),
             'sample_id': hashlib.sha256((str(row['source']) + '\0' + str(row['target'])).encode()).hexdigest()}
            for row in rows]
    for meta, row in zip(batch['tracking_metadata'], rows):
        for key in ['source_split', 'template_type', 'template_idx']:
            if key in row:
                meta[key] = row[key]
    return batch


class AuditedFLAN(IndexedFLAN):
    def __getitem__(self, index):
        result = super().__getitem__(index)
        original = self.source[int(self.indices[index])]
        result.update({key: original.get(source) for key, source in
                       [('source_split', 'split'), ('template_type', 'template_type'), ('template_idx', 'template_idx')]})
        return result


class ExposureLog:
    """All consumed sample IDs, rather than only scheduled routing snapshots."""
    def __init__(self, out, step):
        self.path = Path(out) / 'train_examples.jsonl'
        self.pending, self.completed = [], step
        if self.path.exists():
            rows = [json.loads(x) for x in self.path.read_text(encoding='utf-8').splitlines() if x.strip()]
            self.path.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['step'] <= step), encoding='utf-8')

    def observe(self, step, cursor, metadata):
        self.pending.extend({'step': step, 'microbatch_cursor': cursor, 'batch_position': i, **row}
                            for i, row in enumerate(metadata))

    def flush(self):
        if self.pending:
            with self.path.open('a', encoding='utf-8') as f:
                f.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in self.pending
                                if r['step'] <= self.completed))
            self.pending.clear()


def capture_rng():
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (n[0], torch.tensor(n[1].astype(np.int64)), *n[2:]),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(rng):
    random.setstate(rng['python'])
    n = rng['numpy']
    np.random.set_state((n[0], n[1].cpu().numpy().astype(np.uint32), *n[2:]))
    torch.set_rng_state(rng['torch'].cpu())
    if rng['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in rng['cuda']])


def commit_checkpoint(model, tokenizer, out, cfg, state, best=False):
    """Publish pointers only after all files have been written and hashed.

    Interrupted staging directories are ignored. Retain two most recent complete
    checkpoints plus the best, so a later write cannot corrupt the previous one.
    """
    root = Path(out) / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step-{state['step']:06d}-{uuid.uuid4().hex[:8]}"
    staging = root / (final.name + '.incomplete')
    save_checkpoint(model, tokenizer, staging, cfg, state['step'], state['best_score'])
    torch.save(state, staging / 'training_state.pt')
    hashes = {str(p.relative_to(staging)): file_sha256(p) for p in staging.rglob('*') if p.is_file()}
    write_json(staging / 'COMPLETE.json', {'step': state['step'], 'sha256': hashes})
    os.replace(staging, final)
    for pointer in (['last', 'best'] if best else ['last']):
        tmp = Path(out) / f'{pointer}.pointer.tmp'
        write_json(tmp, {'path': str(final.relative_to(out)), 'step': state['step']})
        os.replace(tmp, Path(out) / f'{pointer}.pointer.json')
    # Paths are produced here and verified to remain inside this run's checkpoint directory.
    keep = {resolve_checkpoint(out, key) for key in ['last', 'best']
            if (Path(out) / f'{key}.pointer.json').exists()}
    complete = sorted([p for p in root.iterdir() if (p / 'COMPLETE.json').exists()],
                      key=lambda p: json.loads((p / 'COMPLETE.json').read_text())['step'])
    keep.update(complete[-2:])
    for old in complete:
        if old not in keep and old.resolve().parent == root.resolve():
            shutil.rmtree(old)
    return final


def resolve_checkpoint(out, which='last', verify=False):
    out = Path(out)
    record = json.loads((out / f'{which}.pointer.json').read_text(encoding='utf-8'))
    path = out / record['path']
    if path.resolve().parent != (out / 'checkpoints').resolve():
        raise ValueError('Checkpoint pointer escapes run directory')
    complete = json.loads((path / 'COMPLETE.json').read_text(encoding='utf-8'))
    if verify:
        for name, expected in complete['sha256'].items():
            if file_sha256(path / name) != expected:
                raise ValueError(f'Incomplete/corrupt checkpoint file: {name}')
    return path


def _wandb(cfg, out):
    settings = cfg.get('wandb', {})
    if not settings.get('enabled', False):
        return None
    import wandb
    id_file = out / 'wandb_run_id.txt'
    run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
    id_file.write_text(run_id, encoding='utf-8')
    run = wandb.init(project=settings['project'], entity=settings.get('entity'),
                     name=settings.get('name'), group=settings.get('group'), id=run_id,
                     resume='allow', config=cfg, mode=settings.get('mode', 'online'))
    run.define_metric('global_step')
    run.define_metric('*', step_metric='global_step')
    return run


def train_author_colab(cfg, resume=True, prepared=None):
    """One base-HMoRA run; author's forward/CGJS/unnormalized accumulation."""
    t = cfg['training']
    if t.get('implementation') != 'author_code_with_paper_schedule':
        raise ValueError('Choose the explicit author_code_with_paper_schedule protocol')
    if t['batch_size'] * t['accumulation_steps'] != 12 and not cfg.get('allow_nonpaper_batch'):
        raise ValueError('Effective batch must equal 12')
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    old_cfg = out / 'run_config.json'
    if old_cfg.exists() and json.loads(old_cfg.read_text(encoding='utf-8')) != cfg:
        raise ValueError('Run config changed. Use a NEW experiment_id/output directory.')
    if (out / 'result.json').exists():
        return json.loads((out / 'result.json').read_text(encoding='utf-8'))
    last_pointer = out / 'last.pointer.json'
    if last_pointer.exists() and not resume:
        raise ValueError('Existing checkpoint: resume or choose a new experiment_id')
    source_hashes = {p.name: file_sha256(p) for p in Path(__file__).parent.glob('*.py')}
    original_environment = out / 'environment.json'
    if last_pointer.exists() and original_environment.exists():
        original_sources = json.loads(original_environment.read_text(encoding='utf-8'))['source_sha256']
        if original_sources != source_hashes:
            raise ValueError('Source code changed since the original run; restore the notebook version or use a new experiment_id')
    verify_benchmarks(cfg['data']['benchmarks'])
    author_seed(cfg)
    if prepared is None:
        model, tokenizer, device = build_model(cfg)
        if cfg.get('memory_preflight', True):
            memory_preflight(model, device, cfg, tokenizer=tokenizer)
    else:
        if prepared['config_sha256'] != config_digest(cfg):
            raise ValueError('Config changed after model/preflight; prepare it again')
        model, tokenizer, device = prepared['model'], prepared['tokenizer'], prepared['device']
        restore_rng(prepared['post_init_rng'])
    source = cfg['data']['train']
    ds = AuditedFLAN(source) if source.endswith('.index.json') else training_dataset(source)
    bs, accum = t['batch_size'], t['accumulation_steps']
    if len(ds) < bs:
        raise ValueError('Dataset smaller than one complete batch')
    collator = AuthorSFTCollator(tokenizer, model.author_root, model.source_lock,
                                cfg['data'].get('train_pair_max_length', 1024),
                                cfg['data'].get('task_max_length', 1024))
    optimizer = torch.optim.AdamW(native_optimizer_groups(model, cfg), lr=t['lr'], weight_decay=t['weight_decay'],
                                  betas=tuple(t.get('adam_betas', [.9, .999])),
                                  eps=t.get('adam_epsilon', 1e-8))
    native_functions = example_functions(model.author_root, model.source_lock)
    native_args = SimpleNamespace(schedule_name=t['scheduler'], warmup_steps=t['warmup_steps'],
                                  max_steps=t['max_steps'], max_grad_norm=t.get('max_grad_norm'),
                                  polynomial_power=t.get('polynomial_power', 2), num_cycles=t.get('num_cycles', 5))
    scheduler = native_functions['create_scheduler'](optimizer, native_args)
    state = {'step': 0, 'epoch': 0, 'cursor': 0, 'stale': 0, 'best_score': -1.,
             'best_step': 0, 'finished': False, 'training_seconds': 0., 'examples_seen': 0}
    saved_rng, epoch_rng = None, None
    saved_tracking = None
    if last_pointer.exists():
        path = resolve_checkpoint(out, 'last', verify=True)
        if checkpoint_metadata(path)['run_config'] != cfg:
            raise ValueError('Checkpoint configuration mismatch')
        restore_weights(model, path)
        restored = torch.load(path / 'training_state.pt', map_location='cpu', weights_only=True)
        optimizer.load_state_dict(restored.pop('optimizer'))
        scheduler.load_state_dict(restored.pop('scheduler'))
        saved_rng = restored.pop('rng')
        epoch_rng = restored.pop('epoch_rng')
        saved_tracking = restored.pop('tracking_state', None)
        state.update(restored)
    write_json(old_cfg, cfg)
    import transformers, datasets
    environment = {'python': platform.python_version(), 'torch': torch.__version__,
        'transformers': transformers.__version__, 'datasets': datasets.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'parameters': model.counts(), 'train_manifest_sha256': file_sha256(source),
        'benchmark_manifest_sha256': file_sha256(Path(cfg['data']['benchmarks']) / 'benchmark_manifest.json'),
        'source_sha256': source_hashes,
        'effective_batch': bs * accum, 'numeric_mode': cfg['numeric_mode'],
        'actual_attention_implementation': model.author_model.config._attn_implementation,
        'upstream_lock_sha256': file_sha256(cfg['upstream']['lock']),
        'trainable_dtypes': sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}),
        'optimizer_groups': [{'lr': g['lr'], 'weight_decay': g['weight_decay'],
                              'parameters': sum(p.numel() for p in g['params'])} for g in optimizer.param_groups]}
    # Preserve the original environment and record each subsequent runtime separately.
    write_json(out / ('environment.json' if not last_pointer.exists() else
                     f"environment.resume-{state['step']}-{uuid.uuid4().hex[:8]}.json"), environment)
    history = out / 'history.jsonl'
    if history.exists():
        records = [json.loads(line) for line in history.read_text(encoding='utf-8').splitlines() if line.strip()]
        history.write_text(''.join(json.dumps(r) + '\n' for r in records if r['global_step'] <= state['step']), encoding='utf-8')
    # W&B setup must not change the RNG consumed by the author's training path.
    before_wandb = capture_rng()
    run = _wandb(cfg, out)
    restore_rng(before_wandb)
    telemetry = None
    if cfg.get('tracking', {}).get('enabled', False):
        from .upstream_telemetry import TrainingTelemetry
        telemetry = TrainingTelemetry(cfg['tracking'])

    def loader():
        nonlocal epoch_rng
        if state['cursor'] == 0:
            epoch_rng = torch.get_rng_state()
        current_rng = torch.get_rng_state()
        torch.set_rng_state(epoch_rng.cpu())
        iterator = iter(DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False,
                          collate_fn=lambda rows: audited_collate(rows, collator, telemetry),
                          num_workers=0))
        for _ in range(state['cursor']):
            next(iterator)
        if state['cursor']:
            torch.set_rng_state(current_rng)
        return iterator

    iterator = loader()
    if saved_rng:
        restore_rng(saved_rng)  # restore AFTER model/optimizer/W&B/iterator setup
    optimizer.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if telemetry is not None:
            telemetry.start(model, tokenizer, ds, cfg, out, None, state['step'], saved_tracking)
            if saved_rng:
                restore_rng(saved_rng)
        if state['step'] == 0 and cfg.get('baseline_validation', True):
            baseline_rng = capture_rng()
            try:
                with precision_context(device, cfg['precision']):
                    baseline = evaluate_suite(model, tokenizer, cfg['data']['benchmarks'], 'validation',
                         batch_size=t['eval_batch_size'], max_length=None,
                         prompt_style='official_eval_human', calibration_bins=15)
                write_json(out / 'baseline_validation.json', baseline)
                print('PRETRAINED_BASELINE_VALIDATION', json.dumps(baseline), flush=True)
            finally:
                model.clear()
                restore_rng(baseline_rng)
        exposure = ExposureLog(out, state['step'])
        while state['step'] < t['max_steps'] and not state['finished']:
            model.train()
            if telemetry is not None:
                telemetry.begin_step(state['step'] + 1)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            sources, lm_value, token_value, target_tokens = [], 0., 0., 0
            for _ in range(accum):
                try:
                    batch = next(iterator)
                except StopIteration:
                    state['epoch'] += 1
                    state['cursor'] = 0
                    iterator = loader()
                    batch = next(iterator)
                state['cursor'] += 1
                sources.extend(batch.pop('sources'))
                metadata = batch.pop('tracking_metadata')
                exposure.observe(state['step'] + 1, state['cursor'], metadata)
                if telemetry is not None:
                    telemetry.capture_data(metadata)
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop('labels')
                target_tokens += int((labels[:, 1:] != -100).sum())
                if telemetry is not None:
                    telemetry.before_forward(batch)
                with precision_context(device, cfg['precision']):
                    outputs = model(**batch)
                    if cfg.get('ce_mode', 'native_full') == 'native_full':
                        lm = F.cross_entropy(outputs.logits[:, :-1].reshape(-1, outputs.logits.shape[-1]),
                            labels[:, 1:].reshape(-1), ignore_index=-100, label_smoothing=t['label_smoothing'])
                    elif cfg['ce_mode'] == 'chunked_equivalent':
                        lm = causal_lm_loss(outputs.logits, labels, t['label_smoothing'])
                    else:
                        raise ValueError('Unknown ce_mode')
                    token_aux = model.auxiliary_loss(batch['attention_mask'], include_task=False)
                    # This is the author's function, not our reconstruction.
                    loss = model.author_model.router_manager.get_auxiliary_loss(lm, batch['attention_mask'])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {state['step']}")
                if telemetry is not None:
                    telemetry.capture_micro(batch, labels)
                    telemetry.capture_gradients(lm, model.adapter_config.aux_weight * token_aux)
                loss.backward()
                lm_value += lm.detach().item() / accum
                token_value += token_aux.detach().item() / accum
                model.clear()
                del outputs, lm, token_aux, loss, labels, batch
            task_value = 0.
            if model.task_encoder is not None and model.adapter_config.task_aux != 'none':
                tokens = encode_source(tokenizer, sources, cfg['data'].get('task_aux_max_length', 1000)).to(device)
                with precision_context(device, cfg['precision']):
                    task_aux = model.task_auxiliary(tokens.input_ids, tokens.attention_mask)
                if not torch.isfinite(task_aux):
                    raise FloatingPointError('Nonfinite task auxiliary')
                if telemetry is not None:
                    telemetry.capture_task_aux(model.adapter_config.aux_weight * task_aux)
                # Direct author backward, after representative autograd.grad queries.
                model.author_model.router_manager.backward_auxiliary_loss_for_seq_router()
                task_value = task_aux.detach().item()
                model.clear()
                del task_aux, tokens
            if telemetry is not None:
                telemetry.before_optimizer()
            grads = [p.grad.detach().float() for p in model.parameters() if p.requires_grad and p.grad is not None]
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
            native_functions['clip_gradients'](model.author_model, native_args)
            lr_used = [g['lr'] for g in optimizer.param_groups]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
            state['step'] += 1
            state['examples_seen'] += len(sources)
            state['training_seconds'] += seconds
            step = state['step']
            exposure.completed = step
            record = {'global_step': step, 'train/lm_loss': lm_value, 'train/token_aux': token_value,
                      'train/task_aux': task_value,
                      'train/total_loss': lm_value + model.adapter_config.aux_weight * (token_value + task_value),
                      'train/grad_norm': float(norm), 'train/lr_min': min(lr_used), 'train/lr_max': max(lr_used),
                      'time/train_step_seconds': seconds, 'time/training_seconds': state['training_seconds'],
                      'train/target_tokens': target_tokens, 'train/examples_seen': state['examples_seen'],
                      'memory/peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0.}
            record.update({'train/backward_objective_sum': accum * (lm_value + model.adapter_config.aux_weight * token_value)
                           + model.adapter_config.aux_weight * task_value,
                           'memory/allocated_gib_now': torch.cuda.memory_allocated(device) / 2**30 if device.type == 'cuda' else 0.,
                           'memory/reserved_gib_now': torch.cuda.memory_reserved(device) / 2**30 if device.type == 'cuda' else 0.})
            improved = False
            if step % t['eval_every'] == 0 or step == t['max_steps']:
                before_eval = time.perf_counter()
                with precision_context(device, cfg['precision']):
                    metrics = evaluate_suite(model, tokenizer, cfg['data']['benchmarks'], 'validation',
                              batch_size=t['eval_batch_size'], max_length=cfg['data']['max_source_length'],
                              prompt_style=cfg['data']['eval_prompt'],
                              **({'calibration_bins': cfg['tracking'].get('calibration_bins', 15)} if telemetry is not None else {}))
                for name, item in metrics.items():
                    if name != 'average_accuracy':
                        record[f'validation/{name}'] = item['selection_accuracy']
                        if 'calibration' in item:
                            for key in ['option_nll', 'brier', 'ece', 'mean_confidence']:
                                record[f'validation/{name}/{key}'] = item['calibration'][key]
                score = metrics['average_accuracy']
                record['validation/average_accuracy'] = score
                record['time/validation_seconds'] = time.perf_counter() - before_eval
                improved = score > state['best_score']
                if improved:
                    state.update(best_score=score, best_step=step, stale=0)
                else:
                    state['stale'] += 1
                write_json(out / 'validation' / f'{step:06d}.json', metrics)
            state['finished'] = state['stale'] >= t['patience'] or step >= t['max_steps']
            if telemetry is not None:
                diagnostic_started = time.perf_counter()
                record.update(telemetry.end_step(step, final=state['finished'], token_aux=token_value, task_aux=task_value))
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                record['time/tracking_after_update_seconds'] = time.perf_counter() - diagnostic_started
            with history.open('a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
            if step % t['log_every'] == 0 or 'validation/average_accuracy' in record or any(k.startswith('tracking/') for k in record):
                console = {k: v for k, v in record.items() if not k.startswith('tracking/')
                           or k.startswith('tracking/routing_mean/') or k == 'tracking/probe/train_nll'}
                print(json.dumps(console), flush=True)
                if run:
                    run.log({k: v for k, v in record.items() if not k.startswith('tracking/')
                             or k.startswith('tracking/routing_mean/') or k == 'tracking/probe/train_nll'})
            if step % 50 == 0 or state['finished']:
                exposure.flush()
            if improved or step % t['save_every'] == 0 or state['finished']:
                exposure.flush()
                snapshot = {**state, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                            'rng': capture_rng(), 'epoch_rng': epoch_rng}
                if telemetry is not None:
                    snapshot['tracking_state'] = telemetry.state_dict()
                commit_checkpoint(model, tokenizer, out, cfg, snapshot, best=improved)
                print(f'CHECKPOINT_COMMITTED step={step} best_step={state["best_step"]}', flush=True)
                del snapshot
            if step in [20, 50] or 'time/validation_seconds' in record:
                val_seconds = record.get('time/validation_seconds', 0.)
                per_step = state['training_seconds'] / step
                remaining = t['max_steps'] - step
                estimate = (remaining * per_step + (remaining // t['eval_every']) * val_seconds) / 3600
                print('ETA_MAX_STEPS', json.dumps({'step': step, 'train_seconds_per_step': per_step,
                    'remaining_hours_train_plus_estimated_validation': estimate,
                    'validation_timing_available': bool(val_seconds),
                    'excludes': 'test, checkpoint I/O, extra scheduled diagnostic cost, runtime reconnects',
                    'early_stopping_can_reduce': True}), flush=True)
        # The held-out test is read only after validation selection has finished.
        restore_weights(model, resolve_checkpoint(out, 'best', verify=True))
        if telemetry is not None and telemetry.probe:
            from .upstream_telemetry import preserved_diagnostics
            with preserved_diagnostics(model):
                probabilities = telemetry._task_matrix([r['source'] for r in telemetry.probe])
            write_json(out / 'tracking/best_checkpoint_probe.json', {
                'step': state['best_step'], 'scope': 'fixed TRAIN probe at restored best; not unseen MMLU',
                'rows': telemetry.probe, 'probabilities': {k: p.tolist() for k,p in probabilities.items()}})
        with precision_context(device, cfg['precision']):
            metrics = evaluate_suite(model, tokenizer, cfg['data']['benchmarks'], 'test', out_dir=out / 'test',
                         batch_size=t['eval_batch_size'], max_length=cfg['data']['max_source_length'],
                         prompt_style=cfg['data']['eval_prompt'],
                         **({'calibration_bins': cfg['tracking'].get('calibration_bins', 15)} if telemetry is not None else {}))
        result = {**state, 'method': cfg.get('method'), 'seed': cfg['seed'], 'parameters': model.counts(),
                  'test': metrics, 'paper_accuracy_reproduced': 'not established; see notebook report for seed count and protocol differences'}
        exposure.flush()
        model.author_model.save_pretrained(str(out / 'author_export'))
        tokenizer.save_pretrained(out / 'author_export' / 'tokenizer')
        print('AUTHOR_EXPORT_SAVED', str(out / 'author_export'), flush=True)
        write_json(out / 'result.json', result)
        if run:
            run.summary.update({'test/average_accuracy': metrics['average_accuracy'],
                                'best_step': state['best_step'], 'best_validation': state['best_score']})
            for name, item in metrics.items():
                if name != 'average_accuracy':
                    run.summary[f'test/{name}'] = item['selection_accuracy']
                    if 'calibration' in item:
                        for key in ['option_nll', 'brier', 'ece', 'mean_confidence']:
                            run.summary[f'test/{name}/{key}'] = item['calibration'][key]
        return result
    finally:
        if telemetry is not None:
            telemetry.close()
        if run:
            run.finish()
        del iterator, optimizer, scheduler, model, ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
