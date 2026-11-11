"""Single-GPU paper schedule, W&B logging and committed resumable checkpoints.

Uses the independently implemented HMoRA modules. Does not claim the unavailable
author sample indices, hidden hyperparameters, CUDA parity, or reported accuracy.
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
from torch.utils.data import DataLoader, Sampler
from transformers import get_scheduler
from .config import write_json
from .data import seed_everything, training_dataset, SFTCollator, encode_source, file_sha256
from .colab_data import IndexedFLAN, verify_benchmarks
from .train import build_model, parameter_groups, precision_context
from .losses import causal_lm_loss
from .evaluate import evaluate_suite
from .checkpoint import save_checkpoint, restore_weights, checkpoint_metadata


class CursorBatches(Sampler):
    """Jump to the saved batch without re-tokenizing previously seen examples."""
    def __init__(self, size, batch_size, seed, cursor=0):
        self.order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
        self.batch_size, self.cursor = batch_size, cursor

    def __iter__(self):
        width = self.batch_size
        for start in range(self.cursor * width, len(self.order) - width + 1, width):
            yield self.order[start:start + width].tolist()

    def __len__(self):
        return max(0, len(self.order) // self.batch_size - self.cursor)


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


def train_colab(cfg, resume=True):
    """Use paper optimizer-step schedule even when comparing public module semantics."""
    t = cfg['training']
    if t.get('implementation', 'paper') != 'paper':
        raise ValueError('This runner implements the PAPER schedule, not example_train.py')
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
    seed_everything(cfg['seed'])
    model, tokenizer, device = build_model(cfg)
    source = cfg['data']['train']
    ds = IndexedFLAN(source) if source.endswith('.index.json') else training_dataset(source)
    bs, accum = t['batch_size'], t['accumulation_steps']
    if len(ds) < bs:
        raise ValueError('Dataset smaller than one complete batch')
    collator = SFTCollator(tokenizer, cfg['data']['max_source_length'],
                           cfg['data']['max_target_length'], cfg['data']['train_prompt'])
    optimizer = torch.optim.AdamW(parameter_groups(model, t['lr'], t['weight_decay']),
                                  betas=tuple(t.get('adam_betas', [.9, .999])),
                                  eps=t.get('adam_epsilon', 1e-8))
    scheduler = get_scheduler(t['scheduler'], optimizer, num_warmup_steps=t['warmup_steps'],
                              num_training_steps=t['max_steps'])
    state = {'step': 0, 'epoch': 0, 'cursor': 0, 'stale': 0, 'best_score': -1.,
             'best_step': 0, 'finished': False, 'training_seconds': 0., 'examples_seen': 0}
    saved_rng = None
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
        'effective_batch': bs * accum,
        'optimizer_groups': [{'lr': g['lr'], 'weight_decay': g['weight_decay'],
                              'parameters': sum(p.numel() for p in g['params'])} for g in optimizer.param_groups]}
    # Preserve the original environment and record each subsequent runtime separately.
    write_json(out / ('environment.json' if not last_pointer.exists() else
                     f"environment.resume-{state['step']}-{uuid.uuid4().hex[:8]}.json"), environment)
    history = out / 'history.jsonl'
    if history.exists():
        records = [json.loads(line) for line in history.read_text(encoding='utf-8').splitlines() if line.strip()]
        history.write_text(''.join(json.dumps(r) + '\n' for r in records if r['global_step'] <= state['step']), encoding='utf-8')
    run = _wandb(cfg, out)
    telemetry = None
    if cfg.get('tracking', {}).get('enabled', False):
        from .telemetry import TrainingTelemetry
        telemetry = TrainingTelemetry(cfg['tracking'])

    def loader():
        return iter(DataLoader(ds, batch_sampler=CursorBatches(len(ds), bs, cfg['seed'] + state['epoch'],
                               state['cursor']), collate_fn=(lambda rows: telemetry.collate(rows, collator)) if telemetry is not None else collator, num_workers=0,
                               generator=torch.Generator().manual_seed(cfg['seed'] + state['epoch'])))

    iterator = loader()
    if saved_rng:
        restore_rng(saved_rng)  # restore AFTER model/optimizer/W&B/iterator setup
    optimizer.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if telemetry is not None:
            telemetry.start(model, tokenizer, ds, cfg, out, run, state['step'], saved_tracking)
            if saved_rng:
                restore_rng(saved_rng)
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
                if telemetry is not None:
                    telemetry.capture_data(batch.pop('tracking_metadata'))
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop('labels')
                target_tokens += int((labels[:, 1:] != -100).sum())
                if telemetry is not None:
                    telemetry.before_forward(batch)
                with precision_context(device, cfg['precision']):
                    outputs = model(**batch)
                    lm = causal_lm_loss(outputs.logits, labels, t['label_smoothing'])
                    token_aux = model.auxiliary_loss(batch['attention_mask'], include_task=False)
                    loss = (lm + model.adapter_config.aux_weight * token_aux) / accum
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {state['step']}")
                if telemetry is not None:
                    telemetry.capture_micro(batch, labels)
                    telemetry.capture_gradients(lm / accum, model.adapter_config.aux_weight * token_aux / accum)
                loss.backward()
                lm_value += lm.detach().item() / accum
                token_value += token_aux.detach().item() / accum
                model.clear()
                del outputs, lm, token_aux, loss, labels, batch
            task_value = 0.
            if model.task_encoder is not None and model.adapter_config.task_aux != 'none':
                tokens = encode_source(tokenizer, sources, cfg['data']['max_source_length']).to(device)
                with precision_context(device, cfg['precision']):
                    task_aux = model.task_auxiliary(tokens.input_ids, tokens.attention_mask)
                if not torch.isfinite(task_aux):
                    raise FloatingPointError('Nonfinite task auxiliary')
                if telemetry is not None:
                    telemetry.capture_task_aux(model.adapter_config.aux_weight * task_aux)
                (model.adapter_config.aux_weight * task_aux).backward()
                task_value = task_aux.detach().item()
                model.clear()
                del task_aux, tokens
            if telemetry is not None:
                telemetry.before_optimizer()
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  t['max_grad_norm'], error_if_nonfinite=True)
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
            record = {'global_step': step, 'train/lm_loss': lm_value, 'train/token_aux': token_value,
                      'train/task_aux': task_value,
                      'train/total_loss': lm_value + model.adapter_config.aux_weight * (token_value + task_value),
                      'train/grad_norm': float(norm), 'train/lr_min': min(lr_used), 'train/lr_max': max(lr_used),
                      'time/train_step_seconds': seconds, 'time/training_seconds': state['training_seconds'],
                      'train/target_tokens': target_tokens, 'train/examples_seen': state['examples_seen'],
                      'memory/peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0.}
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
                    run.log(record)
            if improved or step % t['save_every'] == 0 or state['finished']:
                snapshot = {**state, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                            'rng': capture_rng()}
                if telemetry is not None:
                    snapshot['tracking_state'] = telemetry.state_dict()
                commit_checkpoint(model, tokenizer, out, cfg, snapshot, best=improved)
                del snapshot
        # The held-out test is read only after validation selection has finished.
        restore_weights(model, resolve_checkpoint(out, 'best', verify=True))
        with precision_context(device, cfg['precision']):
            metrics = evaluate_suite(model, tokenizer, cfg['data']['benchmarks'], 'test', out_dir=out / 'test',
                         batch_size=t['eval_batch_size'], max_length=cfg['data']['max_source_length'],
                         prompt_style=cfg['data']['eval_prompt'],
                         **({'calibration_bins': cfg['tracking'].get('calibration_bins', 15)} if telemetry is not None else {}))
        result = {**state, 'method': cfg.get('method'), 'seed': cfg['seed'], 'parameters': model.counts(),
                  'test': metrics, 'paper_accuracy_reproduced': 'not established; see notebook report for seed count and protocol differences'}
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
