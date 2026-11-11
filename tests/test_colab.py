"""Meaningful offline checks for sampling, checkpoints, and exact CPU resume."""
import copy
import json
import random
import runpy
from pathlib import Path
import numpy as np
import pytest
import torch
from datasets import Dataset
from hmora.colab_data import sample_indices
from hmora.colab_runtime import CursorBatches, capture_rng, restore_rng, train_colab, resolve_checkpoint
from hmora.data import file_sha256
from hmora.benchmarks import SPECS


def test_complete_population_exact_mixture_and_reproducible_indices():
    ds = Dataset.from_dict({'task_source': ['P3', 'Flan2021', 'NIv2', 'CoT', 'P3'],
                            'split': ['train'] * 4 + ['validation']})
    indices, quotas, counts = sample_indices(ds, 1000, 42)
    assert len(indices) == 1000
    assert quotas == {'T0-SF': 525, 'Muffin': 315, 'SNI': 104, 'CoT': 56}
    assert counts['T0-SF'] == 2
    codes = np.array(['T0-SF', 'Muffin', 'SNI', 'CoT', 'T0-SF'])[indices]
    assert {k: int((codes == k).sum()) for k in quotas} == quotas
    assert np.array_equal(indices, sample_indices(ds, 1000, 42)[0])
    assert not np.array_equal(indices, sample_indices(ds, 1000, 43)[0])
    assert 4 not in sample_indices(ds, 1000, 42, split_train_only=True)[0]


def test_unknown_source_is_not_silently_mixed():
    ds = Dataset.from_dict({'task_source': ['unpublished'], 'split': ['train']})
    with pytest.raises(ValueError, match='Unknown'):
        sample_indices(ds, 10, 42)


def test_cursor_batches_resume_without_replaying_data():
    full = list(CursorBatches(25, 4, 42))
    assert list(CursorBatches(25, 4, 42, 3)) == full[3:]
    assert len(full) == 6
    assert len(set(sum(full, []))) == 24


def test_rng_roundtrip_all_cpu_generators():
    state = capture_rng()
    expected = random.random(), np.random.random(), torch.rand(3)
    restore_rng(state)
    actual = random.random(), np.random.random(), torch.rand(3)
    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2])


def make_run(root):
    factory = runpy.run_path(str(Path(__file__).with_name('test_pipeline.py')))['make_local_model']
    base = root / 'base'
    factory(base)
    train_file = root / 'train.jsonl'
    train_file.write_text(''.join(json.dumps({'source': 'Question one ?', 'target': 'yes' if i % 2 else 'no'})
                                  + '\n' for i in range(36)), encoding='utf-8')
    bench = root / 'benchmarks'
    manifest = {'subsets': {}}
    for name, spec in SPECS.items():
        for split, count in [('validation', spec[3]), ('test', spec[5])]:
            file = bench / split / f'{name}.jsonl'
            file.parent.mkdir(parents=True, exist_ok=True)
            # Real Table 7 counts are required; mock evaluation below avoids costly forwards.
            row = {'source': 'Question ?', 'num_choices': 4, 'answer': 0, 'subject': 'one'}
            file.write_text((json.dumps(row) + '\n') * count, encoding='utf-8')
            start = 0 if split == 'validation' else spec[3]
            manifest['subsets'][f'{split}/{name}'] = {'count': count, 'sha256': file_sha256(file),
                 'original_split': spec[2] if split == 'validation' else spec[4],
                 'indices': list(range(start, start + count))}
    (bench / 'benchmark_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return {'model': {'name': str(base), 'revision': 'local'}, 'device': 'cpu', 'precision': 'fp32',
            'seed': 42, 'method': 'tiny', 'output': str(root / 'run'),
            'adapter': {'rank': 2, 'experts': 4, 'task_heads': 4, 'dropout': .1},
            'data': {'train': str(train_file), 'benchmarks': str(bench), 'max_source_length': 32,
                     'max_target_length': 8, 'train_prompt': 'plain', 'eval_prompt': 'plain'},
            'training': {'lr': .001, 'max_steps': 3, 'batch_size': 4, 'accumulation_steps': 3,
                         'warmup_steps': 0, 'scheduler': 'constant_with_warmup', 'weight_decay': .01,
                         'eval_every': 1, 'patience': 10, 'eval_batch_size': 4, 'label_smoothing': .1,
                         'max_grad_norm': 1., 'save_every': 1, 'log_every': 1},
            'wandb': {'enabled': False}}


def test_colab_train_commit_resume_matches_uninterrupted(tmp_path, monkeypatch):
    import hmora.colab_runtime as runtime
    torch.set_num_threads(1)
    cfg = make_run(tmp_path)
    calls = []
    def evaluate(model, tokenizer, root, split, out_dir=None, **kwargs):
        calls.append(split)
        return {'mmlu': {'selection_accuracy': .5}, 'average_accuracy': .5}
    monkeypatch.setattr(runtime, 'evaluate_suite', evaluate)
    original = runtime.commit_checkpoint
    class Interrupted(RuntimeError):
        pass
    def interrupt_after_commit(model, tokenizer, out, config, state, best=False):
        result = original(model, tokenizer, out, config, state, best)
        if state['step'] == 1:
            raise Interrupted()
        return result
    monkeypatch.setattr(runtime, 'commit_checkpoint', interrupt_after_commit)
    with pytest.raises(Interrupted):
        train_colab(cfg)
    assert calls == ['validation']  # never inspect test during checkpoint selection
    monkeypatch.setattr(runtime, 'commit_checkpoint', original)
    result = train_colab(cfg)
    assert result['step'] == 3 and calls[-1] == 'test'
    from safetensors.torch import load_file
    resumed = load_file(str(resolve_checkpoint(cfg['output']) / 'adapter.safetensors'))
    uninterrupted_cfg = copy.deepcopy(cfg)
    uninterrupted_cfg['output'] = str(tmp_path / 'uninterrupted')
    train_colab(uninterrupted_cfg)
    uninterrupted = load_file(str(resolve_checkpoint(uninterrupted_cfg['output']) / 'adapter.safetensors'))
    assert all(torch.equal(resumed[k], uninterrupted[k]) for k in resumed)
    history = [json.loads(x) for x in (Path(cfg['output']) / 'history.jsonl').read_text().splitlines()]
    assert [x['global_step'] for x in history] == [1, 2, 3]
    assert len(list((Path(cfg['output']) / 'checkpoints').iterdir())) <= 3
    # A completed run is idempotent and a changed config cannot overwrite it.
    assert train_colab(cfg)['step'] == 3
    changed = copy.deepcopy(cfg)
    changed['training']['lr'] *= 2
    with pytest.raises(ValueError, match='config changed'):
        train_colab(changed)
    checkpoint = resolve_checkpoint(cfg['output'])
    with (checkpoint / 'adapter.safetensors').open('ab') as f:
        f.write(b'corrupted')
    with pytest.raises(ValueError, match='corrupt'):
        resolve_checkpoint(cfg['output'], verify=True)
