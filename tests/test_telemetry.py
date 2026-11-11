"""Telemetry must measure useful quantities WITHOUT changing the trained model."""
import copy
import json
import math
import random
import runpy
from pathlib import Path
import numpy as np
import pytest
import torch
from hmora.telemetry import (TRACKING_CONFIG, calibration_metrics, low_rank_spectrum, effective_rank,
                              task_information, preserved_diagnostics, intervene_router)
from hmora.colab_runtime import train_colab, resolve_checkpoint


def test_calibration_uses_all_options_and_stable_logsumexp():
    rows = [{'scores': [0., 0.], 'answer': 0}, {'scores': [0., 0.], 'answer': 1}]
    result = calibration_metrics(rows)
    assert result['option_nll'] == pytest.approx(math.log(2))
    assert result['brier'] == pytest.approx(.5)
    assert result['ece'] == pytest.approx(0.)
    assert result['mean_confidence'] == pytest.approx(.5)
    sure = calibration_metrics([{'scores': [10000., -10000.], 'answer': 0}])
    assert sure['option_nll'] == 0. and sure['brier'] == 0.


def test_spectrum_invariant_to_lora_factorization():
    torch.manual_seed(7)
    a, b = torch.randn(3, 8), torch.randn(7, 3)
    transform = torch.randn(3, 3) + torch.eye(3) * 3
    actual = low_rank_spectrum(a, b)
    expected = torch.linalg.svdvals(b @ a)[:3]
    torch.testing.assert_close(actual, expected)
    changed = low_rank_spectrum(transform @ a, b @ transform.inverse())
    torch.testing.assert_close(actual, changed)
    assert effective_rank(torch.zeros(3)) == 0.
    assert effective_rank(torch.ones(3)) == pytest.approx(3.)


def test_task_consistency_is_not_task_differentiation():
    labels = ['a', 'a', 'b', 'b']
    collapsed = task_information([1, 1, 1, 1], labels)
    assert collapsed['mi_bits'] == 0 and collapsed['adjusted_mi'] == 0
    distinct = task_information([1, 1, 2, 2], labels)
    assert distinct['mi_bits'] == pytest.approx(1.)
    assert distinct['adjusted_mi'] == pytest.approx(1.)
    assert not task_information([1, 2], ['a', 'b'])['available']


def test_diagnostic_context_restores_rng_modes_on_exception():
    class Model(torch.nn.Linear):
        def clear(self):
            pass
    model = Model(4, 4).train()
    from hmora.colab_runtime import capture_rng, restore_rng
    original = capture_rng()
    with pytest.raises(RuntimeError):
        with preserved_diagnostics(model):
            assert not model.training
            torch.rand(10)
            np.random.random()
            random.random()
            raise RuntimeError('simulated diagnostic failure')
    got = torch.rand(3), np.random.random(), random.random()
    restore_rng(original)
    expected = torch.rand(3), np.random.random(), random.random()
    assert model.training
    assert torch.equal(got[0], expected[0]) and got[1:] == expected[1:]


def test_interventions_restore_shared_gate_and_do_not_mutate_weights():
    from hmora.config import AdapterConfig
    from hmora.routing import HybridRouter
    router = HybridRouter(4, 4, 1, 3, AdapterConfig(experts=4, epsilon=2, mu=0, dropout=0))
    router.set_task(torch.randn(2, 4))
    inputs = torch.randn(2, 5, 4)
    before = {n: p.detach().clone() for n, p in router.named_parameters()}
    with intervene_router(router, 'drop_second_renorm'):
        first = router(inputs)
        assert (first > 0).sum(-1).eq(1).all()
        assert torch.equal(first, router(inputs))  # shared projection reuses changed cache
    assert router.gate is None and not router._forward_hooks
    assert all(torch.equal(before[n], p) for n, p in router.named_parameters())


def telemetry_cfg():
    config = copy.deepcopy(TRACKING_CONFIG)
    config.update(routing_every=1, early_steps=[], gradient_every=1, gradient_steps=[],
                  expert_every=1, rank_every=1, probe_every=1, ablation_every=1,
                  layers=[], router_modules=[], expert_layers=[0, 1, 2], expert_modules=['q_proj', 'down_proj'],
                  expert_max_tokens=4, probe_rows=4, probe_batch_size=2, probe_scan_rows=36,
                  probe_max_source_length=32, probe_max_target_length=8,
                  ablation_layers=[1], ablation_rows=2, ablation_max_routers=1)
    return config


def test_online_measurements_equal_uninstrumented_training_and_resume(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    import hmora.colab_runtime as runtime
    factory = runpy.run_path(str(Path(__file__).with_name('test_colab.py')))['make_run']
    cfg = factory(tmp_path)
    cfg['adapter'].update(epsilon=2., mu=0.)
    def evaluate(*args, **kwargs):
        return {'mmlu': {'selection_accuracy': .5}, 'average_accuracy': .5}
    monkeypatch.setattr(runtime, 'evaluate_suite', evaluate)
    from safetensors.torch import load_file
    train_colab(cfg)
    reference = load_file(str(resolve_checkpoint(cfg['output']) / 'adapter.safetensors'))
    observed = copy.deepcopy(cfg)
    observed['output'] = str(tmp_path / 'observed')
    observed['tracking'] = telemetry_cfg()
    class FakeRun:
        summary = {}
        def __init__(self):
            self.records = []
        def log(self, record):
            self.records.append(record)
        def finish(self):
            pass
    fake = FakeRun()
    monkeypatch.setattr(runtime, '_wandb', lambda *a: fake)
    train_colab(observed)
    actual = load_file(str(resolve_checkpoint(observed['output']) / 'adapter.safetensors'))
    assert all(torch.equal(reference[n], actual[n]) for n in reference)
    assert any(any(k.startswith('tracking/routing/') for k in r) for r in fake.records)
    folder = Path(observed['output']) / 'tracking'
    for name in ['routing', 'probe_history', 'experts', 'ranks', 'updates', 'gradient_conflict', 'ablations', 'task_probe', 'task_variants']:
        records = [json.loads(x) for x in (folder / f'{name}.jsonl').read_text().splitlines()]
        assert records and max(r['step'] for r in records) == 3
    # The gradient at B=0 is zero for A/LM, while B receives a gradient.
    conflicts = [json.loads(x) for x in (folder / 'gradient_conflict.jsonl').read_text().splitlines()]
    assert next(r for r in conflicts if r['step'] == 1 and r['group'] == 'A')['lm_norm'] == 0.
    assert next(r for r in conflicts if r['step'] == 1 and r['group'] == 'B')['lm_norm'] > 0.
    routes = [json.loads(x) for x in (folder / 'routing.jsonl').read_text().splitlines()]
    for row in routes:
        if row['kind'].startswith('gate'):
            assert .2689 <= row['second_mean'] <= .5001
            assert row['mean_entropy'] >= .5821
            assert sum(row['selection_fraction']) == pytest.approx(1.)
    interrupted = copy.deepcopy(observed)
    interrupted['output'] = str(tmp_path / 'resumed')
    original = runtime.commit_checkpoint
    class Interrupted(RuntimeError):
        pass
    def commit_and_interrupt(model, tokenizer, out, config, state, best=False):
        result = original(model, tokenizer, out, config, state, best)
        if state['step'] == 1:
            raise Interrupted()
        return result
    monkeypatch.setattr(runtime, 'commit_checkpoint', commit_and_interrupt)
    with pytest.raises(Interrupted):
        train_colab(interrupted)
    monkeypatch.setattr(runtime, 'commit_checkpoint', original)
    train_colab(interrupted)
    resumed = load_file(str(resolve_checkpoint(interrupted['output']) / 'adapter.safetensors'))
    assert all(torch.equal(actual[n], resumed[n]) for n in actual)
    resumed_folder = Path(interrupted['output']) / 'tracking'
    assert (resumed_folder / 'probe.json').read_bytes() == (folder / 'probe.json').read_bytes()
    for name in ['routing', 'gradient_conflict', 'task_probe', 'task_variants', 'ablations']:
        assert (resumed_folder / f'{name}.jsonl').read_bytes() == (folder / f'{name}.jsonl').read_bytes()
