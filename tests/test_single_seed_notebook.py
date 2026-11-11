"""Execute the real notebook dispatcher/report with mock results, no GPU/network."""
import json
from pathlib import Path
import pandas as pd
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / '01_HMoRA_Paper_Reproduction_Colab.ipynb'


def notebook_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return [''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code']


def configured(tmp_path):
    from hmora.config import AdapterConfig
    cells = notebook_cells()
    ns = {'Path': Path, 'AdapterConfig': AdapterConfig, 'RUN_ROOT': tmp_path / 'runs', 'FLAN_MANIFEST': tmp_path / 'flan.index.json',
          'BENCH_DIR': tmp_path / 'benchmarks'}
    exec(next(c for c in cells if c.startswith('CONFIG =')), ns)
    exec(next(c for c in cells if 'def make_run_config(' in c), ns)
    return ns


def test_one_call_dispatches_both_methods_only_seed42_and_skips_completed(tmp_path, monkeypatch):
    import hmora.colab_runtime as runtime
    ns = configured(tmp_path)
    calls = []
    def fake_train(cfg, resume):
        calls.append((cfg['method'], cfg['seed']))
        out = Path(cfg['output'])
        out.mkdir(parents=True, exist_ok=True)
        result = {'test': {'average_accuracy': .5}}
        (out / 'result.json').write_text(json.dumps(result), encoding='utf-8')
        return result
    monkeypatch.setattr(runtime, 'train_colab', fake_train)
    train_cell = next(c for c in notebook_cells() if c.startswith('from hmora.colab_runtime import train_colab'))
    exec(train_cell, ns)
    assert calls == [('hmora_base', 42), ('hmora_light', 42)]
    assert ns['completed_this_session'] == 2
    exec(train_cell, ns)
    assert len(calls) == 2 and ns['completed_this_session'] == 0


def result_file(root, method, seed, score):
    names = ['mmlu', 'mmlu_pro', 'arc_c', 'arc_e', 'openbookqa', 'swag', 'commonsenseqa']
    data = {'best_step': 200, 'parameters': {'trainable_percent_of_base': 6.31},
            'test': {name: {'selection_accuracy': score} for name in names}}
    data['test']['average_accuracy'] = score
    path = root / method / f'seed{seed}'
    path.mkdir(parents=True, exist_ok=True)
    (path / 'result.json').write_text(json.dumps(data), encoding='utf-8')


def test_report_uses_seed42_direct_score_and_ignores_other_seeds(tmp_path):
    ns = configured(tmp_path)
    root = ns['RUN_ROOT']
    result_file(root, 'hmora_base', 42, .5)
    result_file(root, 'hmora_light', 42, .6)
    result_file(root, 'hmora_base', 43, .99)
    ns['display'] = lambda frame: None
    ns['json'] = json
    report = next(c for c in notebook_cells() if 'PAPER_REFERENCE =' in c)
    exec(report, ns)
    frame = pd.read_csv(root / 'paper_comparison.csv')
    assert len(frame) == 16 and frame['seed'].eq(42).all()
    assert frame['status'].eq('single_seed_complete').all() and frame['runs'].eq(1).all()
    assert frame[frame['method'] == 'hmora_base']['observed_percent'].eq(50.).all()
    assert frame[frame['method'] == 'hmora_light']['observed_percent'].eq(60.).all()
    avg = frame[(frame['method'] == 'hmora_base') & (frame['metric'] == 'average_accuracy')].iloc[0]
    assert avg['paper_five_seed_mean_percent'] == 64.16
    assert avg['delta_pp'] == pytest.approx(50 - 64.16)
    assert 'observed_std_pp' not in frame and 'observed_mean_percent' not in frame


def test_report_marks_missing_method_without_requesting_more_seeds(tmp_path):
    ns = configured(tmp_path)
    result_file(ns['RUN_ROOT'], 'hmora_base', 42, .5)
    ns.update(json=json, display=lambda frame: None)
    exec(next(c for c in notebook_cells() if 'PAPER_REFERENCE =' in c), ns)
    frame = ns['comparison']
    missing = frame[frame['method'] == 'hmora_light']
    assert missing['status'].eq('NOT_RUN').all()
    assert missing['observed_percent'].isna().all()
