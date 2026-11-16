"""Validate standalone notebook 02 and export exactly the shipped support code."""
import argparse
import ast
import json
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--export-dir', type=Path)
args = parser.parse_args()
nb = nbformat.read(ROOT / '02_HMoRA_Author_Code_Base_Colab.ipynb', as_version=4)
nbformat.validate(nb)
files, config, source_cells = {}, None, []
for i, cell in enumerate(nb.cells):
    if cell.cell_type != 'code':
        continue
    assert not cell.outputs and cell.execution_count is None
    if cell.source.startswith('%%writefile '):
        header, body = cell.source.split('\n', 1)
        name = header.removeprefix('%%writefile ').strip()
        assert (ROOT / name).resolve().is_relative_to(ROOT)
        assert name not in files
        assert body.rstrip() == (ROOT / name).read_text(encoding='utf-8').rstrip(), name
        if name.endswith('.py'):
            ast.parse(body)
        else:
            json.loads(body)
        files[name] = body + '\n'
    else:
        ast.parse(cell.source, filename=f'cell-{i}')
        source_cells.append(cell.source)
        if cell.source.startswith('CONFIG ='):
            scope = {}
            exec(compile(cell.source, 'config', 'exec'), scope)
            config = scope['CONFIG']
assert config['methods'] == ['hmora_base_author']
assert config['seeds'] == [42] and config['max_runs_per_session'] == 1
assert config['numeric_mode'] == 'author_fp32' and config['precision'] == 'fp32'
assert config['ce_mode'] == 'native_full'
assert config['baseline_validation'] and config['memory_preflight']
assert config['min_gpu_gib'] >= 75
assert config['training']['max_grad_norm'] is None
assert config['training']['batch_size'] * config['training']['accumulation_steps'] == 12
assert config['adapter']['semantics'] == 'official' and config['adapter']['scaling'] == 'rslora'
assert not any(config['adapter'][k] for k in ['hydra', 'share_qkv', 'share_up_gate', 'single_modules'])
assert config['adapter']['eta_b'] == 1
assert config['experiment_id'] != 'qwen2_paper_v1'
assert config['experiment_id'] == 'qwen2_author_base_seed42_v3'
assert 'hmora/upstream_figures.py' in files
assert any('FIGURES = plot_saved_run' in s for s in source_cells)
assert config['data']['rows'] == 10_000_000
assert config['packages']['wandb'] == '0.27.0' and config['packages']['peft'] == '0.13.2'
assert any('train_author_colab(RUN_CFG' in s for s in source_cells)
assert not any('train_colab(' in s for s in source_cells)
assert any('CUDA_VISIBLE_DEVICES' in s for s in source_cells)
assert 'hmora/upstream_bridge.py' in files and 'hmora/upstream_telemetry.py' in files
assert 'hmora/upstream_training.py' in files
assert any('repository_readiness(AUTHOR_DIR' in s for s in source_cells)
assert "test_updates_match_execution_of_unmodified_example_train" in files['tests/test_upstream_colab.py']
lock = json.loads(files['docs/UPSTREAM_COLAB_LOCK.json'])
assert lock['commit'] == config['upstream']['commit']
if args.export_dir:
    export = args.export_dir.resolve()
    export.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        path = export / name
        assert path.resolve().is_relative_to(export)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')
    (export / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (export / 'pytest.ini').write_text('[pytest]\npythonpath = .\n', encoding='utf-8')
    print(f'Exported {len(files)} files to {export}')
print(f'VALID author notebook: {len(nb.cells)} cells, {len(files)} embedded files, native-only one-seed config')
