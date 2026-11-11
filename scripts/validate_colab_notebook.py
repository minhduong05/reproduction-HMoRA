"""Validate schema/syntax, inspect embedded files, optionally export for tests."""
import argparse
import ast
import json
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--export-dir', type=Path)
args = parser.parse_args()
nb = nbformat.read(ROOT / '01_HMoRA_Paper_Reproduction_Colab.ipynb', as_version=4)
nbformat.validate(nb)
written = {}
config = None
tracking = None
tracking_cells = 0
for i, cell in enumerate(nb.cells):
    if cell.cell_type != 'code':
        continue
    assert cell.execution_count is None and not cell.outputs, f'Unexpected saved output in cell {i}'
    if cell.source.startswith('%%writefile '):
        first, body = cell.source.split('\n', 1)
        name = first.removeprefix('%%writefile ').strip()
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT.resolve())
        assert name not in written, f'Duplicate file: {name}'
        assert body.rstrip() == path.read_text(encoding='utf-8').rstrip(), f'Stale embedded source: {name}'
        if name.endswith('.py'):
            tree = ast.parse(body, filename=name)
            if name == 'hmora/telemetry.py':
                tracking_cells += 1
                assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                                  and any(isinstance(t, ast.Name) and t.id == 'TRACKING_CONFIG' for t in node.targets))
                tracking = ast.literal_eval(assignment.value)
        elif name.endswith('.json'):
            json.loads(body)
        written[name] = body + '\n'
    else:
        ast.parse(cell.source, filename=f'cell-{i}')
        if cell.source.startswith('CONFIG ='):
            ns = {}
            exec(compile(cell.source, 'config-cell', 'exec'), ns)
            config = ns['CONFIG']
assert config is not None
assert config['data']['rows'] == 10_000_000
assert config['training']['batch_size'] * config['training']['accumulation_steps'] == 12
assert config['seeds'] == [42]
assert config['methods'] == ['hmora_base', 'hmora_light']
assert config['max_runs_per_session'] >= len(config['methods']) * len(config['seeds'])
report_cell = next(c.source for c in nb.cells if c.cell_type == 'code' and 'PAPER_REFERENCE =' in c.source)
assert 'observed_percent' in report_cell and 'single_seed_complete' in report_cell
assert 'observed_std_pp' not in report_cell and 'observed_mean_percent' not in report_cell
assert sum(config['data']['mixture'].values()) == 1
assert config['variants']['hmora_light']['eta_b'] == 2
assert tracking_cells == 1 and tracking['enabled'] is True
assert tracking['routing_every'] == 50 and tracking['gradient_every'] == 500
assert any('"tracking": copy.deepcopy(TRACKING_CONFIG)' in c.source for c in nb.cells if c.cell_type == 'code')
if args.export_dir:
    export = args.export_dir.resolve()
    export.mkdir(parents=True, exist_ok=True)
    for name, body in written.items():
        dest = export / name
        assert dest.resolve().is_relative_to(export)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding='utf-8')
    (export / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (export / 'tracking_config.json').write_text(json.dumps(tracking, indent=2), encoding='utf-8')
    (export / 'pytest.ini').write_text('[pytest]\npythonpath = .\ntestpaths = tests\n', encoding='utf-8')
    print(f'Exported {len(written)} files to {export}')
print(f'VALID: {len(nb.cells)} cells, {len(written)} embedded files, all code syntax, default protocol')
