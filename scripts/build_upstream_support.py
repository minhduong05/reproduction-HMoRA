"""Build an LF-normalized upstream source lock and native-model telemetry."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = ROOT.parent / 'HMoRA_author_reference'
COMMIT = '71b45b63f58a7ca30d1ec834174eeca16587a694'
FILES = ['hmora/__init__.py', 'hmora/config.py', 'hmora/model.py', 'example_train.py',
         'train.py', 'utils/setup.py', 'utils/evaluator.py', 'utils/data_process.py', 'utils/func.py']
lock = {'commit': COMMIT, 'url': 'https://github.com/LiaoMengqi/HMoRA.git',
        'hash_policy': 'sha256 of git blob with LF newlines', 'sha256_lf': {}}
for name in FILES:
    blob = subprocess.check_output(['git', '-C', str(AUTHOR), 'show', f'{COMMIT}:{name}'])
    lock['sha256_lf'][name] = hashlib.sha256(blob.replace(b'\r\n', b'\n')).hexdigest()
(ROOT / 'docs/UPSTREAM_COLAB_LOCK.json').write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8')
source = (ROOT / 'hmora/telemetry.py').read_text(encoding='utf-8')
start = source.index('def _parameter_group(')
end = source.index('\n\n@contextmanager', start)
source = source[:start] + '''def _parameter_group(name):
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
''' + source[end:]
source = source.replace('from .adapters import AdapterLinear\n', '')
source = source.replace("if not isinstance(module, AdapterLinear):\n                continue\n            parts = name.split('.')",
                        "if not hasattr(module, '_upstream_telemetry_view'):\n                continue\n            module = module._upstream_telemetry_view\n            parts = name.split('.')")
source = source.replace("['token_router', 'task_router', 'task_encoder', 'A', 'B']",
                        "['token_router', 'task_router', 'task_encoder', 'A', 'B', 'hybrid_alpha']")
source = source.replace('"gradient_max_tensors": 10', '"gradient_max_tensors": 12')
source = source.replace('"""Measurements inside ONE training run;',
                        '"""GENERATED native-author telemetry (build_upstream_support.py).\n\nMeasurements inside ONE training run;')
assert '_upstream_telemetry_view' in source
(ROOT / 'hmora/upstream_telemetry.py').write_text(source, encoding='utf-8')
print('Wrote docs/UPSTREAM_COLAB_LOCK.json and hmora/upstream_telemetry.py')
