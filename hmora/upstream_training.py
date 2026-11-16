"""Call hash-locked example_train.py functions without package-name shadowing.

Function ASTs are compiled unchanged. The complete native train() is exposed for
parity tests; production adds the paper's selection, resume and measurements.
"""
import ast
from pathlib import Path
from typing import Optional
import torch
from torch import nn
from torch.utils.data import DataLoader
from peft import PeftModel
from tqdm import tqdm
from transformers import PreTrainedTokenizer, get_scheduler
from .upstream_bridge import load_author


def repository_readiness(root, lock):
    """Inventory the pinned public release, not a claim that Table 2 is reproducible."""
    import hashlib
    import subprocess
    import pyarrow.parquet as pq
    load_author(root, lock)
    root = Path(root)
    inventory = subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-r', '--name-only', 'HEAD'],
                                        text=True).splitlines()
    sample = root / 'dataset/example_data.parquet'
    parquet = pq.ParquetFile(sample)
    required = ['hmora/model.py', 'hmora/config.py', 'utils/setup.py', 'example_train.py',
                'utils/data_process.py', 'utils/evaluator.py', 'generate.ipynb']
    if not all((root / name).is_file() for name in required):
        raise ValueError('The pinned author release is missing a required component')
    return {'commit': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
            'tracked_files': inventory, 'native_components_present': required,
            'bundled_data_files': [p for p in inventory if p.startswith('dataset/')],
            'sample': {'path': 'dataset/example_data.parquet', 'rows': parquet.metadata.num_rows,
                       'columns': parquet.schema.names, 'bytes': sample.stat().st_size,
                       'sha256': hashlib.sha256(sample.read_bytes()).hexdigest()},
            'paper_training_rows': 10_000_000, 'bundled_sample_used_for_this_training': False,
            'training_implementation': 'actual pinned author classes and example functions; instrumented driver',
            'fully_archived_table2_experiment': False,
            'unavailable': ['authors exact 10M sampled indices and sampling seed/policy',
                            'authors exact benchmark subset indices',
                            'complete launch configuration and checkpoints for every Table 2 run'],
            'notebook_additions': ['paper validation/best/early stopping schedule',
                                  'Drive checkpoint and exact CPU-tested resume',
                                  'W&B and diagnostic probes', 'reconstructed FLAN and benchmark subsets'],
            'readme_quick_start': 'lightweight example, not the requested original HMoRA Table 2 configuration'}


def example_functions(root, lock, *, include_train=False, checkpoint_writer=None):
    author = load_author(root, lock)
    names = {'format_source', 'format_target', 'clip_gradients', 'create_scheduler'}
    if include_train:
        if checkpoint_writer is None:
            raise ValueError('Native train parity requires an explicit checkpoint writer')
        names.add('train')
    path = Path(root) / 'example_train.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError('Pinned example function inventory differs')
    scope = {'torch': torch, 'nn': nn, 'DataLoader': DataLoader, 'PeftModel': PeftModel,
             'PreTrainedTokenizer': PreTrainedTokenizer, 'Optional': Optional,
             'get_scheduler': get_scheduler, 'tqdm': tqdm,
             'TARGET_MODULE_TYPE': author.TARGET_MODULE_TYPE,
             'save_check_point': checkpoint_writer}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return {name: scope[name] for name in names}


class AuthorSFTCollator:
    """Native prompt/target functions and native pair-tokenization arguments."""
    def __init__(self, tokenizer, root, lock, max_length=1024, task_max_length=1024):
        self.tokenizer, self.max_length, self.task_max_length = tokenizer, max_length, task_max_length
        functions = example_functions(root, lock)
        self.source_formatter, self.target_formatter = functions['format_source'], functions['format_target']

    def __call__(self, rows):
        sources = [r['source'] for r in rows]
        if not all(isinstance(r['source'], str) and isinstance(r['target'], str) for r in rows):
            raise TypeError('Native example expects string source/target fields')
        task = self.tokenizer(sources, padding=True, truncation=True, max_length=self.task_max_length,
                              return_tensors='pt', add_special_tokens=False)
        tokens = self.tokenizer([self.source_formatter(s) for s in sources],
                  [self.target_formatter(r['target']) for r in rows], padding=True, truncation=True,
                  return_token_type_ids=True, return_tensors='pt', max_length=self.max_length,
                  add_special_tokens=False)
        labels = tokens.input_ids.clone()
        labels[tokens.token_type_ids == 0] = -100
        return {'input_ids': tokens.input_ids, 'attention_mask': tokens.attention_mask, 'labels': labels,
                'task_input_ids': task.input_ids, 'task_attention_mask': task.attention_mask, 'sources': sources}
