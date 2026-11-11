"""Full FLAN population with a portable, exact-quota 10M-row index.

The index is a reconstruction, NOT the authors' unpublished sample list.
Arrow remains memory-mapped in the local Hugging Face cache; only the index and
manifest need to persist on Drive. There is no 10M-row Python list of examples.
"""
from pathlib import Path
import json
import numpy as np
from torch.utils.data import Dataset
from .config import write_json
from .data import MIX_WEIGHTS, SOURCE_MAP, file_sha256


def sample_indices(source, rows, seed, split_train_only=False, batch_size=65536):
    """Scan all metadata, then sample WITH replacement inside each mixture."""
    codes = np.full(len(source), 255, dtype=np.uint8)
    names = list(MIX_WEIGHTS)
    for start in range(0, len(source), batch_size):
        batch = source[start:start + batch_size]
        raw = np.asarray(batch['task_source'], dtype=object)
        unknown = set(raw) - set(SOURCE_MAP)
        if unknown:
            raise ValueError(f'Unknown task_source values: {unknown}')
        local = np.array([names.index(SOURCE_MAP[x]) for x in raw], dtype=np.uint8)
        if split_train_only:
            local[np.asarray(batch['split']) != 'train'] = 255
        codes[start:start + len(raw)] = local
        if start % (batch_size * 16) == 0:
            print(f'Metadata: {start:,}/{len(source):,}', flush=True)
    quotas = {k: int(rows * w) for k, w in MIX_WEIGHTS.items()}
    quotas[names[0]] += rows - sum(quotas.values())
    rng = np.random.default_rng(seed)
    selected = np.empty(rows, dtype=np.int64)
    counts, cursor = {}, 0
    for code, name in enumerate(names):
        pool = np.flatnonzero(codes == code)
        counts[name] = len(pool)
        if not len(pool):
            raise ValueError(f'Empty FLAN mixture: {name}')
        n = quotas[name]
        selected[cursor:cursor + n] = rng.choice(pool, size=n, replace=True)
        cursor += n
    rng.shuffle(selected)
    return selected, quotas, counts


def prepare_index(root, revision, rows=10_000_000, seed=42, split_train_only=False):
    from datasets import load_dataset
    root = Path(root)
    manifest_path = root / 'flan.index.json'
    expected = dict(dataset='sordonia/flan-10k-flat', revision=revision,
                    rows=rows, seed=seed, split_train_only=split_train_only)
    if manifest_path.exists():
        meta = json.loads(manifest_path.read_text(encoding='utf-8'))
        if any(meta[k] != v for k, v in expected.items()):
            raise ValueError('FLAN manifest differs from config; choose a new data directory')
        if file_sha256(root / meta['index_file']) != meta['index_sha256']:
            raise ValueError('Corrupt FLAN sample index')
        return manifest_path
    if rows < 1:
        raise ValueError('rows must be positive')
    root.mkdir(parents=True, exist_ok=True)
    # Downloads the complete dataset, not the sample parquet in the GitHub repo.
    source = load_dataset(expected['dataset'], split='train', revision=revision)
    metadata = source.select_columns(['task_source', 'split'])
    selected, quotas, counts = sample_indices(metadata, rows, seed, split_train_only)
    index = root / 'sample_indices.npy'
    np.save(index, selected, allow_pickle=False)
    write_json(manifest_path, {**expected, 'population_rows': len(source),
               'source_fingerprint': source._fingerprint,
               'index_file': index.name, 'index_sha256': file_sha256(index),
               'mixture_quotas': quotas, 'pool_counts': counts,
               'sampling': 'seeded NumPy choice WITH replacement in each mixture, then shuffle',
               'authors_indices_available': False})
    return manifest_path


class IndexedFLAN(Dataset):
    def __init__(self, manifest_path):
        from datasets import load_dataset
        path = Path(manifest_path)
        self.meta = json.loads(path.read_text(encoding='utf-8'))
        index = path.parent / self.meta['index_file']
        if file_sha256(index) != self.meta['index_sha256']:
            raise ValueError('FLAN index checksum mismatch')
        self.indices = np.load(index, mmap_mode='r', allow_pickle=False)
        self.source = load_dataset(self.meta['dataset'], split='train', revision=self.meta['revision'])
        if len(self.indices) != self.meta['rows'] or len(self.source) != self.meta['population_rows']:
            raise ValueError('FLAN index/population row count mismatch')
        if self.source._fingerprint != self.meta['source_fingerprint']:
            raise ValueError('Dataset fingerprint differs; inspect library versions and source revision')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = int(self.indices[index])
        row = self.source[original]
        return {'source': row['source'], 'target': row['target'], 'original_index': original,
                'task_source': row.get('task_source', 'unknown'), 'task_name': row.get('task_name', 'unknown')}


def verify_benchmarks(root):
    """Require all Table 7 counts, byte checksums, and disjoint source indices."""
    from .benchmarks import SPECS
    from .data import JsonlDataset
    root = Path(root)
    meta = json.loads((root / 'benchmark_manifest.json').read_text(encoding='utf-8'))
    for name, spec in SPECS.items():
        records = []
        for split, count in [('validation', spec[3]), ('test', spec[5])]:
            item = meta['subsets'][f'{split}/{name}']
            path = root / split / f'{name}.jsonl'
            if item['count'] != count or len(JsonlDataset(path)) != count:
                raise ValueError(f'Table 7 count mismatch: {split}/{name}')
            if file_sha256(path) != item['sha256']:
                raise ValueError(f'Benchmark checksum mismatch: {path}')
            records.append(item)
        a, b = records
        if a['original_split'] == b['original_split'] and set(a['indices']) & set(b['indices']):
            raise ValueError(f'Validation/test overlap: {name}')
    return meta
