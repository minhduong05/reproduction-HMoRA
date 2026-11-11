"""Execute the pinned author's evaluator, capture its EXISTING forwards.

The AST-selected functions are original code, not rewritten equations. Imports
are bound explicitly to avoid shadowing the author's package with our utilities.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import json
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedModel
from .benchmarks import SPECS, LETTERS, score_predictions
from .config import write_json
from .data import JsonlDataset
from .upstream_bridge import load_author


def author_evaluator(model):
    author = load_author(model.author_root, model.source_lock)
    scope = {'torch': torch, 'DataLoader': DataLoader, 'PreTrainedModel': PreTrainedModel,
             'TARGET_MODULE_TYPE': author.TARGET_MODULE_TYPE}
    for relative, functions in [
        ('utils/data_process.py', {'format_source', 'format_source_for_qwen2', 'gen_few_shot_prompt', 'format_example'}),
        ('utils/evaluator.py', {'evaluate'})]:
        path = Path(model.author_root) / relative
        tree = ast.parse(path.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
        if len(nodes) != len(functions):
            raise ValueError('Pinned evaluator function inventory differs')
        if 'evaluate' in functions:
            assignment = next(n for n in nodes[0].body if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == 'num_option' for t in n.targets))
            counts = ast.literal_eval(assignment.value)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope['evaluate'], counts


@torch.no_grad()
def evaluate_author_benchmark(model, tokenizer, path, name, batch_size=4, predictions_path=None, calibration_bins=0):
    from .upstream_runtime import capture_rng, restore_rng
    evaluate, counts = author_evaluator(model)
    rng = capture_rng()
    modes = [(module, module.training) for module in model.modules()]
    source = JsonlDataset(path)
    predictions, pending = [], []
    option_ids = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS[:counts[name]]]
    if any(len(x) != 1 for x in option_ids):
        raise ValueError('Author letter-logit scorer requires single-token letters')
    ids = [x[0] for x in option_ids]

    def collate(rows):
        pending[:] = rows
        return {'source': [r['source'] for r in rows], 'target_id': torch.tensor([r['answer'] for r in rows]),
                'subject': [r['subject'] for r in rows]}

    def observe(module, args, kwargs, output):
        # Same last-position logits and fixed option IDs as the author function.
        scores = output.logits[:, -1, ids]
        for row, values in zip(pending, scores):
            predictions.append({**row, 'prediction': int(values.argmax()),
                                'scores': values.float().cpu().tolist(), 'scored_num_choices': len(ids)})

    loader = DataLoader(source, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    handle = model.author_model.register_forward_hook(observe, with_kwargs=True)
    try:
        value, _, _ = evaluate(model.author_model, loader, tokenizer,
             SimpleNamespace(peft_model='hmora', num_few_shot=0), name, next(model.parameters()).device)
    finally:
        handle.remove()
        model.clear()
        for module, training in modes:
            module.training = training
        restore_rng(rng)
    result = score_predictions(predictions)
    chosen = result['macro_accuracy' if name in {'mmlu', 'mmlu_pro'} else 'accuracy']
    if abs(chosen - value) > 1e-12 or len(predictions) != len(source):
        raise ValueError('Captured predictions disagree with the actual author evaluator')
    result['selection_accuracy'] = float(value)
    if calibration_bins:
        from .upstream_telemetry import calibration_metrics
        eligible = [r for r in predictions if 0 <= r['answer'] < len(r['scores'])]
        if not eligible:
            raise ValueError('No labels fit the fixed native answer-option vocabulary')
        result['calibration'] = calibration_metrics(eligible, calibration_bins)
        result['calibration'].update(eligible_n=len(eligible), excluded_n=len(predictions)-len(eligible),
             scope='fixed author-scored option IDs; labels outside those IDs excluded from calibration only')
    if predictions_path:
        dest = Path(predictions_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in predictions), encoding='utf-8')
    return result


def evaluate_author_suite(model, tokenizer, root, split='validation', out_dir=None,
                          batch_size=4, calibration_bins=0, **reference_options):
    # Reference max_length/prompt fields are intentionally not applied: the
    # pinned native evaluator owns tokenization and performs NO truncation.
    results = {}
    for name in SPECS:
        results[name] = evaluate_author_benchmark(model, tokenizer, Path(root)/split/f'{name}.jsonl', name,
                  batch_size=batch_size, calibration_bins=calibration_bins,
                  predictions_path=Path(out_dir)/f'{name}.jsonl' if out_dir else None)
    results['average_accuracy'] = sum(r['selection_accuracy'] for r in results.values()) / len(SPECS)
    if out_dir:
        write_json(Path(out_dir)/'metrics.json', results)
    return results
