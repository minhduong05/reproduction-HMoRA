"""Actual pinned-author classes, gradient/optimizer parity, tracking and resume."""
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM
from hmora.config import AdapterConfig
from hmora.data import OfficialSFTCollator, JsonlDataset, seed_everything
from hmora.upstream_bridge import load_author, inject_author, native_optimizer_groups

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = Path(os.environ.get('HMORA_UPSTREAM', ROOT.parent / 'HMoRA_author_reference'))
LOCK = ROOT / 'docs/UPSTREAM_COLAB_LOCK.json'
torch.set_num_threads(1)


def config(tmp_path):
    factory = runpy.run_path(str(ROOT / 'tests/test_colab.py'))['make_run']
    cfg = factory(tmp_path)
    cfg.update(method='hmora_base_author', numeric_mode='author_fp32', precision='fp32',
               upstream={'path': str(AUTHOR), 'lock': str(LOCK)},
               memory_preflight=False, baseline_validation=False, ce_mode='native_full')
    cfg['adapter'] = asdict(AdapterConfig(rank=2, experts=4, task_heads=16, dropout=.1,
                                         semantics='official', scaling='rslora'))
    cfg['training'].update(implementation='author_code_with_paper_schedule', max_grad_norm=None,
                           max_steps=3, warmup_steps=0)
    cfg['data'].update(train_pair_max_length=32, task_max_length=32, task_aux_max_length=24)
    return cfg


def tiny(cfg):
    from transformers import AutoTokenizer
    author = load_author(AUTHOR, LOCK)
    tokenizer = AutoTokenizer.from_pretrained(cfg['model']['name'])
    tokenizer.padding_side = 'left'
    backbone = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                       num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                       attention_dropout=0., max_position_embeddings=256, attn_implementation='eager'))
    wrapped = inject_author(backbone, author, cfg, tokenizer.convert_tokens_to_ids('?'))
    return wrapped, tokenizer, torch.device('cpu')


def fake_eval(model, tokenizer, root, split, out_dir=None, **kwargs):
    from hmora.benchmarks import SPECS
    return {**{k: {'selection_accuracy': .5} for k in SPECS}, 'average_accuracy': .5}


def weights(out):
    from safetensors.torch import load_file
    from hmora.upstream_runtime import resolve_checkpoint
    return load_file(str(resolve_checkpoint(out) / 'adapter.safetensors'))


def test_actual_author_forward_loss_gradients_and_alpha(tmp_path):
    cfg = config(tmp_path)
    seed_everything(7)
    model, tok, _ = tiny(cfg)
    for name, p in model.named_parameters():
        if 'mora_b' in name:
            torch.nn.init.normal_(p, std=.02)
    reference = copy.deepcopy(model.author_model)
    assert type(model.author_model.model.layers[0].mlp.gate_proj).__module__.startswith('_hmora_author_')
    assert any(n.endswith('.router.alpha') for n, p in model.named_parameters())
    assert all(not v.single and not v.shared_a for v in model.telemetry_adapters.values())
    rows = [{'source': 'Question ?', 'target': 'yes'}, {'source': 'Question one ?', 'target': 'no'}]
    batch = OfficialSFTCollator(tok, 32, 32)(rows)
    batch.pop('sources')
    labels = batch.pop('labels')
    outputs, gradients = [], []
    for native in [False, True]:
        target = reference if native else model
        seed_everything(11)
        if native:
            reference.router_manager.clear()
            hidden = reference.get_input_embeddings()(batch['task_input_ids'])
            task = reference.task_encoder(hidden, batch['task_attention_mask'])
            reference.router_manager.set_task_weight(task)
            out = reference(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], use_cache=False)
        else:
            out = model(**batch)
        lm = F.cross_entropy(out.logits[:, :-1].reshape(-1, out.logits.shape[-1]), labels[:, 1:].reshape(-1),
                             ignore_index=-100, label_smoothing=.1)
        manager = reference.router_manager if native else model.author_model.router_manager
        loss = manager.get_auxiliary_loss(lm, batch['attention_mask'])
        loss.backward()
        outputs.append(out.logits.detach())
        gradients.append({n.removeprefix('author_model.'): p.grad.clone() for n, p in target.named_parameters() if p.grad is not None})
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name], rtol=0, atol=0)
    assert any(g.abs().sum() > 0 for name, g in gradients[0].items() if name.endswith('.router.alpha'))


def test_memory_preflight_preserves_weights_rng_and_modes(tmp_path):
    from hmora.upstream_runtime import memory_preflight
    cfg = config(tmp_path)
    cfg['memory_preflight'] = True
    cfg['tracking'] = {'enabled': True, 'gradient_max_tensors': 12}
    cfg['data'].update(train_pair_max_length=12, task_max_length=12, task_aux_max_length=12)
    model, tokenizer, device = tiny(cfg)
    model.eval()
    before = {n: p.clone() for n, p in model.named_parameters()}
    rng = torch.get_rng_state()
    report = memory_preflight(model, device, cfg, tokenizer=tokenizer)
    assert report['native_eval_shapes']['max_wrapped_tokens'] > 0
    assert len(report['native_eval_shapes']['datasets']) == 14
    assert not model.training and torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None and torch.equal(before[n], p) for n, p in model.named_parameters())


def test_native_accumulation_optimizer_matches_reference(tmp_path, monkeypatch):
    import hmora.upstream_runtime as engine
    cfg = config(tmp_path)
    monkeypatch.setattr(engine, 'build_model', tiny)
    monkeypatch.setattr(engine, 'evaluate_suite', fake_eval)
    engine.train_author_colab(cfg)
    observed = weights(cfg['output'])
    # Straight native-author loop: loss.backward() without /accumulation, then
    # author's task-auxiliary backward and AdamW on every trainable parameter.
    seed_everything(cfg['seed'])
    model, tokenizer, _ = tiny(cfg)
    opt = torch.optim.AdamW(native_optimizer_groups(model, cfg), lr=cfg['training']['lr'], weight_decay=.01)
    loader = iter(torch.utils.data.DataLoader(JsonlDataset(cfg['data']['train']), batch_size=4,
                  shuffle=True, collate_fn=OfficialSFTCollator(tokenizer, 32, 32)))
    for step in range(3):
        sources = []
        for _ in range(3):
            batch = next(loader)
            sources.extend(batch.pop('sources'))
            labels = batch.pop('labels')
            output = model(**batch)
            lm = F.cross_entropy(output.logits[:, :-1].reshape(-1, output.logits.shape[-1]),
                                 labels[:, 1:].reshape(-1), ignore_index=-100, label_smoothing=.1)
            model.author_model.router_manager.get_auxiliary_loss(lm, batch['attention_mask']).backward()
            model.clear()
        task = tokenizer(sources, padding=True, truncation=True, max_length=24, add_special_tokens=False, return_tensors='pt')
        model.set_tasks(task.input_ids, task.attention_mask)
        model.author_model.router_manager.backward_auxiliary_loss_for_seq_router()
        model.clear()
        opt.step()
        opt.zero_grad(set_to_none=True)
    for name, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(observed[name], p, rtol=0, atol=0)
    exposures = [json.loads(x) for x in (Path(cfg['output']) / 'train_examples.jsonl').read_text().splitlines()]
    assert len(exposures) == 36 and exposures[-1]['step'] == 3
    exported = torch.load(Path(cfg['output']) / 'author_export/adapter_model.safetensors', weights_only=True)
    from safetensors.torch import load_file
    best = load_file(str(engine.resolve_checkpoint(cfg['output'], 'best') / 'adapter.safetensors'))
    assert set(exported) == {n.removeprefix('author_model.') for n in best}
    for name, value in best.items():
        torch.testing.assert_close(exported[name.removeprefix('author_model.')], value, rtol=0, atol=0)


def test_native_resume_matches_uninterrupted(tmp_path, monkeypatch):
    import hmora.upstream_runtime as engine
    cfg = config(tmp_path)
    monkeypatch.setattr(engine, 'build_model', tiny)
    monkeypatch.setattr(engine, 'evaluate_suite', fake_eval)
    commit = engine.commit_checkpoint
    def interrupted(model, tokenizer, out, config, state, best=False):
        path = commit(model, tokenizer, out, config, state, best)
        if state['step'] == 1:
            raise RuntimeError('simulated interruption')
        return path
    monkeypatch.setattr(engine, 'commit_checkpoint', interrupted)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        engine.train_author_colab(cfg)
    monkeypatch.setattr(engine, 'commit_checkpoint', commit)
    engine.train_author_colab(cfg)
    resumed = weights(cfg['output'])
    cfg2 = copy.deepcopy(cfg)
    cfg2['output'] = str(tmp_path / 'continuous')
    engine.train_author_colab(cfg2)
    continuous = weights(cfg2['output'])
    for name in resumed:
        torch.testing.assert_close(resumed[name], continuous[name], rtol=0, atol=0)


def test_all_native_telemetry_does_not_change_training(tmp_path, monkeypatch):
    import hmora.upstream_runtime as engine
    from hmora.upstream_telemetry import TRACKING_CONFIG
    cfg = config(tmp_path)
    monkeypatch.setattr(engine, 'build_model', tiny)
    monkeypatch.setattr(engine, 'evaluate_suite', fake_eval)
    engine.train_author_colab(cfg)
    plain = weights(cfg['output'])
    tracked = copy.deepcopy(cfg)
    tracked['output'] = str(tmp_path / 'tracked')
    tracked['tracking'] = copy.deepcopy(TRACKING_CONFIG)
    tracked['tracking'].update(routing_every=1, gradient_every=1, expert_every=1, rank_every=1, probe_every=1,
        ablation_every=1, probe_rows=2, probe_scan_rows=24, probe_batch_size=2, probe_max_source_length=12,
        probe_max_target_length=8, layers=[0, 1, 2, 3], expert_layers=[0, 2], ablation_layers=[2],
        expert_max_tokens=4, ablation_rows=2)
    engine.train_author_colab(tracked)
    measured = weights(tracked['output'])
    for name in plain:
        torch.testing.assert_close(plain[name], measured[name], rtol=0, atol=0)
    for name in ['routing', 'gradient_conflict', 'experts', 'ranks', 'task_probe', 'task_variants', 'ablations', 'updates', 'probe_history']:
        assert (Path(tracked['output']) / 'tracking' / f'{name}.jsonl').stat().st_size > 0
    # Exercise plots against real telemetry schemas, including best-vs-last labels.
    import matplotlib
    matplotlib.use('Agg')
    import pandas as pd
    from hmora.upstream_figures import plot_saved_run
    frame = pd.DataFrame([{'benchmark': k, 'paper_five_seed_mean_percent': 50.,
                           'test_seed42_percent': 50., 'delta_pp': 0.} for k in fake_eval(None,None,None,None)
                          if k != 'average_accuracy'])
    figures = plot_saved_run(tracked['output'], frame, layers=(0, 2, 3), show=False)
    assert len(figures) >= 7
    assert (Path(tracked['output']) / 'tracking/best_checkpoint_probe.json').exists()
    for item in figures:
        for suffix in ['png', 'pdf']:
            assert (Path(tracked['output']) / 'figures' / (item['figure'] + '.' + suffix)).stat().st_size > 1000


def test_evaluation_matches_actual_author_evaluator(tmp_path):
    import ast
    from types import SimpleNamespace
    from transformers import PreTrainedModel
    from hmora.evaluate import evaluate_benchmark
    from hmora.benchmarks import format_row
    cfg = config(tmp_path)
    model, tok, _ = tiny(cfg)
    for name, p in model.named_parameters():
        if 'mora_b' in name:
            torch.nn.init.normal_(p, std=.02)
    scope = {'torch': torch, 'PreTrainedModel': PreTrainedModel, 'DataLoader': torch.utils.data.DataLoader}
    scope['TARGET_MODULE_TYPE'] = load_author(AUTHOR, LOCK).TARGET_MODULE_TYPE
    files = [(AUTHOR / 'utils/data_process.py', {'format_source', 'format_source_for_qwen2', 'gen_few_shot_prompt', 'format_example'}),
             (AUTHOR / 'utils/evaluator.py', {'evaluate'})]
    for path, functions in files:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
        assert len(nodes) == len(functions)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    rows = [format_row('openbookqa', {'question_stem': q, 'choices': {'text': ['yes', 'no', 'one', 'two'],
            'label': list('ABCD')}, 'answerKey': a}) for q, a in [('Question ?', 'A'), ('Question one two ?', 'B')]]
    file = tmp_path / 'obqa.jsonl'
    file.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    observed = evaluate_benchmark(model, tok, file, batch_size=2, max_length=None)
    from hmora.upstream_evaluate import evaluate_author_benchmark
    actual_native = evaluate_author_benchmark(model, tok, file, 'openbookqa', batch_size=2,
                        predictions_path=tmp_path / 'native_predictions.jsonl', calibration_bins=15)
    native_rows = [{'source': r['source'], 'target_id': r['answer'], 'subject': r['subject']} for r in rows]
    loader = torch.utils.data.DataLoader(native_rows, batch_size=2, shuffle=False)
    expected, _, _ = scope['evaluate'](model.author_model, loader, tok,
        SimpleNamespace(num_few_shot=0, peft_model='hmora'), 'openbookqa', torch.device('cpu'))
    assert observed['accuracy'] == expected
    assert actual_native['accuracy'] == expected
    assert actual_native['calibration']['eligible_n'] == 2
    assert len((tmp_path / 'native_predictions.jsonl').read_text().splitlines()) == 2


def test_baseline_measurement_preserves_training_rng(tmp_path, monkeypatch):
    import hmora.upstream_runtime as engine
    cfg = config(tmp_path)
    monkeypatch.setattr(engine, 'build_model', tiny)
    def evaluator(*args, **kwargs):
        torch.rand(7)  # deliberately stress the baseline RNG guard
        return fake_eval(*args, **kwargs)
    monkeypatch.setattr(engine, 'evaluate_suite', evaluator)
    engine.train_author_colab(cfg)
    plain = weights(cfg['output'])
    cfg2 = copy.deepcopy(cfg)
    cfg2.update(output=str(tmp_path / 'baseline'), baseline_validation=True)
    engine.train_author_colab(cfg2)
    for name, value in weights(cfg2['output']).items():
        torch.testing.assert_close(value, plain[name], rtol=0, atol=0)


def test_updates_match_execution_of_unmodified_example_train(tmp_path, monkeypatch):
    """Execute the author's actual train() body, not a hand-written reference loop."""
    from types import SimpleNamespace
    import hmora.upstream_runtime as engine
    from hmora.upstream_training import example_functions
    cfg = config(tmp_path)
    cfg['training']['warmup_steps'] = 2
    cfg['data'].update(train_pair_max_length=1024, task_max_length=1024, task_aux_max_length=1000)
    # Different lengths exercise left padding and target masking in both paths.
    rows = [{'source': 'Question ' + 'one ' * (i % 4) + '?', 'target': 'yes' if i % 2 else 'no'}
            for i in range(36)]
    Path(cfg['data']['train']).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    monkeypatch.setattr(engine, 'build_model', tiny)
    monkeypatch.setattr(engine, 'evaluate_suite', fake_eval)
    captured = []
    original = engine.commit_checkpoint
    def capture(model, *args, **kwargs):
        captured.append({n: p.detach().clone() for n, p in model.author_model.named_parameters() if p.requires_grad})
        return original(model, *args, **kwargs)
    monkeypatch.setattr(engine, 'commit_checkpoint', capture)
    engine.train_author_colab(cfg)
    engine.author_seed(cfg)
    model, tokenizer, device = tiny(cfg)
    functions = example_functions(AUTHOR, LOCK, include_train=True,
                                  checkpoint_writer=lambda *a, **k: None)
    assert functions['train'].__code__.co_filename == str(AUTHOR / 'example_train.py')
    optimizer = torch.optim.AdamW(native_optimizer_groups(model, cfg), lr=cfg['training']['lr'], weight_decay=.01)
    args = SimpleNamespace(max_steps=3, num_epochs=1, accumulation_steps=3, label_smoothing=.1,
                           max_grad_norm=None, schedule_name='constant_with_warmup', warmup_steps=2)
    scheduler = functions['create_scheduler'](optimizer, args)
    expected = []
    hook = optimizer.register_step_post_hook(lambda *a, **k: expected.append(
        {n: p.detach().clone() for n, p in model.author_model.named_parameters() if p.requires_grad}))
    loader = torch.utils.data.DataLoader(JsonlDataset(cfg['data']['train']), batch_size=4, shuffle=True)
    functions['train'](model.author_model, optimizer, scheduler, tokenizer, loader, device, args)
    hook.remove()
    assert len(expected) == len(captured) == 3
    for observed, native in zip(captured, expected):
        assert observed.keys() == native.keys()
        for name in observed:
            torch.testing.assert_close(observed[name], native[name], rtol=0, atol=0)


def test_long_pair_tokenization_matches_native_functions(tmp_path):
    from transformers import AutoTokenizer
    from hmora.upstream_training import AuthorSFTCollator, example_functions
    cfg = config(tmp_path)
    tok = AutoTokenizer.from_pretrained(cfg['model']['name'])
    tok.padding_side = 'left'
    native = example_functions(AUTHOR, LOCK)
    rows = [{'source': 'Question ?', 'target': 'yes'},
            {'source': 'Question ' + 'one ' * 1200 + '?', 'target': 'no ' * 600}]
    batch = AuthorSFTCollator(tok, AUTHOR, LOCK)(rows)
    tokens = tok([native['format_source'](r['source']) for r in rows],
                 [native['format_target'](r['target']) for r in rows], padding=True, truncation=True,
                 max_length=1024, return_token_type_ids=True, return_tensors='pt', add_special_tokens=False)
    labels = tokens.input_ids.clone()
    labels[tokens.token_type_ids == 0] = -100
    torch.testing.assert_close(batch['input_ids'], tokens.input_ids, rtol=0, atol=0)
    torch.testing.assert_close(batch['attention_mask'], tokens.attention_mask, rtol=0, atol=0)
    torch.testing.assert_close(batch['labels'], labels, rtol=0, atol=0)
    assert batch['input_ids'].shape[1] == 1024 and batch['task_input_ids'].shape[1] == 1024


def test_all_seven_benchmark_formatters_match_original_source():
    import ast
    from hmora.benchmarks import format_row
    path = AUTHOR / 'utils/data_process.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
             (n.name.startswith('format_') or n.name == 'cat_options')]
    scope = {'choices': list('ABCDEFGHIJ')}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    four = {'text': ['one', 'two', 'yes', 'no'], 'label': list('ABCD')}
    fixtures = {
      'mmlu': {'subject': 'high_school_physics', 'question': 'Question ?', 'choices': four['text'], 'answer': 2},
      'mmlu_pro': {'category': 'Computer_Science', 'question': 'Question ?', 'options': list('abcdefghij'),
                   'answer': 'J', 'answer_index': 9},
      'arc_c': {'question': 'Question ?', 'choices': {'text': four['text'], 'label': list('1234')}, 'answerKey': '3'},
      'arc_e': {'question': 'Question ?', 'choices': four, 'answerKey': 'A'},
      'openbookqa': {'question_stem': 'Question ?', 'choices': four, 'answerKey': 'D'},
      'swag': {'startphrase': 'Question ?', **{f'ending{i}': x for i, x in enumerate(four['text'])}, 'label': 1},
      'commonsenseqa': {'question': 'Question ?', 'choices': {'text': list('abcde'), 'label': list('ABCDE')}, 'answerKey': 'E'},
    }
    for name, row in fixtures.items():
        native = scope['format_arc' if name in {'arc_c', 'arc_e'} else f'format_{name}'](copy.deepcopy(row))
        observed = format_row(name, row)
        assert observed['source'] == native['source'], name
        assert observed['answer'] == native['target_id'], name
