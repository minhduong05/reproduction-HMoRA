import argparse
import json
from pathlib import Path
from .config import load_config, write_json, AdapterConfig


def main():
    parser = argparse.ArgumentParser(description="HMoRA independent reproduction workbench")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare-official-multitask")
    p.add_argument("--sources", required=True, help="JSON mapping five task names to local train parquet files")
    p.add_argument("--output", default="data/official/multitask_train.jsonl")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("prepare-flan")
    p.add_argument("--output", default="data/flan")
    p.add_argument("--revision", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rows", type=int, default=10_000_000)
    p.add_argument("--train-split-only", action="store_true")
    p = sub.add_parser("prepare-benchmarks")
    p.add_argument("--output", default="data/benchmarks")
    p.add_argument("--revisions", required=True, help="JSON mapping benchmark name to commit SHA")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--resume")
    p.add_argument("--seed", type=int)
    p.add_argument("--output")
    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--output", required=True)
    p = sub.add_parser("inspect-routing")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=100)
    p = sub.add_parser("plot-routing")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("generate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p = sub.add_parser("prepare-task-probe")
    p.add_argument("--output", default="data/mmlu_task_probe.jsonl")
    p.add_argument("--revision", required=True)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("analyze-task-routing")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--router")
    p = sub.add_parser("plot-task-tsne")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "prepare-official-multitask":
        from .official_data import prepare_official_multitask
        prepare_official_multitask(json.loads(Path(args.sources).read_text(encoding="utf-8")), args.output, args.seed)
    elif args.command == "prepare-flan":
        from .data import prepare_flan
        prepare_flan(args.output, args.revision, args.seed, args.rows, args.train_split_only)
    elif args.command == "prepare-benchmarks":
        from .benchmarks import prepare_benchmarks
        prepare_benchmarks(args.output, json.loads(Path(args.revisions).read_text()), args.seed)
    elif args.command == "train":
        from .train import train
        cfg = load_config(args.config)
        if args.seed is not None:
            cfg["seed"] = args.seed
        if args.output:
            cfg["output"] = args.output
        train(cfg, args.resume)
    elif args.command == "prepare-task-probe":
        from .task_analysis import prepare_task_probe
        prepare_task_probe(args.output, args.revision, args.seed)
    elif args.command == "plot-task-tsne":
        from .task_analysis import plot_task_tsne
        plot_task_tsne(args.input, args.output, args.seed)
    elif args.command in {"evaluate", "inspect-routing", "generate", "analyze-task-routing"}:
        from .checkpoint import checkpoint_metadata, restore_weights
        from .train import build_model, precision_context
        from .data import seed_everything
        meta = checkpoint_metadata(args.checkpoint)
        cfg = meta["run_config"]
        seed_everything(cfg.get("seed", 42))
        model, tok, device = build_model(cfg, str(Path(args.checkpoint) / "tokenizer"))
        restore_weights(model, args.checkpoint)
        with precision_context(device, cfg.get("precision", "bf16")):
            if args.command == "evaluate":
                from .evaluate import evaluate_suite
                result = evaluate_suite(model, tok, cfg["data"]["benchmarks"], args.split, args.output,
                        batch_size=cfg["training"].get("eval_batch_size", 4),
                        max_length=cfg["data"].get("max_source_length", 1024),
                        prompt_style=cfg["data"].get("eval_prompt", "official_eval_human"))
                print(json.dumps(result, indent=2))
            elif args.command == "inspect-routing":
                from .analysis import collect_routing
                collect_routing(model, tok, args.data, args.output, args.limit,
                         cfg["data"].get("max_source_length", 1024), cfg["data"].get("eval_prompt", "official_eval_human"))
            elif args.command == "analyze-task-routing":
                from .task_analysis import collect_task_pairs
                collect_task_pairs(model, tok, args.data, args.output, args.router,
                        cfg["training"].get("eval_batch_size", 4), cfg["data"].get("max_source_length", 1024))
            else:
                generate(model, tok, args.prompt, device, args.max_new_tokens,
                         cfg["data"].get("train_prompt", "qwen_user"))
    elif args.command == "summarize":
        from .analysis import summarize_runs
        print(json.dumps(summarize_runs(args.results, args.output), indent=2))
    elif args.command == "plot-routing":
        from .analysis import plot_routing
        plot_routing(args.input, args.output)


def generate(model, tokenizer, prompt, device, max_new_tokens, style):
    import torch
    from .data import wrap_prompt, encode_source
    model.eval()
    task = encode_source(tokenizer, [prompt]).to(device)
    encoded = encode_source(tokenizer, [wrap_prompt(prompt, style)]).to(device)
    ids = encoded.input_ids
    prefix = ids.shape[1]
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if ids.shape[1] >= model.backbone.config.max_position_embeddings:
                break
            outputs = model(ids, torch.ones_like(ids), task.input_ids, task.attention_mask)
            token = outputs.logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
            model.clear()
            if token.item() == tokenizer.eos_token_id:
                break
    print(tokenizer.decode(ids[0, prefix:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
