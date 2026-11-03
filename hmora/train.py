"""Single-device reference trainer. Optimizer steps, never microsteps, drive eval."""
from contextlib import nullcontext
from pathlib import Path
import json
import math
import platform
import time
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
import transformers
from .config import AdapterConfig, write_json
from .model import HMoRA
from .data import seed_everything, training_dataset, SFTCollator, OfficialSFTCollator, encode_source, file_sha256
from .losses import causal_lm_loss
from .evaluate import evaluate_suite
from .checkpoint import save_checkpoint, restore_weights, checkpoint_metadata


def precision_context(device, precision):
    if precision == "bf16":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise ValueError("bf16 requires a supporting CUDA GPU; use precision: fp32 on CPU")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision != "fp32":
        raise ValueError("Supported precision: fp32/bf16")
    return nullcontext()


def build_model(cfg, tokenizer_path=None):
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    precision = cfg.get("precision", "bf16")
    precision_context(device, precision)  # validate before loading GBs of weights
    model_cfg = cfg["model"]
    if not model_cfg.get("revision"):
        raise ValueError("Set model.revision to a model commit SHA (or explicit revision)")
    # Full FT keeps fp32 master parameters/Adam moments; bf16 is compute autocast.
    # PEFT stores the frozen backbone in bf16 and keeps new trainables in fp32.
    official = cfg["adapter"].get("semantics") == "official"
    dtype = torch.bfloat16 if precision == "bf16" and not cfg.get("full_ft", False) and not official else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_cfg["name"],
                  **({} if tokenizer_path else {"revision": model_cfg["revision"]}))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" if official else "right"
    ids = [tokenizer.convert_tokens_to_ids("?")] if official else tokenizer.encode("?", add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError("Expected a single-token question mark for task embedding initialization")
    backbone = AutoModelForCausalLM.from_pretrained(model_cfg["name"], revision=model_cfg["revision"],
                torch_dtype=dtype, attn_implementation="eager", trust_remote_code=False)
    model = HMoRA(backbone, AdapterConfig(**cfg["adapter"]), ids[0], cfg.get("full_ft", False)).to(device)
    if cfg.get("parameter_dtype") == "bf16":
        if precision != "bf16":
            raise ValueError("parameter_dtype: bf16 requires precision: bf16")
        model.to(dtype=torch.bfloat16)
    return model, tokenizer, device


def parameter_groups(model, lr, wd):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        multiplier = model.adapter_config.eta_b if "lora_b" in name else 1.0
        decay = wd if model.adapter_config.semantics == "official" else (0.0 if p.ndim < 2 or name.endswith("bias") else wd)
        groups.setdefault((multiplier, decay), []).append(p)
    return [{"params": ps, "lr": lr * multiplier, "weight_decay": decay}
            for (multiplier, decay), ps in groups.items()]


def train(cfg, resume=None):
    seed = cfg.get("seed", 42)
    seed_everything(seed)
    t = cfg["training"]
    official_training = t.get("implementation", "paper") == "official"
    selection = t.get("checkpoint_selection", "validation")
    if selection not in {"validation", "last"}:
        raise ValueError("checkpoint_selection must be validation or last")
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "history.jsonl").exists() and not resume:
        raise FileExistsError(f"Run already exists: {out}. Use --resume or a new output directory")
    accum = t.get("accumulation_steps", 3)
    batch_size = t.get("batch_size", 4)
    if accum < 1 or batch_size < 1 or t["max_steps"] < 1:
        raise ValueError("Batch sizes and max_steps must be positive")
    if batch_size * accum != 12 and not official_training and not cfg.get("allow_nonpaper_batch", False):
        raise ValueError("Paper effective batch size is 12; set allow_nonpaper_batch for smoke runs")
    # Fail before training if any validation or test split is missing.
    from .benchmarks import SPECS
    for split in (["validation", "test"] if selection == "validation" else []):
        for benchmark in SPECS:
            if not (Path(cfg["data"]["benchmarks"]) / split / f"{benchmark}.jsonl").exists():
                raise FileNotFoundError(f"Prepare {split}/{benchmark} before training")
    model, tokenizer, device = build_model(cfg)
    ds = training_dataset(cfg["data"]["train"])
    if len(ds) < batch_size and not official_training:
        raise ValueError("Training dataset smaller than one microbatch")
    collator = SFTCollator(tokenizer, cfg["data"].get("max_source_length", 1024),
                           cfg["data"].get("max_target_length", 512), cfg["data"].get("train_prompt", "qwen_user"))
    if official_training:
        collator = OfficialSFTCollator(tokenizer, cfg["data"].get("max_length", 1024),
                                      cfg["data"].get("max_source_length", 1024))
    max_steps = t["max_steps"]
    if official_training:
        # Upstream stops at step > max_steps and drops incomplete accumulation
        # after num_epochs. Keep these observable behaviors in this profile.
        batches_per_epoch = math.ceil(len(ds) / batch_size)
        max_steps = min(max_steps + 1, t.get("num_epochs", 1) * batches_per_epoch // accum)
        if max_steps < 1:
            raise ValueError("Not enough microbatches for one optimizer step within num_epochs")
    optimizer = torch.optim.AdamW(parameter_groups(model, t["lr"], t.get("weight_decay", .01)))
    scheduler = get_scheduler(t.get("scheduler", "constant_with_warmup"), optimizer,
                              num_warmup_steps=t.get("warmup_steps", 500), num_training_steps=t["max_steps"])
    env = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
           "model_commit": getattr(model.backbone.config, "_commit_hash", None), "parameters": model.counts(),
           "effective_batch_size": batch_size * accum, "train_sha256": file_sha256(cfg["data"]["train"])}
    benchmark_manifest = Path(cfg["data"].get("benchmarks", "data/benchmarks")) / "benchmark_manifest.json"
    if benchmark_manifest.exists():
        env["benchmark_manifest_sha256"] = file_sha256(benchmark_manifest)
    write_json(out / "run_config.json", cfg)
    write_json(out / "environment.json", env)
    print(json.dumps(env, indent=2), flush=True)

    step, epoch, cursor, stale, best, best_step = 0, 0, 0, 0, -1.0, 0
    pending_rng = None
    if resume:
        meta = checkpoint_metadata(resume)
        if meta["run_config"] != cfg:
            raise ValueError("Resume config must exactly match checkpoint config")
        restore_weights(model, resume)
        state = torch.load(Path(resume) / "training_state.pt", map_location=device, weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, epoch, cursor = state["step"], state["epoch"], state["cursor"]
        stale, best, best_step = state["stale"], state["best"], state["best_step"]
        pending_rng = state
        if step >= max_steps:
            raise ValueError("This checkpoint has completed max_steps; use a new run config to extend training")

    def loader_at(ep, skip=0):
        generator = torch.Generator().manual_seed(seed + ep)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=not official_training, collate_fn=collator,
                            generator=generator, num_workers=0)
        iterator = iter(loader)
        for _ in range(skip):
            next(iterator)
        return iterator

    iterator = loader_at(epoch, cursor)
    if pending_rng:
        torch.set_rng_state(pending_rng["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([r.cpu() for r in pending_rng["cuda_rng"]])
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    while step < max_steps:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_started = time.perf_counter()
        model.train()
        sources, lm_total, aux_total = [], 0.0, 0.0
        for _ in range(accum):
            try:
                batch = next(iterator)
            except StopIteration:
                epoch, cursor = epoch + 1, 0
                iterator = loader_at(epoch)
                batch = next(iterator)
            cursor += 1
            sources.extend(batch.pop("sources"))
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with precision_context(device, cfg.get("precision", "bf16")):
                outputs = model(**batch)
                lm = causal_lm_loss(outputs.logits, labels, t.get("label_smoothing", .1))
                token_aux = model.auxiliary_loss(batch["attention_mask"], include_task=False)
                loss = (lm + model.adapter_config.aux_weight * token_aux) / (1 if official_training else accum)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}, epoch {epoch}")
            loss.backward()
            lm_total += lm.detach().item() / accum
            aux_total += token_aux.detach().item() / accum
            model.clear()
            del outputs, loss, lm, token_aux
        # A task router sees one decision per example. Its entropy must see all 12
        # examples, even for microbatch=1; averaging 12 separate task losses is wrong.
        task_aux_value = 0.0
        task_kind = model.adapter_config.task_aux
        if task_kind == "inherit":
            task_kind = "none" if model.adapter_config.aux == "balance" else model.adapter_config.aux
        if model.task_encoder is not None and task_kind != "none":
            task_tokens = encode_source(tokenizer, sources, cfg["data"].get("task_aux_max_length",
                                        1000 if official_training else cfg["data"].get("max_source_length", 1024))).to(device)
            with precision_context(device, cfg.get("precision", "bf16")):
                task_aux = model.task_auxiliary(task_tokens.input_ids, task_tokens.attention_mask)
            if not torch.isfinite(task_aux):
                raise FloatingPointError("Nonfinite task auxiliary loss")
            (model.adapter_config.aux_weight * task_aux).backward()
            task_aux_value = task_aux.detach().item()
            model.clear()
        clip = t.get("max_grad_norm", None if official_training else 1.0)
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                               float("inf") if clip is None else clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_seconds = time.perf_counter() - step_started
        step += 1
        record = {"step": step, "lm_loss": lm_total, "token_aux": aux_total, "task_aux": task_aux_value,
                  "grad_norm": float(norm), "seconds_elapsed": time.perf_counter() - start,
                  "training_step_seconds": step_seconds,
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
        evaluate_now = step % t.get("eval_every", 200) == 0 or step == max_steps
        score = None
        if evaluate_now and selection == "validation":
            with precision_context(device, cfg.get("precision", "bf16")):
                metrics = evaluate_suite(model, tokenizer, cfg["data"]["benchmarks"], "validation",
                          batch_size=t.get("eval_batch_size", 4), max_length=cfg["data"].get("max_source_length", 1024),
                          prompt_style=cfg["data"].get("eval_prompt", "official_eval_human"))
            score = metrics["average_accuracy"]
            record["validation"] = metrics
            if score > best:
                best, best_step, stale = score, step, 0
                save_checkpoint(model, tokenizer, out / "best", cfg, step, score)
            else:
                stale += 1
        if evaluate_now:
            save_checkpoint(model, tokenizer, out / "last", cfg, step, score)
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step,
                        "epoch": epoch, "cursor": cursor, "best": best, "best_step": best_step, "stale": stale,
                        "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []},
                       out / "last" / "training_state.pt")
        with open(out / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if step % t.get("log_every", 10) == 0 or evaluate_now:
            print(json.dumps(record), flush=True)
        if selection == "validation" and stale >= t.get("patience", 10):
            break
    if selection == "last":
        write_json(out / "result.json", {"seed": seed, "completed_steps": step, "checkpoint": "last",
                   "test": None, "seconds": time.perf_counter() - start})
        return None
    restore_weights(model, out / "best")
    # Held-out test is accessed only after choosing best via validation.
    with precision_context(device, cfg.get("precision", "bf16")):
        test = evaluate_suite(model, tokenizer, cfg["data"]["benchmarks"], "test", out_dir=out / "test",
                     batch_size=t.get("eval_batch_size", 4), max_length=cfg["data"].get("max_source_length", 1024),
                     prompt_style=cfg["data"].get("eval_prompt", "official_eval_human"))
    write_json(out / "result.json", {"seed": seed, "best_step": best_step, "best_validation": best,
               "test": test, "completed_steps": step, "seconds": time.perf_counter() - start})
    return test
