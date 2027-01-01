from __future__ import annotations

import argparse
import inspect
import json
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lenssql.versions import GENERATORS

EXPECTED_PROMPT_VERSION = GENERATORS["list"]
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def qwen_render_chat_prefix(msgs: list[dict]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs]
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def detect_logits_kwarg(model) -> str:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = inspect.signature(base.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    raise RuntimeError("Model forward lacks logits_to_keep / num_logits_to_keep")


def compute_completion_loss(
    model, input_ids: torch.Tensor, target_len: int, logits_kwarg: str
) -> torch.Tensor:
    logits = (
        model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            **{logits_kwarg: target_len + 1},
        )
        .logits[:, :-1, :]
        .float()
    )
    targets = input_ids[:, -target_len:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def check_fresh_noop(model, sample_row: dict) -> float:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    prefix = sample_row["input_ids"][: -sample_row["target_length"]]
    ids = torch.tensor([prefix[-64:]], dtype=torch.long, device=device)
    try:
        with torch.no_grad():
            adapted = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
            with model.disable_adapter():
                original = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
        max_abs = float((adapted - original).abs().max().item())
        if not torch.allclose(adapted, original, atol=1e-5, rtol=1e-5):
            raise ValueError(f"Fresh adapter diverges from base before training: max_abs={max_abs}")
        return max_abs
    finally:
        model.train(was_training)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the List generator adapter on local supervision.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--min-free-gib", type=float, default=2.5)
    args = parser.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if not (args.base / "config.json").is_file():
        raise ValueError("--base must point to the local Qwen2.5-Coder-7B-Instruct directory")
    if (args.base / "adapter_config.json").exists():
        raise ValueError("--base must not be an adapter")

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(args.out).free / (1024**3)
    log(f"Free disk at {args.out}: {free_gib:.2f} GiB")
    if free_gib < args.min_free_gib:
        raise RuntimeError(f"Insufficient free disk: {free_gib:.2f} GiB < {args.min_free_gib} GiB")

    with args.train.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    by_sid = {r["sample_id"]: r for r in rows}
    sched = json.loads(args.schedule.read_text(encoding="utf-8"))
    from lenssql.versions import SCHEDULE_VERSION
    sched_sids = sched["sample_ids"]
    if sched.get("version") != SCHEDULE_VERSION or set(sched_sids) != set(by_sid) or len(by_sid) != len(rows):
        raise ValueError("Incompatible schedule or training population")
    log(f"Loaded {len(rows)} unique rows & {len(sched_sids)} scheduled exposures.")

    for i, r in enumerate(rows):
        if r.get("prompt_version") != EXPECTED_PROMPT_VERSION:
            raise ValueError(
                f"Prompt version mismatch at row {i}: {r.get('prompt_version')} != {EXPECTED_PROMPT_VERSION}"
            )
        if not (0 < r["target_length"] < len(r["input_ids"]) <= 6144):
            raise ValueError(
                f"Invalid bounds at row {i}: len={len(r['input_ids'])}, tlen={r['target_length']}"
            )

    exposures = [by_sid[sid] for sid in sched_sids]

    tokenizer = AutoTokenizer.from_pretrained(str(args.base), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    longest_row = max(rows, key=lambda x: len(x["input_ids"]))
    for r in rows[:50] + [longest_row]:
        comp = json.dumps({"sql": str(r["target_SQL"]).strip()}, ensure_ascii=False)
        pref = qwen_render_chat_prefix(r["messages"])
        full = pref + comp + "<|im_end|>\n"
        p_ids = tokenizer(pref, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        if f_ids != r["input_ids"] or (len(f_ids) - len(p_ids)) != r["target_length"]:
            raise ValueError(f"Runtime tokenizer mismatch on sample {r['sample_id']}")
    log("Generator tokenizer and prompt version checks passed.")

    set_seed(args.seed)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.base),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    base_model.config.use_cache = False
    base_model.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        init_lora_weights=True,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    noop_diff = check_fresh_noop(model, rows[0])
    log(
        f"Initialized fresh LoRA (r={args.lora_r}, alpha={args.lora_alpha}, trainable={trainable_params:,}, noop={noop_diff:.2e})"
    )

    logits_kwarg = detect_logits_kwarg(model)
    device = next(model.parameters()).device

    model.train()
    torch.cuda.reset_peak_memory_stats()
    l_ids = torch.tensor([longest_row["input_ids"]], dtype=torch.long, device=device)
    l_loss = compute_completion_loss(model, l_ids, longest_row["target_length"], logits_kwarg)
    l_loss.backward()
    if not torch.isfinite(l_loss):
        raise FloatingPointError("Non-finite loss on longest-sequence preflight")
    preflight_peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    model.zero_grad(set_to_none=True)
    del l_ids, l_loss
    log(
        f"Longest-sequence ({len(longest_row['input_ids'])} tok) backward preflight OK (peak={preflight_peak_gb:.2f} GiB)"
    )

    total_steps = math.ceil(len(exposures) / args.grad_accum)
    warmup_steps = max(1, int(0.03 * total_steps))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    steps_path = args.out / "train_steps.jsonl"
    state_path = args.out / "run_state.json"
    state_path.write_text(
        json.dumps(
            {"status": "running", "total_steps": total_steps, "exposures": len(exposures)}, indent=2
        ),
        encoding="utf-8",
    )

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    global_step = 0
    loss_acc = 0.0
    rem_start = (len(exposures) // args.grad_accum) * args.grad_accum

    try:
        with steps_path.open("w", encoding="utf-8") as step_sink:
            optimizer.zero_grad(set_to_none=True)
            for idx, r in enumerate(exposures, 1):
                ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
                tlen = r["target_length"]
                is_boundary = (idx % args.grad_accum == 0) or (idx == len(exposures))
                denom = args.grad_accum if idx <= rem_start else (len(exposures) - rem_start)
                val = compute_completion_loss(model, ids, tlen, logits_kwarg) / denom
                val.backward()
                loss_acc += float(val.detach().item())
                del ids, val

                if is_boundary:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 1.0
                        ).item()
                    )
                    if not math.isfinite(loss_acc) or not math.isfinite(grad_norm):
                        raise FloatingPointError(
                            f"Non-finite step {global_step + 1}: loss={loss_acc}, gnorm={grad_norm}"
                        )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    cur_lr = float(scheduler.get_last_lr()[0])
                    el = time.monotonic() - t0
                    eta = el / global_step * (total_steps - global_step)

                    rec = {
                        "step": global_step,
                        "progress": round(idx / len(exposures), 4),
                        "loss": round(loss_acc, 5),
                        "grad_norm": round(grad_norm, 4),
                        "lr": cur_lr,
                        "elapsed_sec": round(el, 1),
                    }
                    step_sink.write(json.dumps(rec) + "\n")
                    step_sink.flush()

                    if global_step <= 5 or global_step % 20 == 0 or global_step == total_steps:
                        log(
                            f"step {global_step}/{total_steps} ({rec['progress'] * 100:.1f}%) | "
                            f"loss={loss_acc:.4f} | gnorm={grad_norm:.3f} | lr={cur_lr:.2e} | "
                            f"elapsed={el / 60:.1f}m | ETA={eta / 60:.1f}m"
                        )
                    if global_step >= 200 and loss_acc > 1.5:
                        raise RuntimeError(
                            f"Training loss failed to converge at step {global_step}: loss={loss_acc:.4f} > 1.5"
                        )
                    loss_acc = 0.0

        free_after = shutil.disk_usage(args.out).free / (1024**3)
        if free_after < 1.0:
            raise RuntimeError(f"Low disk before saving adapter: {free_after:.2f} GiB")
        best_dir = args.out / "best_adapter"
        model.save_pretrained(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))

        summary = {
            "status": "completed",
            "prompt_version": EXPECTED_PROMPT_VERSION,
            "base_model": str(args.base),
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": 0.05,
            "include_lm_head": False,
            "target_modules": TARGET_MODULES,
            "trainable_params": trainable_params,
            "unique_train_rows": len(rows),
            "total_exposures": len(exposures),
            "total_steps": global_step,
            "lr": args.lr,
            "seed": args.seed,
            "noop_max_abs_diff": noop_diff,
            "train_runtime_sec": round(time.monotonic() - t0, 1),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "free_disk_after_gib": round(shutil.disk_usage(args.out).free / (1024**3), 2),
        }
        (args.out / "trainer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        state_path.write_text(
            json.dumps({"status": "completed", "steps_completed": global_step}, indent=2),
            encoding="utf-8",
        )
        log("TRAINING COMPLETED:\n" + json.dumps(summary, indent=2))
    except BaseException as exc:
        state_path.write_text(
            json.dumps({"status": "failed", "step": global_step, "error": str(exc)}, indent=2),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
