from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from lenssql.ranking import export_calibration
from lenssql.versions import MAX_INPUT, VERIFIER

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(msg: str, log_file=None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.write(line + "\n")
        log_file.flush()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def detect_logits_kwarg(model) -> str:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = inspect.signature(base.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    raise RuntimeError("model forward lacks logits_to_keep/num_logits_to_keep")


def cosine_with_min_lr(
    step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1
) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def group_pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    by_bp: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        bp, orient = row["base_pair_id"], row["orient"]
        if orient not in (0, 1) or row["label"] != orient or orient in by_bp[bp]:
            raise ValueError(f"Invalid label or duplicate order for {bp}")
        by_bp[bp][orient] = row
    pairs = []
    for bp, directions in sorted(by_bp.items()):
        if set(directions) != {0, 1}:
            raise ValueError(f"Missing reverse order for {bp}")
        a, b = directions[0], directions[1]
        if (a["sample_id"], a["db_id"], a["i"], a["j"]) != (b["sample_id"], b["db_id"], b["j"], b["i"]):
            raise ValueError(f"Mismatched query pair for {bp}")
        pairs.append((a, b))
    return pairs


@torch.no_grad()
def evaluate_validation(
    model,
    val_rows: list[dict],
    logits_kwarg: str,
    token_id_a: int,
    token_id_b: int,
    epoch_tag: float,
    tag_name: str = "val",
    log_file=None,
    out_logits_path: Path | None = None,
) -> dict:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total_nll = 0.0
    single_ok = 0
    by_pair: dict[str, dict[int, dict]] = defaultdict(dict)
    logit_records = []
    t0 = time.monotonic()

    for idx, r in enumerate(val_rows, 1):
        ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
        out = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            **{logits_kwarg: 1},
        )
        logits_ab = out.logits[0, -1, [token_id_a, token_id_b]].float()
        target = torch.tensor(int(r["label"]), dtype=torch.long, device=device)
        total_nll += float(F.cross_entropy(logits_ab.unsqueeze(0), target.unsqueeze(0)).item())
        z_a, z_b = float(logits_ab[0].item()), float(logits_ab[1].item())
        pred = 0 if z_a >= z_b else 1
        single_ok += int(pred == int(r["label"]))
        by_pair[r["base_pair_id"]][int(r["orient"])] = z_a - z_b
        if out_logits_path is not None:
            logit_records.append(
                {
                    "pair_id": r["pair_id"],
                    "base_pair_id": r["base_pair_id"],
                    "sample_id": r["sample_id"],
                    "db_id": r["db_id"],
                    "orient": int(r["orient"]),
                    "label": int(r["label"]),
                    "logit_A": z_a,
                    "logit_B": z_b,
                    "diff": z_a - z_b,
                    "prompt_version": r["prompt_version"],
                }
            )
        if idx % 100 == 0 or idx == len(val_rows):
            el = time.monotonic() - t0
            eta = el / idx * (len(val_rows) - idx)
            log(
                f"  [{tag_name} ep={epoch_tag:.2f}] {idx}/{len(val_rows)} ({el:.1f}s, ETA {eta:.1f}s)",
                log_file,
            )

    if out_logits_path is not None:
        with out_logits_path.open("w", encoding="utf-8") as f:
            for rec in logit_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if was_training:
        model.train()

    # The original order has the matching query first. Subtracting the
    # reversed margin cancels a consistent preference for one position.
    correct = sum(pair[0] > pair[1] for pair in by_pair.values())
    votes = {r["base_pair_id"]: math.log((int(r["votes_a"]) + 0.5) / (int(r["votes_b"]) + 0.5))
             for r in val_rows if int(r["orient"]) == 0}
    fused = sum(pair[0] - pair[1] + votes[k] > 0.0 for k, pair in by_pair.items())
    return {
        "epoch": epoch_tag,
        "val_single_acc": round(single_ok / len(val_rows) * 100, 2),
        "val_nll": round(total_nll / len(val_rows), 5),
        "val_pairs": len(by_pair),
        "val_pair_acc": round(100 * correct / len(by_pair), 2),
        "val_fused_b05_acc": round(100 * fused / len(by_pair), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the pairwise rsLoRA verifier and export its validation scale.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--token-id-a", type=int, default=32)
    parser.add_argument("--token-id-b", type=int, default=33)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--grad-accum-pairs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if args.epochs <= 0 or args.grad_accum_pairs <= 0:
        parser.error("Epochs and gradient accumulation must be positive")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    log_file = (args.out / "run.log").open("w", encoding="utf-8")
    run_status_path = args.out / "run_status.json"
    run_status_path.write_text(json.dumps({"status": "running"}), encoding="utf-8")

    metrics_sink = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required")
        set_seed(args.seed)

        train_rows = read_jsonl(args.train)
        val_rows = read_jsonl(args.val)

        if (
            not val_rows
            or not train_rows
            or any(r.get("prompt_version") != VERIFIER for r in train_rows + val_rows)
        ):
            raise ValueError("Invalid training or validation prompt version")
        if any(not 0 < len(r["input_ids"]) <= MAX_INPUT for r in train_rows + val_rows):
            raise ValueError("Invalid verifier training or validation sequence length")
        if {r["db_id"] for r in train_rows} & {r["db_id"] for r in val_rows}:
            raise ValueError("Train/validation database overlap")
        if any(not r.get("review_id") or r.get("approved") is not True for r in train_rows):
            raise ValueError("Use reviewed train pairs")
        train_pairs = group_pairs(train_rows)
        group_pairs(val_rows)
        if any(not all(k in row and math.isfinite(row[k]) and row[k] >= 0
                       for k in ("votes_a", "votes_b")) for row in val_rows):
            raise ValueError("Validation requires finite nonnegative vote counts for checkpoint tie-breaking")
        log(f"Loaded {len(train_pairs)} training pairs and {len(val_rows) // 2} validation pairs", log_file)

        tokenizer = AutoTokenizer.from_pretrained(str(args.base), local_files_only=True)
        assert tokenizer.encode("A", add_special_tokens=False) == [args.token_id_a]
        assert tokenizer.encode("B", add_special_tokens=False) == [args.token_id_b]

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
            lora_alpha=16,
            use_rslora=True,
            lora_dropout=0.10,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=MODULES,
            init_lora_weights=True,
        )
        model = get_peft_model(base_model, lora_cfg)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        trainable = [p for p in model.parameters() if p.requires_grad]
        n_params = sum(p.numel() for p in trainable)
        log(
            f"Initialized rsLoRA r={args.lora_r} alpha=16 dropout=0.10 "
            f"label_smoothing={args.label_smoothing} trainable_params={n_params:,}",
            log_file,
        )

        logits_kwarg = detect_logits_kwarg(model)
        device = next(model.parameters()).device

        val_history = []
        n_pairs = len(train_pairs)
        total_pair_exposures = int(round(n_pairs * args.epochs))
        total_steps = math.ceil(total_pair_exposures / args.grad_accum_pairs)
        warmup_steps = max(1, int(round(0.05 * total_steps)))
        eval_step_targets = {
            max(1, round(total_steps * frac)): round(args.epochs * frac, 2)
            for frac in (0.25, 0.50, 0.75, 1.00)
        }
        log(
            f"Training budget: epochs={args.epochs}, pair_exposures={total_pair_exposures}, "
            f"total_steps={total_steps}, warmup={warmup_steps}, eval_steps={eval_step_targets}",
            log_file,
        )

        optimizer = torch.optim.AdamW(
            trainable,
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            eps=1e-8,
            fused=True,
        )

        pair_indices = []
        full_epochs = int(math.floor(args.epochs))
        for ep in range(full_epochs):
            ep_idx = list(range(n_pairs))
            random.Random(args.seed + ep).shuffle(ep_idx)
            pair_indices.extend(ep_idx)
        rem = total_pair_exposures - len(pair_indices)
        if rem > 0:
            ep_idx = list(range(n_pairs))
            random.Random(args.seed + full_epochs).shuffle(ep_idx)
            pair_indices.extend(ep_idx[:rem])

        metrics_sink = (args.out / "training_metrics.jsonl").open("w", encoding="utf-8")
        best_ckpt = None
        best_adapter_dir = args.out / "best_adapter"
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t_train = time.monotonic()

        for step in range(1, total_steps + 1):
            start_i = (step - 1) * args.grad_accum_pairs
            end_i = min(total_pair_exposures, step * args.grad_accum_pairs)
            batch_pids = pair_indices[start_i:end_i]
            accum_n = len(batch_pids)
            step_ce = 0.0

            lr_mult = cosine_with_min_lr(step - 1, total_steps, warmup_steps, min_lr_ratio=0.1)
            cur_lr = args.lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            for pid in batch_pids:
                r0, r1 = train_pairs[pid]
                ids0 = torch.tensor([r0["input_ids"]], dtype=torch.long, device=device)
                ids1 = torch.tensor([r1["input_ids"]], dtype=torch.long, device=device)
                t0 = torch.tensor([int(r0["label"])], dtype=torch.long, device=device)
                t1 = torch.tensor([int(r1["label"])], dtype=torch.long, device=device)

                out0 = model(
                    input_ids=ids0,
                    attention_mask=torch.ones_like(ids0),
                    use_cache=False,
                    **{logits_kwarg: 1},
                )
                l0 = out0.logits[:, -1, [args.token_id_a, args.token_id_b]].float()
                out1 = model(
                    input_ids=ids1,
                    attention_mask=torch.ones_like(ids1),
                    use_cache=False,
                    **{logits_kwarg: 1},
                )
                l1 = out1.logits[:, -1, [args.token_id_a, args.token_id_b]].float()

                ce = 0.5 * (
                    F.cross_entropy(l0, t0, label_smoothing=args.label_smoothing)
                    + F.cross_entropy(l1, t1, label_smoothing=args.label_smoothing)
                )
                loss = ce / accum_n
                step_ce += float(ce.detach().cpu()) / accum_n
                loss.backward()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).detach().cpu())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            cur_epoch = round(end_i / n_pairs, 4)
            rec = {
                "step": step,
                "epoch": cur_epoch,
                "loss_total": round(step_ce, 6),
                "loss_ce": round(step_ce, 6),
                "lr": cur_lr,
                "grad_norm": round(grad_norm, 4),
            }
            metrics_sink.write(json.dumps(rec) + "\n")
            metrics_sink.flush()
            if step == 1 or step % 25 == 0 or step == total_steps:
                el = time.monotonic() - t_train
                eta = el / step * (total_steps - step)
                log(
                    f"step {step}/{total_steps} (ep={cur_epoch:.2f}) ce={step_ce:.4f} "
                    f"lr={cur_lr:.2e} gnorm={grad_norm:.3f} elapsed={el:.0f}s ETA={eta:.0f}s",
                    log_file,
                )

            if step in eval_step_targets:
                ep_tag = eval_step_targets[step]
                val_res = evaluate_validation(
                    model,
                    val_rows,
                    logits_kwarg,
                    args.token_id_a,
                    args.token_id_b,
                    ep_tag,
                    "val",
                    log_file,
                )
                val_history.append(val_res)
                log(f"Validation at step={step} (ep={ep_tag:.2f}): {json.dumps(val_res)}", log_file)
                score_key = [val_res["val_pair_acc"], -val_res["val_nll"], val_res["val_fused_b05_acc"]]
                if best_ckpt is None or score_key > best_ckpt["score_key"]:
                    if best_adapter_dir.exists():
                        shutil.rmtree(best_adapter_dir)
                    model.save_pretrained(str(best_adapter_dir))
                    tokenizer.save_pretrained(str(best_adapter_dir))
                    best_ckpt = {"step": step, "score_key": score_key, **val_res}
                    log(
                        f"  -> New best_adapter saved at step={step} (ep={ep_tag:.2f}, "
                        f"pair accuracy {val_res['val_pair_acc']:.2f}%)",
                        log_file,
                    )
                (args.out / "val_eval_history.json").write_text(
                    json.dumps(val_history, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        metrics_sink.close()

        del model, base_model, optimizer, trainable, out0, out1, l0, l1, loss, ce, pg
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        eval_base = AutoModelForCausalLM.from_pretrained(
            str(args.base),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        best_model = PeftModel.from_pretrained(eval_base, str(best_adapter_dir))
        best_model.eval()
        final_validation = evaluate_validation(
            best_model,
            val_rows,
            logits_kwarg,
            args.token_id_a,
            args.token_id_b,
            best_ckpt["epoch"],
            "validation",
            log_file,
            out_logits_path=args.out / "validation_logits.jsonl",
        )
        calibration = export_calibration(best_adapter_dir, args.out / "validation_logits.jsonl")
        log(f"Selected verifier on validation pairs: {json.dumps(final_validation)}", log_file)

        trainer_summary = {
            "status": "completed",
            "trainable_params": n_params,
            "lora_r": args.lora_r,
            "lora_alpha": 16,
            "lr": args.lr,
            "label_smoothing": args.label_smoothing,
            "prompt_version": VERIFIER,
            "selection_criterion": "pairwise accuracy, then lower validation loss, then fused accuracy",
            "epochs": args.epochs,
            "seed": args.seed,
            "grad_accum_pairs": args.grad_accum_pairs,
            "calibration": calibration,
            "total_steps": total_steps,
            "total_pair_exposures": total_pair_exposures,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "best_checkpoint": best_ckpt,
            "selected_validation": final_validation,
            "val_history": val_history,
        }
        (args.out / "trainer_summary.json").write_text(
            json.dumps(trainer_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        run_status_path.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
        log(f"TRAINING COMPLETED in {time.monotonic() - t_train:.1f}s", log_file)
    except BaseException as exc:
        run_status_path.write_text(
            json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}),
            encoding="utf-8",
        )
        log(f"TRAINING FAILED: {type(exc).__name__}: {exc}", log_file)
        raise
    finally:
        if metrics_sink is not None:
            metrics_sink.close()
        log_file.close()


if __name__ == "__main__":
    main()
