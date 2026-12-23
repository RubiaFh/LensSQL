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
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

BETA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(msg: str, log_file=None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.write(line + "\n")
        log_file.flush()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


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
    for r in rows:
        by_bp[r["base_pair_id"]][int(r["orient"])] = r
    pairs = []
    for bp in sorted(by_bp.keys()):
        od = by_bp[bp]
        if 0 in od and 1 in od:
            pairs.append((od[0], od[1]))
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
        by_pair[r["base_pair_id"]][int(r["orient"])] = {
            "z_a": z_a,
            "z_b": z_b,
            "votes_a": float(r["votes_a"]),
            "votes_b": float(r["votes_b"]),
            "label": int(r["label"]),
            "distinct_a": r.get("distinct_a"),
            "distinct_b": r.get("distinct_b"),
        }
        if out_logits_path is not None:
            logit_records.append(
                {
                    "pair_id": r["pair_id"],
                    "base_pair_id": r["base_pair_id"],
                    "sample_id": r["sample_id"],
                    "db_id": r["db_id"],
                    "orient": int(r["orient"]),
                    "label": int(r["label"]),
                    "votes_a": float(r["votes_a"]),
                    "votes_b": float(r["votes_b"]),
                    "logit_A": z_a,
                    "logit_B": z_b,
                    "diff": z_a - z_b,
                }
            )
        if idx % 300 == 0 or idx == len(val_rows):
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

    pair_records = []
    distinct_records = []
    contra_cnt = 0
    for _, orients in by_pair.items():
        if 0 in orients and 1 in orients:
            o0, o1 = orients[0], orients[1]
            d0 = o0["z_a"] - o0["z_b"]
            d1 = o1["z_a"] - o1["z_b"]
            if d0 * d1 > 0:
                contra_cnt += 1
            if o0["label"] == 0:
                s_llm = 0.5 * (d0 - d1)
                vp, vn = o0["votes_a"], o0["votes_b"]
                gd, nd = o0.get("distinct_a"), o0.get("distinct_b")
            else:
                s_llm = 0.5 * (d1 - d0)
                vp, vn = o0["votes_b"], o0["votes_a"]
                gd, nd = o0.get("distinct_b"), o0.get("distinct_a")
        else:
            only = next(iter(orients.values()))
            if only["label"] == 0:
                s_llm = only["z_a"] - only["z_b"]
                vp, vn = only["votes_a"], only["votes_b"]
                gd, nd = only.get("distinct_a"), only.get("distinct_b")
            else:
                s_llm = only["z_b"] - only["z_a"]
                vp, vn = only["votes_b"], only["votes_a"]
                gd, nd = only.get("distinct_b"), only.get("distinct_a")
        pair_records.append((s_llm, math.log((vp + 0.5) / (vn + 0.5))))
        if gd is not None and nd is not None:
            distinct_records.append((int(gd), int(nd), s_llm > 0.0))

    n_pairs = len(pair_records)
    pure_ok = sum(1 for s_llm, _ in pair_records if s_llm > 0.0)
    m_ok = [abs(s_llm) for s_llm, _ in pair_records if s_llm > 0.0]
    m_err = [abs(s_llm) for s_llm, _ in pair_records if s_llm <= 0.0]
    margin_ok_mean = round(sum(m_ok) / len(m_ok), 4) if m_ok else 0.0
    margin_err_mean = round(sum(m_err) / len(m_err), 4) if m_err else 0.0
    sep_ratio = round(margin_ok_mean / max(1e-6, margin_err_mean), 4)
    vote_rescued_b05 = sum(
        1 for s_llm, lvr in pair_records if s_llm <= 0.0 and lvr > 0.0 and (s_llm + 0.5 * lvr) > 0.0
    )
    vote_killed_b05 = sum(
        1 for s_llm, lvr in pair_records if s_llm > 0.0 and lvr < 0.0 and (s_llm + 0.5 * lvr) <= 0.0
    )

    beta_sweep = {}
    for beta in BETA_GRID:
        ok = sum(1 for s_llm, lvr in pair_records if (s_llm + beta * lvr) > 0.0)
        beta_sweep[str(beta)] = round(ok / n_pairs * 100, 2) if n_pairs else 0.0

    best_beta = max(BETA_GRID, key=lambda b: (beta_sweep[str(b)], -abs(b - 0.5)))

    def _dacc(sel):
        sub = [ok for gd, nd, ok in distinct_records if sel(gd, nd)]
        return {"n": len(sub), "acc": round(sum(sub) / len(sub) * 100, 2) if sub else None}

    distinct_breakdown = {
        "n_pairs_with_meta": len(distinct_records),
        "gold_has_neg_not": _dacc(lambda g, n: g == 1 and n == 0),
        "gold_not_neg_has": _dacc(lambda g, n: g == 0 and n == 1),
        "both_have": _dacc(lambda g, n: g == 1 and n == 1),
        "neither_has": _dacc(lambda g, n: g == 0 and n == 0),
    }
    return {
        "epoch": epoch_tag,
        "val_single_acc": round(single_ok / len(val_rows) * 100, 2) if val_rows else 0.0,
        "val_nll": round(total_nll / len(val_rows), 5) if val_rows else 0.0,
        "val_pairs": n_pairs,
        "val_pure_pair_acc": round(pure_ok / n_pairs * 100, 2) if n_pairs else 0.0,
        "val_contra_rate_pct": round(contra_cnt / n_pairs * 100, 2) if n_pairs else 0.0,
        "val_fused_b05_acc": beta_sweep["0.5"],
        "val_fused_acc": beta_sweep[str(best_beta)],
        "best_beta": best_beta,
        "margin_ok_mean": margin_ok_mean,
        "margin_err_mean": margin_err_mean,
        "sep_ratio": sep_ratio,
        "vote_rescued_b05": vote_rescued_b05,
        "vote_killed_b05": vote_killed_b05,
        "beta_sweep": beta_sweep,
        "val_distinct_breakdown": distinct_breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--verifier", choices=["q", "c"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--token-id-a", type=int, default=32)
    parser.add_argument("--token-id-b", type=int, default=33)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--grad-accum-pairs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--sym-weight", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--select-by", choices=["fused_b05", "pair_acc", "nll"], default="fused_b05")
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    log_file = (args.out / "run.log").open("w", encoding="utf-8")
    run_status_path = args.out / "run_status.json"
    run_status_path.write_text(json.dumps({"status": "running"}), encoding="utf-8")

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required")
        set_seed(args.seed)

        train_rows = read_jsonl(args.train)
        val_rows = read_jsonl(args.val)
        heldout_rows = val_rows
        from lenssql.versions import VERIFIERS

        if (
            not val_rows
            or not train_rows
            or any(r.get("prompt_version") != VERIFIERS[args.verifier] for r in train_rows + val_rows)
        ):
            raise ValueError("Invalid training or validation prompt version")
        if {r["db_id"] for r in train_rows} & {r["db_id"] for r in val_rows}:
            raise ValueError("Train/validation database overlap")
        if any("review_id" in r and r.get("approved") is not True for r in train_rows):
            raise ValueError("Use reviewed train pairs")
        train_pairs = group_pairs(train_rows)
        if (
            not train_pairs
            or len(train_pairs) * 2 != len(train_rows)
            or any(a["label"] == b["label"] for a, b in train_pairs)
        ):
            raise ValueError("Incomplete or inconsistent pair orientations")
        log(
            f"Loaded v4a train_pairs={len(train_pairs)} ({len(train_rows)} rows), "
            f"val_rows={len(val_rows)}, heldout_rows={len(heldout_rows)}",
            log_file,
        )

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
            f"sym_weight={args.sym_weight} label_smoothing={args.label_smoothing} trainable_params={n_params:,}",
            log_file,
        )

        logits_kwarg = detect_logits_kwarg(model)
        device = next(model.parameters()).device

        val_history = []
        ep0 = evaluate_validation(
            model, val_rows, logits_kwarg, args.token_id_a, args.token_id_b, 0.0, "val", log_file
        )
        val_history.append(ep0)
        log(f"Zero-shot baseline (epoch 0.0): {json.dumps(ep0)}", log_file)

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
            step_sym = 0.0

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
                d0 = l0[0, 0] - l0[0, 1]
                d1 = l1[0, 0] - l1[0, 1]
                sym = args.sym_weight * ((d0 + d1) ** 2) if args.sym_weight > 0.0 else (l0[0, 0] * 0.0)
                loss = (ce + sym) / accum_n
                step_ce += float(ce.detach().cpu()) / accum_n
                step_sym += float(sym.detach().cpu()) / accum_n
                loss.backward()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).detach().cpu())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            cur_epoch = round(end_i / n_pairs, 4)
            rec = {
                "step": step,
                "epoch": cur_epoch,
                "loss_total": round(step_ce + step_sym, 6),
                "loss_ce": round(step_ce, 6),
                "loss_sym": round(step_sym, 6),
                "lr": cur_lr,
                "grad_norm": round(grad_norm, 4),
            }
            metrics_sink.write(json.dumps(rec) + "\n")
            if step == 1 or step % 25 == 0 or step == total_steps:
                el = time.monotonic() - t_train
                eta = el / step * (total_steps - step)
                log(
                    f"step {step}/{total_steps} (ep={cur_epoch:.2f}) ce={step_ce:.4f} sym={step_sym:.4f} "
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
                dbk = val_res.get("val_distinct_breakdown", {})
                log(
                    f"  DISTINCT diff-pair acc @ep={ep_tag:.2f}: "
                    f"gold_has_neg_not={dbk.get('gold_has_neg_not')} gold_not_neg_has={dbk.get('gold_not_neg_has')} "
                    f"both_have={dbk.get('both_have')} neither={dbk.get('neither_has')}",
                    log_file,
                )
                if args.select_by == "pair_acc":
                    score_key = [
                        val_res["val_pure_pair_acc"],
                        -val_res["val_nll"],
                        val_res["val_fused_b05_acc"],
                    ]
                elif args.select_by == "nll":
                    score_key = [
                        -val_res["val_nll"],
                        val_res["val_pure_pair_acc"],
                        val_res["val_fused_b05_acc"],
                    ]
                else:
                    score_key = [
                        val_res["val_fused_b05_acc"],
                        val_res["sep_ratio"],
                        -val_res["val_nll"],
                    ]
                if best_ckpt is None or score_key > best_ckpt["score_key"]:
                    if best_adapter_dir.exists():
                        shutil.rmtree(best_adapter_dir)
                    model.save_pretrained(str(best_adapter_dir))
                    tokenizer.save_pretrained(str(best_adapter_dir))
                    best_ckpt = {"step": step, "score_key": score_key, **val_res}
                    log(
                        f"  -> New best_adapter saved at step={step} (ep={ep_tag:.2f}, "
                        f"fused_b05={val_res['val_fused_b05_acc']}%, "
                        f"pair_acc={val_res['val_pure_pair_acc']}%, sep={val_res['sep_ratio']}x)",
                        log_file,
                    )
                (args.out / "val_eval_history.json").write_text(
                    json.dumps(val_history, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        metrics_sink.close()

        del model, base_model, optimizer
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
        heldout_res = evaluate_validation(
            best_model,
            heldout_rows,
            logits_kwarg,
            args.token_id_a,
            args.token_id_b,
            best_ckpt["epoch"],
            "heldout",
            log_file,
            out_logits_path=args.out / "validation_logits.jsonl",
        )
        log(f"BEST ADAPTER on heldout: {json.dumps(heldout_res)}", log_file)

        trainer_summary = {
            "status": "completed",
            "trainable_params": n_params,
            "lora_r": args.lora_r,
            "lora_alpha": 16,
            "lr": args.lr,
            "sym_weight": args.sym_weight,
            "label_smoothing": args.label_smoothing,
            "selection_criterion": "(val_fused_b05_acc, sep_ratio, -val_nll)",
            "total_steps": total_steps,
            "total_pair_exposures": total_pair_exposures,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "zero_shot_val": ep0,
            "best_checkpoint": best_ckpt,
            "best_on_heldout": heldout_res,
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
        log_file.close()


if __name__ == "__main__":
    main()
