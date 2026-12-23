from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

PAD_ID = 151643


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def detect_logits_kwarg(model) -> str:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = inspect.signature(base.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    raise RuntimeError("model forward lacks logits_to_keep/num_logits_to_keep")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--token-id-a", type=int, default=32)
    parser.add_argument("--token-id-b", type=int, default=33)
    parser.add_argument("--verifier", choices=["q", "c"], required=True)
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.pairs.open(encoding="utf-8") if l.strip()]
    from lenssql.versions import VERIFIERS

    if any(row.get("prompt_version") != VERIFIERS[args.verifier] for row in rows):
        raise ValueError("Verifier version mismatch")
    if not rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("")
        return
    indexed = sorted(enumerate(rows), key=lambda x: len(x[1]["input_ids"]))
    log(f"Batched scoring {len(rows)} pairs (bs={args.batch_size}, adapter={args.adapter})")

    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.base),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, str(args.adapter))
    model.eval()
    logits_kwarg = detect_logits_kwarg(model)
    device = next(model.parameters()).device

    results = [None] * len(rows)
    t0 = time.monotonic()
    done = 0
    with torch.no_grad():
        for start in range(0, len(indexed), args.batch_size):
            batch = indexed[start : start + args.batch_size]
            max_len = max(len(r["input_ids"]) for _, r in batch)
            bs = len(batch)
            input_ids = torch.full((bs, max_len), PAD_ID, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
            for bi, (_, r) in enumerate(batch):
                seq = r["input_ids"]
                L = len(seq)
                input_ids[bi, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[bi, max_len - L :] = 1
            pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
                **{logits_kwarg: 1},
            )
            ab = out.logits[:, -1, [args.token_id_a, args.token_id_b]].float().cpu()
            for bi, (orig_idx, r) in enumerate(batch):
                z_a = float(ab[bi, 0].item())
                z_b = float(ab[bi, 1].item())
                orient = int(r.get("orient", 0))
                results[orig_idx] = {
                    "pair_id": r.get(
                        "pair_id", f"{r['sample_id']}_{r.get('i', 0)}_{r.get('j', 1)}_{orient}"
                    ),
                    "base_pair_id": r.get(
                        "base_pair_id", f"{r['sample_id']}_{r.get('i', 0)}_{r.get('j', 1)}"
                    ),
                    "sample_id": r["sample_id"],
                    "db_id": r["db_id"],
                    "i": r.get("i", 0),
                    "j": r.get("j", 1),
                    "orient": orient,
                    "cand_a_idx": r.get("cand_a_idx", orient),
                    "cand_b_idx": r.get("cand_b_idx", 1 - orient),
                    "votes_a": r.get("votes_a", 0),
                    "votes_b": r.get("votes_b", 0),
                    "prompt_version": r["prompt_version"],
                    "logit_A": z_a,
                    "logit_B": z_b,
                    "diff": z_a - z_b,
                }
            done += bs
            if done % 100 < args.batch_size or done == len(rows):
                el = time.monotonic() - t0
                eta = el / done * (len(rows) - done)
                log(
                    f"  progress: {done}/{len(rows)} ({done / el:.1f} pairs/s, elapsed {el:.1f}s, ETA {eta:.1f}s)"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as sink:
        for rec in results:
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"DONE batched scoring -> {args.out} in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
