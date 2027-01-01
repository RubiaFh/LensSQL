from __future__ import annotations

import argparse
import inspect
import math
import os
import json
import time
from pathlib import Path

from lenssql.ranking import adapter_id, calibration, check_input
from lenssql.versions import POLICY_VERSION, VERIFIER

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


def score_record(row, a, b, stamp, backend):
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("Nonfinite A/B logits")
    return {
        **{k: row[k] for k in ("sample_id", "pair_id", "i", "j", "orient", "input_hash")},
        "adapter_id": stamp["adapter_id"],
        "prompt_version": VERIFIER,
        "policy_version": POLICY_VERSION,
        "backend": backend,
        "logit_A": a,
        "logit_B": b,
        "diff": a - b,
    }


def restricted_logits(output, expected, a, b):
    if list(output.prompt_token_ids) != expected or len(output.outputs) != 1:
        raise ValueError("Unexpected vLLM prompt or completion count")
    scores = output.outputs[0].logprobs
    if not scores or len(scores) != 1 or not {a, b}.issubset(scores[0]):
        raise ValueError("Expected scores for both A and B at the first token")
    return float(scores[0][a].logprob), float(scores[0][b].logprob)


def score_vllm(args, rows, stamp):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=str(args.base), dtype="bfloat16", enable_lora=True, max_lora_rank=64,
              max_loras=1, enforce_eager=True, enable_prefix_caching=True,
              gpu_memory_utilization=0.885, max_model_len=8192, max_num_seqs=24,
              max_num_batched_tokens=4096, block_size=16, logprobs_mode="processed_logits",
              disable_log_stats=True, seed=20261214)
    req = LoRARequest("Q", 1, str(args.adapter.resolve()))
    a, b = args.token_id_a, args.token_id_b
    sampling = SamplingParams(temperature=0, max_tokens=1, logprobs=2,
                              allowed_token_ids=[a, b], detokenize=False)
    out = []
    start = time.monotonic()
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        results = llm.generate([{"prompt_token_ids": r["input_ids"]} for r in batch],
                               sampling, lora_request=req, use_tqdm=False)
        for output, row in zip(results, batch, strict=True):
            x, y = restricted_logits(output, row["input_ids"], a, b)
            out.append(score_record(row, x, y, stamp, "vllm"))
        remaining = (time.monotonic() - start) * (len(rows) - len(out)) / len(out)
        log(f"{len(out)}/{len(rows)} ordered inputs, ETA {remaining:.1f}s")
    return out


def score_transformers(args, rows, stamp):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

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
                results[orig_idx] = score_record(r, z_a, z_b, stamp, "transformers")
            done += bs
            if done % 100 < args.batch_size or done == len(rows):
                el = time.monotonic() - t0
                eta = el / done * (len(rows) - done)
                log(
                    f"  progress: {done}/{len(rows)} ({done / el:.1f} pairs/s, elapsed {el:.1f}s, ETA {eta:.1f}s)"
                )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score ordered query pairs with the trained verifier.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--token-id-a", type=int, default=32)
    parser.add_argument("--token-id-b", type=int, default=33)
    args = parser.parse_args()

    with args.pairs.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        check_input(row)
    if args.batch_size is None:
        args.batch_size = 24 if args.backend == "vllm" else 8
    if args.token_id_a == args.token_id_b:
        parser.error("A and B require different token IDs")
    if args.batch_size <= 0:
        parser.error("Batch size must be positive")
    if not rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("")
        return
    stamp = calibration(args.adapter / "calibration.json")
    if stamp["adapter_id"] != adapter_id(args.adapter):
        raise ValueError("Calibration does not belong to the selected adapter")
    started = time.monotonic()
    backend = score_vllm if args.backend == "vllm" else score_transformers
    results = backend(args, rows, stamp)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as sink:
        for rec in results:
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"DONE batched scoring -> {args.out} in {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    main()
