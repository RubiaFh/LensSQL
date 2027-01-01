import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample one SQL prompt file from a local chat endpoint.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--seed-stride", type=int, default=0,
                        help="Issue separate single-draw requests with this seed increment")
    parser.add_argument("--concurrency", type=int, default=24)
    args = parser.parse_args()
    if args.n < 1 or args.seed_stride < 0:
        parser.error("Use a positive draw count and nonnegative seed increment")

    with args.input.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate input IDs")
    from hashlib import sha256

    from lenssql.versions import PROMPTS

    by_id = {r["sample_id"]: r for r in rows}
    if any(r.get("prompt_version") not in PROMPTS for r in rows):
        raise ValueError("Unrecognized generator prompt")

    def fingerprint(row):
        return sha256(
            json.dumps(
                [row, args.model, args.n, args.temperature, args.top_p, args.max_tokens, args.seed, args.seed_stride],
                sort_keys=True,
            ).encode()
        ).hexdigest()

    done_ids = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as existing:
            for l in existing:
                l = l.strip()
                if l:
                    try:
                        rec = json.loads(l)
                        sid = rec["sample_id"]
                        if (
                            sid in done_ids
                            or rec["input_hash"] != fingerprint(by_id[sid])
                            or len(rec["samples"]) != args.n
                        ):
                            raise ValueError("stale or duplicate generation")
                        done_ids.add(sid)
                    except Exception as exc:
                        raise ValueError("Check the existing sample file before resuming") from exc
    todo = [r for r in rows if r["sample_id"] not in done_ids]
    log(
        f"model={args.model} total={len(rows)} cached={len(done_ids)} todo={len(todo)} n={args.n} temp={args.temperature}"
    )
    if not todo:
        return

    url = args.api_base.rstrip("/") + "/v1/chat/completions"
    tls = threading.local()

    def get_session():
        s = getattr(tls, "session", None)
        if s is None:
            s = requests.Session()
            s.trust_env = False
            tls.session = s
        return s

    def fetch_one(row):
        if not args.seed_stride:
            return fetch_group(row, args.n, args.seed)
        samples = []
        for k in range(args.n):
            group = fetch_group(row, 1, args.seed + args.seed_stride * k)
            samples.append(dict(group["samples"][0], k=k))
        return dict(group, n=args.n, samples=samples)

    def fetch_group(row, count, seed):
        payload = {
            "model": args.model,
            "messages": row["messages"],
            "n": count,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": seed,
        }
        last_err = ""
        for attempt in range(3):
            try:
                resp = get_session().post(url, json=payload, timeout=(10, 300))
                resp.raise_for_status()
                data = resp.json()
                choices = sorted(data["choices"], key=lambda c: c.get("index", 0))
                samples = [
                    {
                        "k": int(c.get("index", idx)),
                        "content": c["message"].get("content") or "",
                        "finish_reason": c.get("finish_reason"),
                    }
                    for idx, c in enumerate(choices)
                ]
                if len(samples) != count:
                    raise ValueError("incomplete model response")
                return {
                    "input_hash": fingerprint(row),
                    "prompt_version": row["prompt_version"],
                    "sample_id": row["sample_id"],
                    "db_id": row["db_id"],
                    "question_id": str(row.get("question_id", row["sample_id"])),
                    "model": args.model,
                    "n": count,
                    "temperature": args.temperature,
                    "samples": samples,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"failed on {row['sample_id']}: {last_err}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    t0 = time.monotonic()
    completed = 0
    with args.out.open("a", encoding="utf-8") as sink:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(fetch_one, row) for row in todo]
            for fut in as_completed(futures):
                rec = fut.result()
                with lock:
                    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sink.flush()
                    completed += 1
                    if completed % 100 == 0 or completed == len(todo):
                        el = time.monotonic() - t0
                        eta = el / completed * (len(todo) - completed)
                        log(
                            f"  [{args.model}] {completed}/{len(todo)} ({completed / el:.2f} q/s, elapsed {el:.1f}s, ETA {eta:.1f}s)"
                        )
    log(f"DONE model={args.model} completed={completed} in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
