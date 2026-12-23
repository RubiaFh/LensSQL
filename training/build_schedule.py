import argparse
import json
import random
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from evaluation.evaluate_bird import execute
from lenssql.data import checked_db, records
from lenssql.execution import connect, extract_cdx_sql, resolve_db
from lenssql.versions import GENERATORS


def predictions(path, n):
    output = {}
    for row in records(path):
        sid = row["sample_id"]
        if sid in output or row["prompt_version"] != GENERATORS["list"] or len(row["samples"]) != n:
            raise ValueError(f"Unexpected calibration record {sid}")
        output[sid] = [extract_cdx_sql(x["content"])[0] for x in row["samples"]]
    return output


def schedule(buckets, total, seed):
    rng = random.Random(seed)
    target = {"E": 3080, "F": 8876, "H": 2908}
    present = [k for k in target if buckets.get(k)]
    if total < sum(len(buckets[k]) for k in present) or not present:
        raise ValueError("Budget must cover all eligible train questions")
    quota = {k: len(buckets[k]) for k in present}
    for _ in range(total - sum(quota.values())):
        k = min(present, key=lambda key: quota[key] / target[key])
        quota[k] += 1
    order = []
    for k in present:
        group = sorted(buckets[k])
        while quota[k]:
            rng.shuffle(group)
            n = min(len(group), quota[k])
            order.extend(group[:n])
            quota[k] -= n
    rng.shuffle(order)
    return order


def main():
    ap = argparse.ArgumentParser(
        description="Build a List exposure schedule from untuned model predictions on BIRD train"
    )
    ap.add_argument("--bird", type=Path, required=True)
    ap.add_argument(
        "--inputs", type=Path, required=True, help="Training directory from preprocessing.prepare"
    )
    ap.add_argument(
        "--greedy", type=Path, required=True, help="List prompt outputs at temperature zero with n=1"
    )
    ap.add_argument("--sampled", type=Path, required=True, help="List prompt outputs with n=3")
    ap.add_argument("--exposures", type=int, default=14864)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()
    greedy = predictions(args.greedy, 1)
    sampled = predictions(args.sampled, 3)
    buckets = defaultdict(list)
    grouped = defaultdict(list)
    for r in records(args.inputs / "context.jsonl"):
        if r["source"] != "train":
            raise ValueError("Train inputs required")
        grouped[checked_db(r["db_id"])].append(r)
    ids = {r["sample_id"] for group in grouped.values() for r in group}
    if ids != set(greedy) or ids != set(sampled):
        raise ValueError("Calibration IDs do not match")
    start = time.monotonic()
    done = 0
    for db, rows in grouped.items():
        with closing(connect(resolve_db(args.bird / "train/train_databases", db))) as conn:
            for row in rows:
                sid = row["sample_id"]
                gold = execute(conn, row["target_SQL"])
                if gold is None:
                    raise ValueError(f"Check train target for {sid}")
                hits = sum(execute(conn, s) == gold for s in greedy[sid] + sampled[sid])
                buckets["E" if hits == 4 else "H" if hits == 0 else "F"].append(sid)
                done += 1
                if done % 50 == 0 or done == len(ids):
                    print(
                        f"{done}/{len(ids)} ETA {(time.monotonic() - start) * (len(ids) - done) / done:.1f}s",
                        flush=True,
                    )
    ordered = schedule(buckets, args.exposures, args.seed)
    (args.inputs / "schedule.json").write_text(
        json.dumps(dict(sample_ids=ordered, seed=args.seed)), encoding="utf8"
    )


if __name__ == "__main__":
    main()
