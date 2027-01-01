"""Construct a List exposure plan and replace retired slots within each bucket."""

import argparse
import json
import random
import time
from collections import defaultdict, Counter
from contextlib import closing
from pathlib import Path

from evaluation.evaluate_bird import execute
from lenssql.data import checked_db, read, records
from lenssql.execution import connect, extract_sql, resolve_db
from lenssql.versions import GENERATORS, SCHEDULE_VERSION


def predictions(path, n):
    output = {}
    for row in records(path):
        sid = row["sample_id"]
        if sid in output or row["prompt_version"] != GENERATORS["list"] or len(row["samples"]) != n:
            raise ValueError(f"Unexpected calibration record {sid}")
        output[sid] = [extract_sql(x["content"])[0] for x in row["samples"]]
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


def shuffled(values, seed):
    values = sorted(values)
    random.Random(seed).shuffle(values)
    return values


def rebuild(approved, bucket_by_id, old_schedule, seed=20261125):
    """Keep old slots, cover missing approved IDs, then rotate least-exposed ties."""
    approved_ids = set(approved)
    if not approved_ids or not approved_ids.union(old_schedule) <= bucket_by_id.keys():
        raise ValueError("Every old and approved ID needs a training bucket")
    if any(bucket_by_id[k] not in ("E", "F", "H") for k in approved_ids.union(old_schedule)):
        raise ValueError("Expected E, F or H")
    if not {bucket_by_id[k] for k in old_schedule} <= {bucket_by_id[k] for k in approved_ids}:
        raise ValueError("No eligible replacement in an original bucket")
    bucket_members = defaultdict(list)
    for sample_id in approved_ids:
        bucket_members[bucket_by_id[sample_id]].append(sample_id)
    for bucket in bucket_members:
        bucket_members[bucket] = shuffled(bucket_members[bucket], seed + ord(bucket))

    retained_counts = Counter(sample_id for sample_id in old_schedule if sample_id in approved_ids)
    missing = defaultdict(list)
    for sample_id in approved_ids - set(retained_counts):
        missing[bucket_by_id[sample_id]].append(sample_id)
    for bucket in missing:
        missing[bucket] = shuffled(missing[bucket], seed * 3 + ord(bucket))

    schedule = []
    tie_cursor = Counter()
    for slot, old_id in enumerate(old_schedule):
        if old_id in approved_ids:
            schedule.append(old_id)
            continue
        bucket = bucket_by_id[old_id]
        if missing[bucket]:
            new_id = missing[bucket].pop()
        else:
            members = bucket_members[bucket]
            minimum = min(retained_counts[sample_id] for sample_id in members)
            candidates = [sample_id for sample_id in members if retained_counts[sample_id] == minimum]
            start = tie_cursor[bucket] % len(members)
            priority = {sample_id: (index - start) % len(members) for index, sample_id in enumerate(members)}
            candidates.sort(key=lambda sample_id: (priority[sample_id], sample_id))
            new_id = candidates[0]
            tie_cursor[bucket] += 1
        retained_counts[new_id] += 1
        schedule.append(new_id)
    if set(schedule) != approved_ids or len(schedule) != len(old_schedule):
        raise ValueError("Too few retired slots to cover all approved examples in their buckets")
    return schedule


def write_plan(folder, ordered, seed, mode):
    data = dict(version=SCHEDULE_VERSION, mode=mode, sample_ids=ordered, seed=seed)
    (folder / "schedule.json").write_text(json.dumps(data), encoding="utf8")


def main():
    ap = argparse.ArgumentParser(
        description="Build a List exposure schedule from untuned model predictions on BIRD train"
    )
    ap.add_argument("--bird", type=Path)
    ap.add_argument("--prior", type=Path, help="Earlier exposure JSON with sample_ids")
    ap.add_argument("--buckets", type=Path, help="JSONL of sample_id and schedule_bucket before filtering")
    ap.add_argument(
        "--inputs", type=Path, required=True, help="Training directory from preprocessing.prepare"
    )
    ap.add_argument(
        "--greedy", type=Path, help="List prompt outputs at temperature zero with n=1"
    )
    ap.add_argument("--sampled", type=Path, help="List prompt outputs with n=3")
    ap.add_argument("--exposures", type=int, default=14864)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()
    if args.prior or args.buckets:
        if not (args.prior and args.buckets) or args.greedy or args.sampled:
            ap.error("Pass --prior and --buckets together, without fresh predictions")
        tags = {}
        for row in records(args.buckets):
            if row["sample_id"] in tags:
                raise ValueError("Repeated List bucket ID")
            tags[row["sample_id"]] = row["schedule_bucket"]
        ids = [r["sample_id"] for r in records(args.inputs / "train_list.jsonl")]
        if len(ids) != len(set(ids)):
            raise ValueError("Repeated List input ID")
        plan = rebuild(ids, tags, read(args.prior)["sample_ids"], args.seed)
        write_plan(args.inputs, plan, args.seed, "replace")
        return
    if not (args.greedy and args.sampled and args.bird):
        ap.error("Fresh schedules need --greedy, --sampled and --bird")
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
    write_plan(args.inputs, ordered, args.seed, "fresh")


if __name__ == "__main__":
    main()
