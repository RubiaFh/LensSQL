"""Export review records and apply reviewed BIRD train targets without mutating the dataset."""
import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

from lenssql.data import checked_db, emit, read, records
from lenssql.execution import connect, resolve_db, _exec_exact

REVIEW_VERSION = "bird_train_review_v1"


def original(row, number):
    record = dict(sample_id=f"{checked_db(row['db_id'])}::{number}",
                  question=row["question"], evidence=row.get("evidence") or "",
                  sql=row["SQL"].strip(), version=REVIEW_VERSION)
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return dict(record, fingerprint=digest)


def apply_reviews(items, root, path):
    """An explicit decision is required for every projected training item."""
    raw = read(root / "train.json")
    reviews = {}
    for row in records(path):
        sid = row["sample_id"]
        if sid in reviews or row.get("decision") not in {"keep", "drop", "correct"}:
            raise ValueError(f"Missing or duplicate decision for {sid}")
        reviews[sid] = row
    if set(reviews) != {r["sample_id"] for r in items}:
        raise ValueError("Review IDs do not match train projections")
    start, kept = time.monotonic(), []
    with ExitStack() as stack:
        dbs = {}
        for number, item in enumerate(items, 1):
            sid, db, qid = item["sample_id"], checked_db(item["db_id"]), item["question_id"]
            row = reviews[sid]
            reference = original(raw[qid-1], qid)
            if (any(row.get(k) != v for k, v in reference.items())
                    or item["target_SQL"] != reference["sql"]):
                raise ValueError(f"Stale review of {sid}")
            decision = row["decision"]
            replacement = (row.get("replacement_sql") or "").strip()
            if decision != "keep" and not (row.get("reason") or "").strip():
                raise ValueError(f"Record a reason for {sid}")
            if decision == "correct":
                if not replacement or replacement == reference["sql"]:
                    raise ValueError(f"Expected a replacement for {sid}")
                if db not in dbs:
                    dbs[db] = connect(resolve_db(root / "train_databases", db))
                    stack.callback(dbs[db].close)
                if _exec_exact(dbs[db], replacement, 30)[0] != "ok":
                    raise ValueError(f"Replacement failed execution for {sid}")
                kept.append(dict(item, target_SQL=replacement))
            elif replacement:
                raise ValueError(f"Unexpected replacement for {sid}")
            elif decision == "keep":
                kept.append(item)
            if number % 50 == 0 or number == len(items):
                eta = (time.monotonic()-start) * (len(items)-number) / number
                print(f"Review {number}/{len(items)} ETA {eta:.1f}s", flush=True)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bird", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = read(args.bird / "train" / "train.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as sink:
        for i, row in enumerate(data, 1):
            emit(sink, dict(original(row, i), decision=None, reason="", replacement_sql=""))


if __name__ == "__main__":
    main()
