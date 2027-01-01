import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from lenssql.versions import VERIFIER

from lenssql.data import emit, records


def balance(pairs):
    same, positive, negative = [], [], []
    for pair in sorted(pairs, key=lambda p: (p[0]["sample_id"], p[0]["i"])):
        a, b = pair[0]["distinct_a"], pair[0]["distinct_b"]
        if a == b:
            same.append(pair)
        else:
            (positive if a else negative).append(pair)
    random.Random(20261221).shuffle(negative)
    return same + positive + negative[:round(1.15 * len(positive))]


def main():
    p = argparse.ArgumentParser(description="Build verifier supervision from locally approved query pairs.")
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--review", required=True, type=Path)
    args = p.parse_args()
    accepted = set()
    for item in records(args.review):
        key = item.pop("review_id")
        if item.pop("approved") is True:
            if hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest() != key:
                raise ValueError("Reviewed pair content changed")
            accepted.add(key)
    grouped = defaultdict(list)
    for row in records(args.pairs / "proposed.jsonl"):
        if row["review_id"] in accepted:
            grouped[row["review_id"]].append(dict(row, approved=True))
    if not grouped:
        raise ValueError("No approved verifier training pairs")
    if set(grouped) != accepted:
        raise ValueError("Review contains unknown pairs")
    for pair in grouped.values():
        if (len(pair) != 2 or {r["orient"] for r in pair} != {0, 1}
                or any(r["prompt_version"] != VERIFIER for r in pair)):
            raise ValueError("Incomplete pair or changed prompt version")
        pair.sort(key=lambda x: x["orient"])
    keep = balance(grouped.values())
    if not keep:
        raise ValueError("No pairs after DISTINCT balancing")
    with (args.pairs / "train.jsonl").open("w", encoding="utf8") as f:
        for pair in keep:
            for row in pair:
                emit(f, row)
    print(len(keep), "approved training pairs after balancing")


if __name__ == "__main__":
    main()
