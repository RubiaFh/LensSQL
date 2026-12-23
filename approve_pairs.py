import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from lenssql.data import emit, records


def main():
    p = argparse.ArgumentParser()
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
    for kind in ("q", "c"):
        grouped = defaultdict(list)
        for row in records(args.pairs / (kind + "_proposed.jsonl")):
            if row["review_id"] in accepted:
                grouped[row["review_id"]].append(dict(row, approved=True))
        if not grouped:
            raise ValueError(f"No approved training pairs for {kind}")
        keep = []
        distinct_match = []
        distinct_other = []
        for pair in grouped.values():
            if len(pair) != 2 or {r["orient"] for r in pair} != {0, 1}:
                raise ValueError("Incomplete pair")
            pair.sort(key=lambda x: x["orient"])
            a, b = pair[0]["distinct_a"], pair[0]["distinct_b"]
            if kind == "q" and a != b:
                (distinct_match if a else distinct_other).append(pair)
            else:
                keep.append(pair)
        random.Random(12345).shuffle(distinct_other)
        keep += distinct_match + distinct_other[: round(1.15 * len(distinct_match))]
        if not keep:
            raise ValueError("No pairs after DISTINCT balancing")
        with (args.pairs / (kind + "_train.jsonl")).open("w", encoding="utf8") as f:
            for pair in keep:
                for row in pair:
                    emit(f, row)
        print(kind, len(keep), "pairs")


if __name__ == "__main__":
    main()
