import argparse
import json
import random
from pathlib import Path

from lenssql.data import emit, read, records
from lenssql.versions import GENERATORS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    args = parser.parse_args()
    root = args.train
    ids = [r["sample_id"] for r in records(root / "context.jsonl")]
    random.Random(12345).shuffle(ids)
    split = {"A": ids[::2], "B": ids[1::2]}
    if not split["B"] or len(ids) != len(set(ids)):
        raise ValueError("Expected at least two distinct training items")
    (root / "folds.json").write_text(json.dumps(split), encoding="utf8")
    for fold in ("A", "B"):
        excluded = set(split[fold])
        out = root / fold
        out.mkdir(exist_ok=True)
        for fname in ["train_ddl", "train_list", "context", *GENERATORS]:
            with (out / (fname + ".jsonl")).open("w", encoding="utf8") as out_file:
                for row in records(root / (fname + ".jsonl")):
                    if (row["sample_id"] in excluded) != fname.startswith("train_"):
                        emit(out_file, row)
        schedule = read(root / "schedule.json")
        schedule["sample_ids"] = [sid for sid in schedule["sample_ids"] if sid not in excluded]
        (out / "schedule.json").write_text(json.dumps(schedule), encoding="utf8")
        print(f"Fold {fold}: held out {len(excluded)} BIRD questions")


if __name__ == "__main__":
    main()
