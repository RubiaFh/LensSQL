import argparse
import hashlib
import json
from pathlib import Path

from lenssql.data import emit, read, records
from lenssql.versions import TRAIN_GENERATORS, FOLD_VERSION, SCHEDULE_VERSION


def assign(sid):
    value = hashlib.sha1((FOLD_VERSION + "::" + sid).encode("utf8")).hexdigest()
    return "B" if int(value[:8], 16) % 2 else "A"


def main():
    parser = argparse.ArgumentParser(description="Split generator inputs for held-out candidate generation.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eligible", type=Path, help="Local verifier question IDs as a JSON array")
    parser.add_argument("--contexts", type=Path, help="Separate verifier sampling inputs, if available")
    args = parser.parse_args()
    root = args.train
    source = args.contexts or root
    ids = [r["sample_id"] for r in records(source / "context.jsonl")]
    selected = read(args.eligible) if args.eligible else ids
    if (not selected or len(set(ids)) != len(ids) or len(set(selected)) != len(selected)
            or not set(selected).issubset(ids)):
        raise ValueError("Invalid sampling population")
    split = {k: sorted(s for s in selected if assign(s) == k) for k in ("A", "B")}
    if not all(split.values()):
        raise ValueError("Both generator folds need eligible examples")
    split["version"] = FOLD_VERSION
    (root / "folds.json").write_text(json.dumps(split), encoding="utf8")
    for fold in ("A", "B"):
        excluded = set(split[fold])
        out = root / fold
        out.mkdir(exist_ok=True)
        for fname in ["train_ddl", "train_list", "context", *TRAIN_GENERATORS]:
            with (out / (fname + ".jsonl")).open("w", encoding="utf8") as out_file:
                directory = root if fname.startswith("train_") else source
                for row in records(directory / (fname + ".jsonl")):
                    if (row["sample_id"] in excluded) != fname.startswith("train_"):
                        emit(out_file, row)
        schedule = read(root / "schedule.json")
        if schedule.get("version") != SCHEDULE_VERSION:
            raise ValueError("Incompatible List schedule")
        schedule["sample_ids"] = [sid for sid in schedule["sample_ids"] if sid not in excluded]
        (out / "schedule.json").write_text(json.dumps(schedule), encoding="utf8")
        print(f"Fold {fold}: held out {len(excluded)} BIRD questions")


if __name__ == "__main__":
    main()
