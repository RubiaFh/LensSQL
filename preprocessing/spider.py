"""Adapt one Spider-family split to the common inference interface without copying gold SQL."""
import argparse
import json
import shutil
import time
from pathlib import Path

from lenssql.data import checked_db, read
from lenssql.execution import resolve_db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out / "dev"
    if root.exists():
        parser.error("Use a new split directory")
    schemas = read(args.tables)
    index = {s["db_id"]: s for s in schemas}
    if len(index) != len(schemas):
        raise ValueError("Duplicate schema")
    items = []
    for n, row in enumerate(read(args.questions)):
        db = checked_db(row["db_id"])
        if db not in index or not row["question"].strip():
            raise ValueError(f"Missing schema or question at row {n}")
        items.append(dict(question_id=n, db_id=db, question=row["question"], evidence=""))
    if not items:
        raise ValueError("No questions")
    requested = sorted({row["db_id"] for row in items})
    sources = {db: resolve_db(args.database, db) for db in requested}
    # Copy only the canonical SQLite database for each schema. The evaluator scans
    # every .sqlite file in each directory, including any test-suite variants.
    start = time.monotonic()
    for i, db in enumerate(requested, 1):
        folder = root / "dev_databases" / db
        folder.mkdir(parents=True)
        shutil.copyfile(sources[db], folder / f"{db}.sqlite")
        if i % 25 == 0 or i == len(requested):
            eta = (time.monotonic() - start) * (len(requested) - i) / i
            print(f"{i}/{len(requested)} databases ETA {eta:.1f}s", flush=True)
    for name, data in (("dataset.json", {"dataset": "spider"}), ("dev.json", items), ("dev_tables.json", [index[d] for d in requested])):
        (root / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
