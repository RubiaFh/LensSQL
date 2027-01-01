import argparse
import json
import time
from collections import Counter
from pathlib import Path

from lenssql.data import Catalog, checked_db, descriptions, read
from lenssql.execution import resolve_db

from .labels import extract_golden_schema_link, load_db_schema


def questions(root, split):
    seen = set()
    for i, r in enumerate(read(root / f"{split}.json"), 1):
        qid = int(r["question_id"]) if split == "dev" else i
        db = checked_db(r["db_id"])
        if qid in seen:
            raise ValueError(f"Repeated question ID {qid}")
        seen.add(qid)
        yield dict(question_id=qid, db_id=db, question=r["question"], evidence=r.get("evidence") or "")


def convert(root, schema, dataset="bird"):
    cat = Catalog(root, schema, dataset=dataset)
    db = cat.db
    meta = descriptions(resolve_db(root, db))
    names = schema.get("table_names", schema["table_names_original"])
    duplicates = Counter(s.strip().casefold() for s in names)
    if any(n != 1 for n in duplicates.values()) or not all(t.strip() for t in names):
        names = schema["table_names_original"]
    for i, t in enumerate(cat.tables):
        tn = t["original_table_name"]
        t["table_name"] = names[i].strip()
        t["table_description"] = ""
        for c in t["columns"]:
            cn = c["original_column_name"]
            c["col"] = meta.get((tn.lower(), cn.lower()), {}).get("column_name") or cn
    return cat.tables


def make_labels(root):
    dbs = root / "train_databases"
    schemas = {}
    result = []
    for i, r in enumerate(read(root / "train.json"), 1):
        db = checked_db(r["db_id"])
        if db not in schemas:
            schemas[db] = load_db_schema(resolve_db(dbs, db))
        links = extract_golden_schema_link(r["SQL"], schemas[db])
        result.append(dict(db_id=db, question_id=i, golden_schema_link=links))
        if i % 100 == 0:
            print(f"Train SQL dependencies: {i}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(
        description="Prepare local BIRD schema metadata and train-only column labels"
    )
    ap.add_argument("split", choices=["train", "dev"])
    ap.add_argument("--bird", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.bird / args.split
    dbs = root / (args.split + "_databases")
    schemas = read(root / (args.split + "_tables.json"))
    tables = {}
    start = time.monotonic()
    marker = root / "dataset.json"
    dataset = read(marker)["dataset"] if marker.exists() else "bird"
    for i, s in enumerate(schemas, 1):
        tables[s["db_id"]] = convert(dbs, s, dataset)
        print(
            f"{i}/{len(schemas)} {s['db_id']} ETA {(time.monotonic() - start) * (len(schemas) - i) / i:.1f}s",
            flush=True,
        )
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "schemas.json").write_text(json.dumps(tables, ensure_ascii=False), encoding="utf8")
    if args.split == "train":
        (args.out / "labels.json").write_text(
            json.dumps(make_labels(root), ensure_ascii=False), encoding="utf8"
        )


if __name__ == "__main__":
    main()
