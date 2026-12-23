import argparse
import json
import random
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from tokenizers import Tokenizer

from lenssql import prompts as p
from lenssql import values as v
from lenssql.data import (
    Catalog,
    bird_items,
    contexts,
    ddl_messages,
    emit,
    encode,
    read,
)
from lenssql.versions import GENERATORS


def pack(tok, item, arm, messages, target=None):
    row = {k: item[k] for k in ("sample_id", "question_id", "db_id")}
    row.update(messages=messages, prompt_version=GENERATORS[arm])
    if target is not None:
        ids, length = encode(tok, messages, arm, target)
        row.update(input_ids=ids, target_length=length, target_SQL=target)
    return row


def db_groups(items):
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item["db_id"]].append((i, item))
    return groups


def spider_rows(root, tok, out):
    raw = read(root / "train_spider.json")
    schemas = {s["db_id"]: s for s in read(root / "tables.json")}
    tiers = [[], [], []]
    for i, row in enumerate(raw, 1):
        sql = row["query"].strip()
        db = row["db_id"]
        qid = row.get("question_id", i)
        sql_low = " " + sql.lower() + " "
        joins = sql_low.count(" join ")
        tier = 0 if joins >= 2 else (1 if joins or sql_low.count("select ") >= 2 else 2)
        tiers[tier].append(
            dict(
                question_id=qid,
                db_id=db,
                sample_id=f"spider::{db}::{qid}",
                question=row["question"],
                target_SQL=sql,
            )
        )
    rng = random.Random(12345)
    for tier in tiers:
        rng.shuffle(tier)
    entries = (tiers[0] + tiers[1] + tiers[2])[:2022]
    dbs = root / "database"
    result = {}
    for db, group in db_groups(entries).items():
        catalog = Catalog(dbs, schemas[db])
        tables = p.prepare_spider_single_tables(catalog.schema, catalog.examples)
        index, enums = value_index(out, "ddl_extra", dbs, db)
        for i, item in group:
            hits = v.link_question_v2(index, enums, item["question"], "", top_k=12)
            messages = ddl_messages(item, tables, [], [], hits, tok, item["target_SQL"])
            result[i] = pack(tok, item, "ddl", messages, item["target_SQL"])
    return result


def value_index(out, tag, dbs, db):
    file = out / "values" / tag / (db + ".json.gz")
    cache = v.build_or_load_cache(tag, dbs, [db], file)[db]
    return v.DBValueIndex(db, cache), v._extract_lowcard_enums({}, cache)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "dev"])
    parser.add_argument("--bird", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spider", type=Path)
    parser.add_argument(
        "--eligible", type=Path, help="Optional local JSON list of approved BIRD training sample IDs"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--projections",
        type=Path,
        required=True,
        help="Local JSON array with db_id, question_id and selected column indices or table_column_map.schema_map. Use one-based train IDs and native BIRD-dev IDs.",
    )
    parser.add_argument(
        "--schedule", type=Path, help="List training exposure order, JSON object with sample_ids"
    )

    args = parser.parse_args()
    train = args.split == "train"
    if train and not args.spider:
        parser.error("Training requires --spider")
    if not train and (args.spider or args.schedule or args.eligible):
        parser.error("Only BIRD questions and retrieval inputs are allowed at inference")
    if args.limit is not None and (train or args.limit < 1):
        parser.error("--limit is for a BIRD-dev smoke test")
    split = args.split
    root = args.bird / split
    dbs = root / (split + "_databases")
    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    items = list(bird_items(root, split, args.projections))[: args.limit]
    if args.eligible:
        keep = set(read(args.eligible))
        items = [r for r in items if r["sample_id"] in keep]
        if len(items) != len(keep):
            raise ValueError("Unknown training ID")
    if not items:
        parser.error("Empty projection file")
    if train and args.schedule:
        schedule = read(args.schedule)
        if set(schedule["sample_ids"]) != {r["sample_id"] for r in items}:
            raise ValueError("List schedule and train projections must cover the same sample IDs")
    schemas = {s["db_id"]: s for s in read(root / (split + "_tables.json"))}
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    count = 0
    with ExitStack() as stack:
        files = {
            k: stack.enter_context((out / (k + ".jsonl")).open("w", encoding="utf8"))
            for k in [*GENERATORS, "context"]
        }
        trained = {k: {} for k in ["list", "ddl"]}
        for db, rows in db_groups(items).items():
            cat = Catalog(dbs, schemas[db])
            index, enums = value_index(out, split, dbs, db)
            for i, item in rows:
                sid = item["sample_id"]
                case, raw, matches, views = contexts(item, cat, index, enums, train)
                tables, extra, fks = p.prepare_bird_tables_pair(
                    db, cat.physical, cat.tables, case, cat.schema, {}, cat.examples
                )
                target = item.get("target_SQL")
                if train and (not isinstance(target, str) or not target.strip()):
                    raise ValueError(f"Missing target at {sid}")
                views["ddl"] = ddl_messages(item, tables, extra, fks, matches, tok, target)
                ctx = dict(item, source=split, raw=raw, matches=matches)
                if train:
                    ctx["target_SQL"] = target
                emit(files["context"], ctx)
                for arm, messages in views.items():
                    emit(files[arm], pack(tok, item, arm, messages))
                    if train and arm in trained:
                        trained[arm][i] = pack(tok, item, arm, messages, target)
                count += 1
                if count % 100 == 0 or count == len(items):
                    print(
                        f"{split}: {count}/{len(items)} ETA {(time.monotonic() - start) * (len(items) - count) / count:.1f}s",
                        flush=True,
                    )
    if train:
        mixed = spider_rows(args.spider, tok, out)
        with (out / "train_list.jsonl").open("w", encoding="utf8") as f:
            for i in sorted(trained["list"]):
                emit(f, trained["list"][i])
        if args.schedule:
            (out / "schedule.json").write_text(
                json.dumps({"sample_ids": schedule["sample_ids"]}), encoding="utf8"
            )
        combined = [trained["ddl"][i] for i in sorted(trained["ddl"])] + [
            mixed[i] for i in sorted(mixed)
        ]
        random.Random(12345).shuffle(combined)
        with (out / "train_ddl.jsonl").open("w", encoding="utf8") as f:
            for row in combined:
                emit(f, row)


if __name__ == "__main__":
    main()
