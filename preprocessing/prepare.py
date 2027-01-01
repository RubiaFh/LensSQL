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
    records,
    load_reference,
)
from lenssql.versions import GENERATORS, INDEPENDENT, versions
from .catalogs import column_profile, generation_notes, select_spider


def pack(tok, item, arm, messages, target=None, stamps=GENERATORS):
    row = {k: item[k] for k in ("sample_id", "question_id", "db_id")}
    row.update(messages=messages, prompt_version=stamps[arm])
    if target is not None:
        ids, length = encode(tok, messages, arm, target)
        row.update(input_ids=ids, target_length=length, target_SQL=target)
    return row


def db_groups(items):
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item["db_id"]].append((i, item))
    return groups


def spider_rows(root, tok, out, entries):
    schemas = {s["db_id"]: s for s in read(root / "tables.json")}
    dbs = root / "database"
    result = {}
    for db, group in db_groups(entries).items():
        catalog = Catalog(dbs, schemas[db])
        tables = p.prepare_spider_single_tables(catalog.schema, catalog.examples)
        index, enums = value_index(out, "ddl_extra", dbs, schemas[db])
        for i, item in group:
            hits = v.link_question_v2(index, enums, item["question"], "", top_k=12)
            messages = ddl_messages(item, tables, [], [], hits, tok, item["target_SQL"])
            result[i] = pack(tok, item, "ddl", messages, item["target_SQL"])
    return result


def value_index(out, tag, dbs, schema):
    db = schema["db_id"]
    file = out / "values" / tag / (db + ".json.gz")
    cache = v.build_or_load_cache(tag, dbs, [db], file)[db]
    profile = column_profile(dbs, schema)
    file.with_suffix(".profile.json").write_text(json.dumps(profile, ensure_ascii=False), encoding="utf8")
    return v.DBValueIndex(db, cache), v._extract_lowcard_enums(profile, cache)


def main():
    parser = argparse.ArgumentParser(description="Render List, DDL and Base prompts from local schema projections.")
    parser.add_argument("split", choices=["train", "dev"])
    parser.add_argument("--bird", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spider", type=Path)
    parser.add_argument("--reviews", type=Path, help="Completed train-only decision file from preprocessing.curation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--spider-review", type=Path, help="Reviewed Spider training IDs (JSONL)")
    parser.add_argument("--generation-notes", type=Path, help="Column descriptions, disambiguation and formulas")
    parser.add_argument("--catalog", type=Path, help="Static reference catalog with schema_map entries")
    parser.add_argument(
        "--projections",
        type=Path,
        required=True,
        help="Local JSON array with db_id, question_id and selected column indices or table_column_map.schema_map. Use one-based train IDs and native BIRD-dev IDs.",
    )
    args = parser.parse_args()
    train = args.split == "train"
    if train and not (args.spider and args.spider_review):
        parser.error("Training requires --spider and --spider-review")
    if not train and (args.spider or args.reviews or args.spider_review):
        parser.error("Only BIRD questions and retrieval inputs are allowed at inference")
    if args.limit is not None and (train or args.limit < 1):
        parser.error("--limit is for a BIRD-dev smoke test")
    split = args.split
    root = args.bird / split
    marker = root / "dataset.json"
    dataset = read(marker)["dataset"] if marker.exists() else "bird"
    stamps = versions(split, dataset)
    if dataset == "spider" and args.generation_notes:
        parser.error("BIRD column notes do not apply to Spider")
    reference = load_reference(args.catalog)
    notes = generation_notes(args.generation_notes, split)
    if train:
        extra_rows = select_spider(read(args.spider / "train_spider.json"), records(args.spider_review))
    dbs = root / (split + "_databases")
    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    items = list(bird_items(root, split, args.projections))[: args.limit]
    if args.reviews:
        from preprocessing.curation import apply_reviews
        items = apply_reviews(items, root, args.reviews)
    if not items:
        parser.error("Empty projection file")
    schemas = {s["db_id"]: s for s in read(root / (split + "_tables.json"))}
    out = args.out
    if out.exists() and any(out.iterdir()):
        parser.error("Use an empty output directory")
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    count = 0
    with ExitStack() as stack:
        files = {
            k: stack.enter_context((out / (k + ".jsonl")).open("w", encoding="utf8"))
            for k in [*stamps, "context", *(INDEPENDENT if train else {})]
        }
        trained = {k: {} for k in ["list", "ddl"]}
        for db, rows in db_groups(items).items():
            cat = Catalog(dbs, schemas[db], dataset=dataset)
            index, enums = value_index(out, split, dbs, schemas[db])
            for i, item in rows:
                sid = item["sample_id"]
                initial_values = []
                case, raw, matches, views = contexts(
                    item, cat, index, enums, train, dataset=dataset, reference=reference,
                    independent=initial_values if train else None,
                )
                if train:
                    from training.base_prompts import independent_views
                    for name, msgs in independent_views(case, cat, initial_values, tok).items():
                        emit(files[name], pack(tok, item, name, msgs, stamps=INDEPENDENT))
                tables, extra, fks = p.prepare_bird_tables_pair(
                    db, cat.physical, cat.tables, case, cat.schema, notes, cat.examples
                )
                target = item.get("target_SQL")
                if train and (not isinstance(target, str) or not target.strip()):
                    raise ValueError(f"Missing target at {sid}")
                views["ddl"] = ddl_messages(item, tables, extra, fks, matches, tok, target, dataset=dataset)
                ctx = dict(item, source=split, dataset=dataset, versions=stamps, raw=raw, matches=matches)
                ctx.pop("projection", None)
                if train:
                    ctx["target_SQL"] = target
                emit(files["context"], ctx)
                for arm, messages in views.items():
                    emit(files[arm], pack(tok, item, arm, messages, stamps=stamps))
                    if train and arm in trained:
                        trained[arm][i] = pack(tok, item, arm, messages, target)
                count += 1
                if count % 100 == 0 or count == len(items):
                    print(
                        f"{split}: {count}/{len(items)} ETA {(time.monotonic() - start) * (len(items) - count) / count:.1f}s",
                        flush=True,
                    )
    if train:
        mixed = spider_rows(args.spider, tok, out, extra_rows)
        with (out / "train_list.jsonl").open("w", encoding="utf8") as f:
            for i in sorted(trained["list"]):
                emit(f, trained["list"][i])
        combined = [trained["ddl"][i] for i in sorted(trained["ddl"])] + [
            mixed[i] for i in sorted(mixed)
        ]
        random.Random(12345).shuffle(combined)
        with (out / "train_ddl.jsonl").open("w", encoding="utf8") as f:
            for row in combined:
                emit(f, row)


if __name__ == "__main__":
    main()
