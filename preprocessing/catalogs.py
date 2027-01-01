"""Database profiles and locally supplied, reviewed training inputs."""

import random
import sqlite3
import time
from contextlib import closing

from lenssql.data import checked_db, descriptions, quote_ident, records
from lenssql.execution import resolve_db

# Different database IDs need not denote disjoint data.
SPIDER_OVERLAP = {
    "formula_1": "formula_1",
    "soccer_1": "european_football_2",
    "sakila_1": "movie_3",
}


def generation_notes(path, split):
    notes = {}
    if path is None:
        return notes
    for r in records(path):
        if not r.get("column") or r.get("split", split) != split:
            continue
        key = tuple(r[k].casefold() for k in ("db_id", "table", "column"))
        if key in notes:
            raise ValueError(f"Duplicate column metadata {key}")
        notes[key] = {field: r.get(field, "") for field in
                      ("retrieval_desc", "gen_disambig_note", "domain_formula")}
    return notes


def column_profile(dbs, schema):
    """Compute each column once. A thirteenth distinct value rules out a small enum."""
    db = checked_db(schema["db_id"])
    path = resolve_db(dbs, db)
    desc = descriptions(path)
    profile, sizes = {}, {}
    pks = {i for pk in schema["primary_keys"] for i in (pk if isinstance(pk, list) else [pk])}
    start = time.monotonic()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        for i, (tid, col) in enumerate(schema["column_names_original"]):
            if tid < 0 or col == "*":
                continue
            table = schema["table_names_original"][tid]
            qt, qc = quote_ident(table), quote_ident(col)
            deadline = time.monotonic() + 5
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
            try:
                if table not in sizes:
                    sizes[table] = conn.execute(f"SELECT COUNT(*) FROM {qt}").fetchone()[0]
                total = sizes[table]
                count = conn.execute(f"SELECT COUNT({qc}) FROM {qt}").fetchone()[0] if total else 0
                values = conn.execute(
                    f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT 13"
                ).fetchall()
                enum = 1 <= len(values) <= 12
                unique = dict.fromkeys(str(x).strip()[:32] for x, in values if str(x).strip())
                entry = dict(tbl=table, col=col, type=schema["column_types"][i].upper(), is_pk=i in pks,
                             desc=desc.get((table.lower(), col.lower()), {}).get("column_description", ""),
                             is_enum=enum, values=list(unique)[:12 if enum else 3],
                             null_pct=round(100 * (1 - count / total), 1) if total else 0.0)
            except sqlite3.OperationalError as exc:
                if "interrupted" not in str(exc):
                    raise
                entry = dict(tbl=table, col=col, status="timeout", is_enum=False)
            finally:
                conn.set_progress_handler(None, 0)
            profile[f"{table}\t{col}"] = entry
            if i and i % 20 == 0:
                remaining = len(schema["column_names_original"]) - 1 - i
                print(f"{db}: profiled {i} columns, ETA {(time.monotonic()-start)*remaining/i:.1f}s",
                      flush=True)
    return dict(db_id=db, columns=profile, row_counts=sizes)


def select_spider(raw, reviewed, limit=2022):
    """Apply the reviewed training population *before* seeded complexity sampling."""
    rows = {}
    for i, row in enumerate(raw):
        db = checked_db(row["db_id"])
        qid = row.get("question_id", i)
        sid = f"spider::{db}::{qid}"
        if sid in rows:
            raise ValueError(f"Duplicate Spider example {sid}")
        rows[sid] = dict(db_id=db, sample_id=sid, question_id=qid, question=row["question"],
                         target_SQL=row["query"].strip())
    keep, seen = [], set()
    for item in reviewed:
        sid = item["sample_id"]
        if sid in seen or sid not in rows or type(item.get("approved")) is not bool:
            raise ValueError(f"Invalid Spider review {sid}")
        seen.add(sid)
        row = rows[sid]
        if item["approved"] and row["db_id"].casefold() not in SPIDER_OVERLAP:
            keep.append(row)
    if not keep:
        raise ValueError("No reviewed, disjoint Spider examples")
    tiers = [[], [], []]
    for item in sorted(keep, key=lambda r: (r["db_id"], str(r["question_id"]))):
        sql = " " + item["target_SQL"].lower() + " "
        joins = sql.count(" join ")
        tier = 0 if joins >= 2 else (1 if joins or sql.count("select ") >= 2 else 2)
        tiers[tier].append(item)
    rng = random.Random(12345)
    for tier in tiers:
        rng.shuffle(tier)
    return (tiers[0] + tiers[1] + tiers[2])[:limit]
