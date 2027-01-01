from copy import deepcopy

import hashlib
import time
from contextlib import closing

import numpy as np

from lenssql.data import checked_db, quote_ident
from lenssql.execution import connect, resolve_db

from .metadata import norm

CAP = 32
MIN_KEEP = 4


def cell_values(root, schemas):
    values = {}
    start = time.monotonic()
    for i, (db, tables) in enumerate(schemas.items(), 1):
        path = resolve_db(root, checked_db(db))
        with closing(connect(path)) as conn:
            for t in tables:
                name = t["original_table_name"]
                for col in t["columns"]:
                    cname = col["original_column_name"]
                    qt, qc = quote_ident(name), quote_ident(cname)
                    stop = time.monotonic() + 12
                    conn.set_progress_handler(lambda: time.monotonic() >= stop, 10000)
                    try:
                        rows = conn.execute(
                            f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT 1000"
                        )
                        values[norm(db), norm(name), norm(cname)] = {norm(str(r[0])) for r in rows} - {
                            ""
                        }
                    except Exception as error:
                        if "interrupted" not in str(error):
                            raise
                    finally:
                        conn.set_progress_handler(None, 0)
        print(
            f"Ranker values {i}/{len(schemas)} ETA {(time.monotonic() - start) * (len(schemas) - i) / i:.1f}s",
            flush=True,
        )
    return values


def threshold(sample_id, train):
    if train and int(hashlib.md5(sample_id.encode()).hexdigest()[:8], 16) % 2:
        return 0.005
    return 0.008


def _index(tables):
    by_table, by_column = {}, {}
    for table in tables:
        tn = norm(table.get("original_table_name") or table["table_name"])
        if tn in by_table:
            raise ValueError(f"Duplicate table {tn}")
        by_table[tn] = table
        for column in table["columns"]:
            cn = norm(column.get("original_column_name") or column["col"])
            if (tn, cn) in by_column:
                raise ValueError(f"Duplicate column {tn}.{cn}")
            by_column[tn, cn] = column
    return by_table, by_column


def materialize(row, schema_index, ranked):
    """Carry retrieval metadata through ranking. Expansion can add unseen columns."""
    base = row.get("table_column_map") or {}
    tables, cols = _index(base.get("schema_map", []))
    catalog_tables, catalog_cols = schema_index
    selected = {}
    for rank, ((tn, cn), score) in enumerate(ranked, 1):
        table = tables.get(tn) or catalog_tables.get(tn)
        col = cols.get((tn, cn)) or catalog_cols.get((tn, cn))
        if not table or not col:
            raise ValueError(f"Missing metadata for {row['db_id']}.{tn}.{cn}")
        if tn not in selected:
            selected[tn] = dict(
                db_id=row["db_id"], table_name=table.get("table_name") or tn,
                original_table_name=table.get("original_table_name") or table.get("table_name") or tn,
                primary_keys=deepcopy(table.get("primary_keys") or []),
                foreign_keys=deepcopy(table.get("foreign_keys") or []),
                _phase_score=table.get("_phase_score", 0.0), columns=[],
            )
        # Do not copy question-level fields or training targets into the schema.
        entry = {k: deepcopy(col[k]) for k in (
            "col", "original_column_name", "type", "description", "value_description",
            "examples", "_phase_score"
        ) if k in col}
        entry.update(_dcrp_v2_score=round(float(score), 8), _dcrp_v2_rank=rank)
        selected[tn]["columns"].append(entry)
    return {"schema_map": list(selected.values())}


def project(corpus, scores, schemas, items, train, *, catalog=None):
    lookup = {}
    for db, s in schemas.items():
        lookup[norm(db)] = {
            (norm(s["table_names_original"][t]), norm(c)): idx
            for idx, (t, c) in enumerate(s["column_names_original"])
            if t >= 0
        }
    static = {norm(db): _index(tables) for db, tables in (catalog or {}).items()}
    projections = {}
    sources = {(norm(r["db_id"]), str(r["question_id"])): r for r in items}
    if len(sources) != len(items) or set(sources) != set(corpus["keys"]):
        raise ValueError("Candidate IDs do not match the input questions")
    for idx, case in enumerate(corpus["cases"]):
        key = case["key"]
        db, qid = key
        sample = sources[key]
        sid = sample["db_id"] + "::" + qid
        start, end = corpus["case_starts"][idx : idx + 2]
        local = scores[start:end]
        if len(local) == 0 or not np.isfinite(local).all():
            raise ValueError(f"Invalid classifier output for {sid}")
        n = int(np.sum(local >= threshold(sid, train)))
        order = np.argsort(-local, kind="stable")[: int(np.clip(n, MIN_KEEP, CAP))]
        parts = [case["candidates"][int(i)] for i in order]
        indices = [lookup[db][key] for key in parts]
        record = dict(db_id=sample["db_id"], question_id=sample["question_id"], selected=indices)
        if catalog is not None:
            ranked = zip(parts, local[order], strict=True)
            record["table_column_map"] = materialize(sample, static[db], ranked)
        projections[key] = record
    return [projections[norm(r["db_id"]), str(r["question_id"])] for r in items]
