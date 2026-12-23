import hashlib
import time
from contextlib import closing

import numpy as np

from lenssql.data import checked_db, quote_ident
from lenssql.execution import connect, resolve_db

from .features import case_score_features
from .metadata import norm

CAP = 32
MIN_KEEP = 4
MARGIN = 2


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


def project(corpus, scores, schemas, items, train, budget_head=None):
    lookup = {}
    for db, s in schemas.items():
        lookup[norm(db)] = {
            (norm(s["table_names_original"][t]), norm(c)): idx
            for idx, (t, c) in enumerate(s["column_names_original"])
            if t >= 0
        }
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
        if budget_head is None:
            n = int(np.sum(local >= threshold(sid, train)))
        else:
            n = int(np.ceil(budget_head.predict([case_score_features(local, case)])[0])) + MARGIN
        order = np.argsort(-local, kind="stable")[: int(np.clip(n, MIN_KEEP, CAP))]
        parts = [case["candidates"][int(i)] for i in order]
        indices = [lookup[db][key] for key in parts]
        projections[key] = dict(
            db_id=sample["db_id"], question_id=sample["question_id"], selected=indices
        )
    return [projections[norm(r["db_id"]), str(r["question_id"])] for r in items]
