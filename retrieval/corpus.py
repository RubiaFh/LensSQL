from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import features as V2
from . import trace as V1
from .metadata import Metadata, norm

if TYPE_CHECKING:
    from graph.encoders import LocalBGE


def build_withrewrite_corpus(
    *,
    tag: str,
    base_path: Path,
    gold_path: Path | None,
    schemas_path: Path,
    values: dict,
    bge: LocalBGE,
    tmp: Path,
) -> dict:

    rows = json.loads(base_path.read_text(encoding="utf-8"))
    raw_schemas = json.loads(schemas_path.read_text(encoding="utf-8"))
    meta = Metadata(str(schemas_path))

    texts: list[str] = []
    col_text_map: dict[tuple[str, str, str], tuple[str, str]] = {}
    for db, tbls in raw_schemas.items():
        ndb = norm(db)
        for t in tbls:
            tn = norm(t.get("original_table_name") or t.get("table_name"))
            for c in t.get("columns") or []:
                cn = norm(c.get("original_column_name") or c.get("col"))
                desc = meta.col_desc.get((ndb, tn, cn), "")
                dtxt = f"{cn}: {desc}"[:160]
                col_text_map[(ndb, tn, cn)] = (cn, dtxt)
                texts.append(cn)
                texts.append(dtxt)

    q_text_by_key: dict[tuple[str, str], str] = {}
    trace_by_db: dict[str, set[str]] = {}
    kw_counts = []
    for row in rows:
        k = V1.row_key(row)
        qtxt = norm(row.get("question") or "") + " " + norm(row.get("evidence") or "")
        q_text_by_key[k] = qtxt
        texts.append(qtxt)
        ctx = (row.get("table_column_map") or {}).get("reasoning_context") or {}
        rw = ctx.get("rewrite_result") or {}
        kws = [str(v) for v in (rw.get("keywords") or []) if isinstance(v, str) and v]
        rq = str(rw.get("rewritten_question") or row.get("question") or "").strip()
        kw_counts.append(len(kws))
        for t in kws + [rq]:
            if t:
                trace_by_db.setdefault(k[0], set()).add(t)

    print(
        f"[{tag}] cases={len(rows)}, avg_keywords={sum(kw_counts) / max(1, len(kw_counts)):.2f}, "
        f"zero_kw={sum(1 for x in kw_counts if x == 0)}",
        flush=True,
    )

    loaded_caches: dict[str, dict] = {}
    missing_trace = 0
    for db, tset in trace_by_db.items():
        cd = {}
        loaded_caches[db] = cd
        for t in tset:
            if V1.md5_text(t) not in cd:
                texts.append(t)
                missing_trace += 1

    print(
        f"[{tag}] encoding {len(set(texts))} unique texts (missing_trace={missing_trace})...",
        flush=True,
    )
    vec_map = bge.encode_many(texts, batch_size=128)

    for db, cd in loaded_caches.items():
        for t in trace_by_db[db]:
            h = V1.md5_text(t)
            if h not in cd:
                cd[h] = vec_map[t].tolist()
        (tmp / f"emb_cache_{db}.json").write_text(json.dumps(cd), encoding="utf-8")

    emb: dict = {}
    sc: dict[str, dict] = {}
    st: dict[str, dict] = {}
    for (ndb, tn, cn), (nt, dt) in col_text_map.items():
        emb[(ndb, tn, cn)] = vec_map[dt]
        emb[("n", ndb, tn, cn)] = vec_map[nt]
        sc.setdefault(ndb, {})[(tn, cn)] = vec_map[dt]
    for db, tbls in raw_schemas.items():
        ndb = norm(db)
        for t in tbls:
            tn = norm(t.get("original_table_name") or t.get("table_name"))
            cvs = [
                sc[ndb][(tn, norm(c.get("original_column_name") or c.get("col")))]
                for c in (t.get("columns") or [])
                if (tn, norm(c.get("original_column_name") or c.get("col"))) in sc.get(ndb, {})
            ]
            if cvs:
                mv = np.mean(np.stack(cvs), axis=0)
                mv = mv / (np.linalg.norm(mv) + 1e-12)
                st.setdefault(ndb, {})[tn] = mv.astype(np.float32)

    for k, qt in q_text_by_key.items():
        emb[("q", k[0], k[1])] = vec_map[qt]

    sc, st = V2.align_static_catalog(sc, st, str(schemas_path))
    corpus = V2.build_corpus(
        base_path=str(base_path),
        gold_path=str(gold_path) if gold_path is not None else None,
        meta=meta,
        emb=emb,
        values=values,
        static_columns=sc,
        static_tables=st,
        query_cache_dir=str(tmp),
        tag=tag,
    )

    fnames = V2.FEATURE_NAMES
    kw_idx = fnames.index("keyword_col_max_similarity")
    nz = float(np.mean(corpus["features"][:, kw_idx] > 0))
    print(
        f"[{tag}] audit: keyword_col_max_similarity > 0 on {nz * 100:.1f}% rows, audit={corpus['audit']}",
        flush=True,
    )
    return corpus
