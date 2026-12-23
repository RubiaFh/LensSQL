from __future__ import annotations

import gc
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

from . import trace as V1
from .metadata import STOP, TOK, Metadata, case_candidates, literals_of, norm

BASE_FEATURES = list(V1.BASE_FEATURES)
GRAPH_FEATURES = [
    "is_nonbase_candidate",
    "src_seed_vector",
    "src_ppr_neighbor",
    "src_evidence_or_name",
    "src_join_key",
    "src_table_first",
    "src_cross_val_downgraded",
    "table_degree",
    "table_emb_max",
    "table_emb_top2_mean",
    "table_lexical_max",
    "distance_to_anchor_1",
    "distance_to_anchor_3",
    "same_as_anchor_1",
    "on_anchor_shortest_path",
    "max_product_path_proxy",
    "inverse_sqrt_table_width",
]
TRACE_FEATURES = list(V1.TRACE_FEATURES)
COMPETITION_FEATURES = [
    "table_candidate_count",
    "table_base_count",
    "table_nonbase_count",
    "table_base_fraction",
    "semantic_rank_strength_within_table",
    "trace_rank_strength_within_table",
    "lexical_rank_strength_within_table",
    "phase_rank_strength_within_table",
    "semantic_margin_to_table_top",
    "trace_margin_to_table_top",
    "semantic_gap_to_next",
    "trace_gap_to_next",
    "semantic_rank_strength_case",
    "trace_rank_strength_case",
    "same_table_as_case_top_semantic",
    "table_top_semantic_margin_to_case_top",
    "base_source_count",
]
FEATURE_NAMES = BASE_FEATURES + GRAPH_FEATURES + TRACE_FEATURES + COMPETITION_FEATURES


def align_static_catalog(static_columns, static_tables, schemas_path):

    schemas = json.loads(Path(schemas_path).read_text(encoding="utf-8"))
    alias = {}
    for db, tables in schemas.items():
        db_key = norm(db)
        for table in tables:
            canonical = norm(table.get("table_name") or table.get("original_table_name"))
            original = norm(table.get("original_table_name") or table.get("table_name"))
            if canonical and original:
                alias[(db_key, canonical)] = original
                alias[(db_key, original)] = original
    aligned_columns, aligned_tables = {}, {}
    for db, pairs in static_columns.items():
        for (table, column), vector in pairs.items():
            target_table = alias.get((norm(db), norm(table)), norm(table))
            aligned_columns.setdefault(norm(db), {})[(target_table, norm(column))] = vector
    for db, tables in static_tables.items():
        for table, vector in tables.items():
            target_table = alias.get((norm(db), norm(table)), norm(table))
            aligned_tables.setdefault(norm(db), {})[target_table] = vector
    return aligned_columns, aligned_tables


def _rank_features(items: Iterable[Tuple[Tuple[str, str], float]]):
    ordered = sorted(items, key=lambda row: (-float(row[1]), row[0]))
    n = len(ordered)
    out = {}
    top = float(ordered[0][1]) if ordered else 0.0
    for index, (pair, raw_value) in enumerate(ordered):
        value = float(raw_value)
        strength = 1.0 if n <= 1 else 1.0 - index / (n - 1)
        next_value = float(ordered[index + 1][1]) if index + 1 < n else value
        out[pair] = {
            "strength": strength,
            "margin_top": value - top,
            "gap_next": value - next_value,
        }
    return out


def _prepare_trace_catalog(static_columns, static_tables):
    catalog = {}
    for db in sorted(set(static_columns) | set(static_tables)):
        col_map = static_columns.get(db, {})
        tab_map = static_tables.get(db, {})
        col_keys = sorted(col_map)
        tab_keys = sorted(tab_map)
        catalog[db] = {
            "col_index": {pair: i for i, pair in enumerate(col_keys)},
            "tab_index": {table: i for i, table in enumerate(tab_keys)},
            "col_matrix": np.stack([col_map[pair] for pair in col_keys])
            if col_keys
            else np.zeros((0, 1), dtype=np.float32),
            "tab_matrix": np.stack([tab_map[table] for table in tab_keys])
            if tab_keys
            else np.zeros((0, 1), dtype=np.float32),
        }
    return catalog


def _seed_trace_features_prepared(target_texts, candidate_pairs, catalog, query_cache):
    col_index = catalog["col_index"]
    tab_index = catalog["tab_index"]
    col_matrix = catalog["col_matrix"]
    tab_matrix = catalog["tab_matrix"]
    probe_vectors, missing = [], 0
    for text in target_texts:
        vector = query_cache.get(V1.md5_text(text))
        if isinstance(vector, list) and vector:
            probe_vectors.append(V1.normalize_vector(vector))
        else:
            probe_vectors.append(None)
            missing += 1
    dim = col_matrix.shape[1] if len(col_matrix) else (tab_matrix.shape[1] if len(tab_matrix) else 1)
    probe_matrix = np.stack(
        [vector if vector is not None else np.zeros(dim, dtype=np.float32) for vector in probe_vectors]
    )
    col_sim = probe_matrix @ col_matrix.T if len(col_matrix) else np.zeros((len(target_texts), 0))
    tab_sim = probe_matrix @ tab_matrix.T if len(tab_matrix) else np.zeros((len(target_texts), 0))
    col_rank = V1.rank_matrix(col_sim)
    tab_rank = V1.rank_matrix(tab_sim)
    rewrite_i = max(0, len(target_texts) - 1)
    keyword_idx = list(range(max(0, len(target_texts) - 1)))

    out = {}
    for pair in candidate_pairs:
        ci, ti = col_index.get(pair), tab_index.get(pair[0])
        if ci is None:
            raise RuntimeError(f"Static Column embedding missing for {pair}")
        if ti is None:
            raise RuntimeError(f"Static Table embedding missing for {pair[0]}")
        col_scores, col_ranks = col_sim[:, ci], col_rank[:, ci]
        tab_scores, tab_ranks = tab_sim[:, ti], tab_rank[:, ti]
        kw_col_scores = col_scores[keyword_idx] if keyword_idx else np.asarray([], dtype=np.float32)
        kw_col_ranks = col_ranks[keyword_idx] if keyword_idx else np.asarray([], dtype=np.int16)
        kw_tab_scores = tab_scores[keyword_idx] if keyword_idx else np.asarray([], dtype=np.float32)
        kw_tab_ranks = tab_ranks[keyword_idx] if keyword_idx else np.asarray([], dtype=np.int16)
        col_top15 = (col_ranks <= 15) & (col_scores >= 0.38)
        tab_top15 = (tab_ranks <= 15) & (tab_scores >= 0.38)
        out[pair] = [
            float(col_scores[rewrite_i]),
            1.0 / float(col_ranks[rewrite_i]),
            float(col_top15[rewrite_i]),
            float(np.max(kw_col_scores)) if len(kw_col_scores) else 0.0,
            float(np.max(1.0 / kw_col_ranks)) if len(kw_col_ranks) else 0.0,
            float(np.sum((kw_col_ranks <= 15) & (kw_col_scores >= 0.38))) if len(kw_col_ranks) else 0.0,
            float(np.sum(col_top15)),
            float(np.sum(1.0 / (60.0 + col_ranks))),
            float(np.mean(col_scores)),
            float(np.std(col_scores)),
            float(tab_scores[rewrite_i]),
            1.0 / float(tab_ranks[rewrite_i]),
            float(np.max(kw_tab_scores)) if len(kw_tab_scores) else 0.0,
            float(np.max(1.0 / kw_tab_ranks)) if len(kw_tab_ranks) else 0.0,
            float(np.sum(tab_top15)),
        ]
    return out, missing


def case_score_features(scores, case):
    ordered = np.sort(scores)[::-1]
    padded = np.pad(ordered[:20], (0, max(0, 20 - len(ordered[:20]))))
    eps = 1e-7
    entropy = -np.mean(scores * np.log(scores + eps) + (1.0 - scores) * np.log(1.0 - scores + eps))
    counts = [np.sum(scores >= threshold) for threshold in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40)]
    gaps = [padded[i] - padded[i + 1] for i in (0, 1, 2, 4, 9, 14)]
    return np.asarray(
        [
            len(scores),
            len(case["candidate_tables"]),
            case["base_columns_count"],
            case["base_tables_count"],
            case["question_token_count"],
            case["evidence_token_count"],
            float(np.sum(scores)),
            float(np.mean(scores)),
            float(np.std(scores)),
            float(entropy),
            *padded[:10],
            *counts,
            *gaps,
        ],
        dtype=np.float32,
    )


def worst_gold_rank(scores, case, cap):
    order = np.argsort(-scores, kind="stable")
    ranked = [case["candidates"][int(index)] for index in order]
    ranks = {pair: index + 1 for index, pair in enumerate(ranked)}
    reachable = case["gold_tables"] <= case["candidate_tables"] and case["gold_columns"] <= set(ranked)
    if not reachable:
        return min(cap, len(ranked))
    return min(cap, max((ranks[pair] for pair in case["gold_columns"]), default=1))


def build_corpus(
    *,
    base_path: str,
    gold_path: str,
    meta: Metadata,
    emb: dict,
    values: dict,
    static_columns: dict,
    static_tables: dict,
    query_cache_dir: str,
    tag: str,
    max_cases: int = 0,
):
    t0 = time.time()
    raw_rows = json.loads(Path(base_path).read_text(encoding="utf-8"))
    base, questions, rewrite_targets = {}, {}, {}
    for row in raw_rows:
        key = V1.row_key(row)
        tables, columns, scores, table_scores, sources = V1.parse_pool_row(row, keep_sources=True)
        base[key] = {
            "db_id": key[0],
            "case": row,
            "tabs": tables,
            "pcols": columns,
            "scores": scores,
            "table_scores": table_scores,
            "sources": sources,
        }
        questions[key] = (str(row.get("question") or ""), str(row.get("evidence") or ""))
        context = (row.get("table_column_map") or {}).get("reasoning_context") or {}
        rewrite = context.get("rewrite_result") or {}
        keywords = [
            str(value) for value in (rewrite.get("keywords") or []) if isinstance(value, str) and value
        ]

        rewritten = str(rewrite.get("rewritten_question") or row.get("question") or "").strip()
        rewrite_targets[key] = keywords + [rewritten]
    del raw_rows
    gc.collect()

    gold = {}
    for row in json.loads(Path(gold_path).read_text(encoding="utf-8")) if gold_path else []:
        schema_map = row.get("golden_schema_link") or {}
        gold[V1.row_key(row)] = (
            {norm(table) for table in schema_map if norm(table)},
            {
                (norm(table), norm(column))
                for table, columns in schema_map.items()
                for column in columns
            },
        )

    if gold_path is not None and set(base) != set(gold):
        raise ValueError("Training labels and candidates have different question IDs")
    keys = sorted(base)
    if max_cases:
        keys = keys[:max_cases]
    candidate_by_key = {key: sorted(case_candidates(base[key], meta)) for key in keys}
    total_rows = sum(len(candidate_by_key[key]) for key in keys)
    feature_matrix = np.zeros((total_rows, len(FEATURE_NAMES)), dtype=np.float32)
    labels = np.zeros(total_rows, dtype=np.uint8)
    case_weight = np.zeros(total_rows, dtype=np.float32)
    db_names = sorted({key[0] for key in keys})
    db_to_group = {db: index for index, db in enumerate(db_names)}
    groups = np.zeros(total_rows, dtype=np.int16)
    case_starts = np.zeros(len(keys) + 1, dtype=np.int32)
    cases = []
    trace_catalog = _prepare_trace_catalog(static_columns, static_tables)
    audit = Counter()

    print(
        f"[features:{tag}] cases={len(keys)} rows={total_rows} features={len(FEATURE_NAMES)}",
        flush=True,
    )
    cursor, current_db, query_cache = 0, None, {}
    for case_index, key in enumerate(keys):
        db, qid = key
        info = base[key]
        if db != current_db:
            cache_path = Path(query_cache_dir) / f"emb_cache_{db}.json"
            query_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            current_db = db
        candidates = candidate_by_key[key]
        base_tabs, base_cols = info["tabs"], info["pcols"]
        phase_scores, sources = info["scores"], info["sources"]
        gold_tables, gold_columns = gold.get(key, (set(), set()))
        candidate_tables = {table for table, _ in candidates}
        trace_by_pair, missing_trace = _seed_trace_features_prepared(
            rewrite_targets[key], candidates, trace_catalog[db], query_cache
        )
        audit["missing_trace_texts"] += missing_trace
        question, evidence = questions[key]
        q, ev = norm(question), norm(evidence)
        text_tokens = set(TOK.findall(q + " . " + ev)) - STOP
        literals = literals_of(question, evidence)
        qvec = emb.get(("q", db, qid))
        if qvec is None:
            audit["missing_query_vectors"] += 1
        phase_max = max(phase_scores.values(), default=1.0) or 1.0
        per_table_base_count = Counter(table for table, _ in base_cols)

        preliminary = []
        table_signals = {}
        for pair in candidates:
            table, column = pair
            description = meta.col_desc.get((db, table, column), "")
            column_tokens = (set(TOK.findall(column)) | set(TOK.findall(description))) - STOP
            lexical = len(column_tokens & text_tokens) / len(column_tokens) if column_tokens else 0.0
            value_set = values.get((db, table, column))
            value_blob = "\n".join(value_set) if value_set else ""
            value_hit = float(bool(value_blob and any(literal in value_blob for literal in literals)))
            desc_vector = emb.get((db, table, column))
            name_vector = emb.get(("n", db, table, column))
            if desc_vector is None:
                audit["missing_desc_vectors"] += 1
            if name_vector is None:
                audit["missing_name_vectors"] += 1
            emb_desc = (
                float(np.dot(qvec, desc_vector))
                if qvec is not None and desc_vector is not None
                else 0.0
            )
            emb_name = (
                float(np.dot(qvec, name_vector))
                if qvec is not None and name_vector is not None
                else 0.0
            )
            width = len(meta.tbl_cols.get(db, {}).get(table, set()))
            phase_norm = phase_scores.get(pair, 0.0) / phase_max
            base_features = [
                lexical,
                float(column in q),
                float(column in ev),
                float(table in q or table in ev),
                value_hit,
                float(value_set is not None and 0 < len(value_set) < 30),
                float(pair in meta.fk_set.get(db, set())),
                float(pair in meta.pk_set.get(db, set())),
                float(pair in base_cols),
                phase_norm,
                float(table in base_tabs),
                float(width),
                per_table_base_count[table] / max(1, width),
                emb_desc,
                emb_name,
            ]
            trace = trace_by_pair[pair]
            semantic = max(emb_desc, emb_name)
            trace_strength = max(trace[0], trace[3])
            preliminary.append(
                {
                    "pair": pair,
                    "base": base_features,
                    "trace": trace,
                    "semantic": semantic,
                    "trace_strength": trace_strength,
                    "lexical": lexical,
                    "phase": phase_norm,
                }
            )
            signal = table_signals.setdefault(table, {"emb": [], "lex": 0.0})
            signal["emb"].append(semantic)
            signal["lex"] = max(signal["lex"], lexical, value_hit)

        table_anchor_score = {}
        for table, signal in table_signals.items():
            ranked = sorted(signal["emb"], reverse=True)
            table_anchor_score[table] = (ranked[0] if ranked else 0.0) + 0.25 * signal["lex"]
        anchor_tables = [
            table
            for table, _ in sorted(table_anchor_score.items(), key=lambda row: (-row[1], row[0]))[:3]
        ]
        adjacency = meta.fk_adj.get(db, {})
        dist1 = V1.bfs_distances(adjacency, anchor_tables[:1])
        dist3 = V1.bfs_distances(adjacency, anchor_tables)
        anchor_distances = {anchor: V1.bfs_distances(adjacency, [anchor]) for anchor in anchor_tables}
        path_nodes = V1.shortest_path_nodes(
            adjacency,
            anchor_tables[0] if anchor_tables else "",
            anchor_tables[1] if len(anchor_tables) > 1 else "",
        )

        by_table = {}
        for item in preliminary:
            by_table.setdefault(item["pair"][0], []).append(item)
        within = {}
        for table, items in by_table.items():
            for feature in ("semantic", "trace_strength", "lexical", "phase"):
                ranks = _rank_features((item["pair"], item[feature]) for item in items)
                for pair, values_ in ranks.items():
                    within.setdefault(pair, {})[feature] = values_
        semantic_case = _rank_features((item["pair"], item["semantic"]) for item in preliminary)
        trace_case = _rank_features((item["pair"], item["trace_strength"]) for item in preliminary)
        top_semantic_table = (
            max(table_anchor_score, key=table_anchor_score.get) if table_anchor_score else ""
        )
        case_top_table_score = max(table_anchor_score.values(), default=0.0)

        for local_index, item in enumerate(preliminary):
            row_index = cursor + local_index
            pair = item["pair"]
            table = pair[0]
            tags = sources.get(pair, frozenset())
            table_embeddings = sorted(table_signals[table]["emb"], reverse=True)
            top2_mean = sum(table_embeddings[:2]) / max(1, len(table_embeddings[:2]))
            width = max(1, len(meta.tbl_cols.get(db, {}).get(table, set())))
            max_product = 0.0
            for anchor in anchor_tables:
                distance = anchor_distances[anchor].get(table, 5)
                max_product = max(
                    max_product,
                    table_anchor_score.get(anchor, 0.0) * (0.5**distance) / math.sqrt(width),
                )
            graph_features = [
                float(pair not in base_cols),
                float("seed_vector" in tags),
                float("ppr_neighbor" in tags),
                float(
                    bool(tags & {"evidence_seed", "evidence_inject", "name_backfill", "table_mention"})
                ),
                float("join_key_inject" in tags),
                float("table_first_seed" in tags),
                float("cross_val_downgraded" in tags),
                float(len(adjacency.get(table, set()))),
                table_embeddings[0] if table_embeddings else 0.0,
                top2_mean,
                table_signals[table]["lex"],
                float(dist1.get(table, 5)),
                float(dist3.get(table, 5)),
                float(bool(anchor_tables and table == anchor_tables[0])),
                float(table in path_nodes),
                max_product,
                1.0 / math.sqrt(width),
            ]
            table_items = by_table[table]
            table_count = len(table_items)
            base_count = per_table_base_count[table]
            wr = within[pair]
            competition_features = [
                float(table_count),
                float(base_count),
                float(table_count - base_count),
                base_count / max(1, table_count),
                wr["semantic"]["strength"],
                wr["trace_strength"]["strength"],
                wr["lexical"]["strength"],
                wr["phase"]["strength"],
                wr["semantic"]["margin_top"],
                wr["trace_strength"]["margin_top"],
                wr["semantic"]["gap_next"],
                wr["trace_strength"]["gap_next"],
                semantic_case[pair]["strength"],
                trace_case[pair]["strength"],
                float(table == top_semantic_table),
                table_anchor_score.get(table, 0.0) - case_top_table_score,
                float(len(tags)),
            ]
            feature_matrix[row_index] = (
                item["base"] + graph_features + item["trace"] + competition_features
            )
            labels[row_index] = int(pair in gold_columns)
            case_weight[row_index] = 1.0 / max(1, len(candidates))
            groups[row_index] = db_to_group[db]

        cursor += len(candidates)
        case_starts[case_index + 1] = cursor
        cases.append(
            {
                "key": key,
                "candidates": candidates,
                "candidate_tables": candidate_tables,
                "union_tables": candidate_tables,
                "gold_tables": gold_tables,
                "gold_columns": gold_columns,
                "base_columns_count": len(base_cols),
                "base_tables_count": len(base_tabs),
                "question_token_count": len(TOK.findall(q)),
                "evidence_token_count": len(TOK.findall(ev)),
            }
        )
        done = case_index + 1
        if done % 100 == 0 or done == len(keys):
            elapsed = time.time() - t0
            eta = elapsed / done * (len(keys) - done)
            print(
                f"[features:{tag}] {done}/{len(keys)} elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True
            )

    if any(
        audit[name]
        for name in (
            "missing_trace_texts",
            "missing_query_vectors",
            "missing_desc_vectors",
            "missing_name_vectors",
        )
    ):
        raise RuntimeError(f"Embedding/cache audit failed: {dict(audit)}")
    return {
        "keys": keys,
        "features": feature_matrix,
        "labels": labels,
        "case_weight": case_weight,
        "groups": groups,
        "db_names": db_names,
        "db_to_group": db_to_group,
        "case_starts": case_starts,
        "cases": cases,
        "feature_names": FEATURE_NAMES,
        "audit": dict(audit),
        "candidate_rows": total_rows,
    }
