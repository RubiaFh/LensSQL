from __future__ import annotations

import hashlib
from collections import deque

import numpy as np

from .metadata import norm

BASE_FEATURES = [
    "lexical_recall",
    "col_in_question",
    "col_in_evidence",
    "table_in_text",
    "value_hit",
    "low_cardinality",
    "is_fk",
    "is_pk",
    "in_base_pool",
    "phase_score_norm",
    "table_in_base_pool",
    "table_width",
    "base_table_coverage",
    "emb_name_desc",
    "emb_name",
]


TRACE_FEATURES = [
    "rewrite_col_similarity",
    "rewrite_col_reciprocal_rank",
    "rewrite_col_top15",
    "keyword_col_max_similarity",
    "keyword_col_best_reciprocal_rank",
    "keyword_col_top15_hits",
    "all_probe_col_top15_hits",
    "all_probe_col_rrf",
    "probe_col_similarity_mean",
    "probe_col_similarity_std",
    "rewrite_table_similarity",
    "rewrite_table_reciprocal_rank",
    "keyword_table_max_similarity",
    "keyword_table_best_reciprocal_rank",
    "all_probe_table_top15_hits",
]


def row_key(row):
    return norm(row.get("db_id")), str(row.get("question_id"))


def parse_pool_row(row, keep_sources=False):
    tables, columns, scores, table_scores = set(), set(), {}, {}
    for table in (row.get("table_column_map") or {}).get("schema_map") or []:
        t = norm(table.get("original_table_name") or table.get("table_name"))
        if not t:
            continue
        tables.add(t)
        ts = table.get("_phase_score")
        table_scores[t] = float(ts) if isinstance(ts, (int, float)) else 0.0
        for column in table.get("columns") or []:
            c = norm(column.get("original_column_name") or column.get("col"))
            if not c:
                continue
            pair = (t, c)
            columns.add(pair)
            score = column.get("_phase_score")
            scores[pair] = float(score) if isinstance(score, (int, float)) else 0.0
    sources = {}
    if keep_sources:
        bundle = (row.get("table_column_map") or {}).get("phase1_bundle") or {}
        for column in bundle.get("columns") or []:
            t = norm(column.get("table_original_name") or column.get("table_name"))
            c = norm(
                column.get("column_original_name") or column.get("original_name") or column.get("name")
            )
            if t and c:
                sources[(t, c)] = frozenset(column.get("source_types") or [])
    return tables, columns, scores, table_scores, sources


def normalize_vector(raw):
    arr = np.asarray(raw, dtype=np.float32)
    den = float(np.linalg.norm(arr))
    return arr / den if den > 1e-9 else arr


def md5_text(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def rank_matrix(similarities):
    if similarities.size == 0:
        return np.zeros_like(similarities, dtype=np.int16)
    order = np.argsort(-similarities, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int16)
    rank_values = np.arange(1, similarities.shape[1] + 1, dtype=np.int16)
    for row in range(similarities.shape[0]):
        ranks[row, order[row]] = rank_values
    return ranks


def bfs_distances(adjacency, starts, max_dist=4):
    dist = {s: 0 for s in starts}
    queue = deque(starts)
    while queue:
        cur = queue.popleft()
        if dist[cur] >= max_dist:
            continue
        for nxt in adjacency.get(cur, set()):
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return dist


def shortest_path_nodes(adjacency, start, target):
    if not start or not target or start == target:
        return {start} if start else set()
    parent = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in adjacency.get(cur, set()):
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt == target:
                out, node = {target}, target
                while parent[node] is not None:
                    node = parent[node]
                    out.add(node)
                return out
            queue.append(nxt)
    return set()
