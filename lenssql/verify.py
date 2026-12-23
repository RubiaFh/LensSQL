from __future__ import annotations

import json
import re
import sqlite3
import time
from copy import deepcopy
from pathlib import Path

import sqlglot
from sqlglot import exp
from tokenizers import Tokenizer

from .execution import connect, resolve_db
from .prompts import (
    _fmt_ident,
    baseline_messages,
    build_additional_schema_blocks,
    enforce_candidate_boundary,
    insert_before_hint_or_question,
)
from .values import parse_candidate_cols_from_prompt


def has_hallucinated_dquote_col(sql: str, preview: list, db_schema: dict) -> tuple[bool, list[str]]:

    if not sql or '"' not in sql:
        return False, []

    tokens = []
    for m in re.finditer(r'"([^"\n]{1,80})"', sql):
        prefix = sql[: m.start()].rstrip()
        if re.search(r"\bAS$", prefix, re.I):
            continue
        tokens.append(m.group(1))
    if not tokens:
        return False, []

    t_names = db_schema["table_names_original"]

    ref_tids = {
        tid
        for tid, tname in enumerate(t_names)
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(tname)}(?![A-Za-z0-9_])", sql, re.I)
    }
    if not ref_tids:
        ref_tids = set(range(len(t_names)))

    valid_cols = set()
    for tid, cname in db_schema["column_names_original"]:
        if tid in ref_tids:
            valid_cols.add(cname.lower())
    valid_tbls = {t_names[tid].lower() for tid in ref_tids}
    prev_strs = {str(cell) for row in (preview or []) for cell in row if cell is not None}

    flagged = []
    for tok in tokens:
        tl = tok.lower()
        if tl not in valid_cols and tl not in valid_tbls and tok in prev_strs:
            flagged.append(tok)
    return bool(flagged), flagged


_JOIN_ALIAS_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?"
    r"(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?",
    re.I,
)


_ON_EQ_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*[`\"\[]?([A-Za-z0-9_ ()/%-]+?)[`\"\]]?\s*=\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*[`\"\[]?([A-Za-z0-9_ ()/%-]+?)[`\"\]]?",
    re.I,
)


_SQL_KEYWORDS = frozenset(
    {
        "ON",
        "WHERE",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "CROSS",
        "GROUP",
        "ORDER",
        "HAVING",
        "LIMIT",
        "UNION",
        "EXCEPT",
        "INTERSECT",
        "AS",
        "SET",
        "USING",
        "AND",
        "OR",
    }
)


class DBProbeSession:
    def __init__(self, db_root: Path, schemas_by_db: dict[str, dict]) -> None:
        self.db_root = db_root
        self.schemas = schemas_by_db
        self._conns: dict[str, sqlite3.Connection] = {}
        self._paths: dict[str, Path] = {}
        self._col_lookup: dict[str, dict[tuple[str, str], tuple[str, str]]] = {}
        self._tbl_lookup: dict[str, dict[str, str]] = {}
        self._fanout_cache: dict[tuple[str, str, str], tuple[int, int, float]] = {}

        for db_id, sch in schemas_by_db.items():
            t_names = sch["table_names_original"]
            self._tbl_lookup[db_id] = {t.lower(): t for t in t_names}
            cl = {}
            for tid, cname in sch["column_names_original"]:
                if tid < 0:
                    continue
                t = t_names[tid]
                cl[(t.lower(), cname.lower())] = (t, cname)
            self._col_lookup[db_id] = cl

    def _conn(self, db_id: str) -> sqlite3.Connection:
        c = self._conns.get(db_id)
        if c is None:
            p = Path(resolve_db(self.db_root, db_id)).resolve()
            self._paths[db_id] = p
            c = connect(p)

            self._conns[db_id] = c
        return c

    def close(self) -> None:
        for c in self._conns.values():
            try:
                c.close()
            except Exception:
                pass
        self._conns.clear()

    def exec_query(self, db_id: str, sql: str, timeout: float = 5.0) -> dict:
        if not sql or not sql.strip():
            return {
                "ok": False,
                "nrows": 0,
                "distinct_rows": 0,
                "fset": frozenset(),
                "cols": [],
                "preview": [],
            }
        conn = self._conn(db_id)
        t0 = time.monotonic()
        conn.set_progress_handler(lambda: int(time.monotonic() - t0 >= timeout), 20000)
        try:
            cur = conn.execute(sql)
            cols = [d[0] for d in (cur.description or ())]
            rows = cur.fetchall()
            fset = frozenset(rows)
            preview = [list(r) for r in rows[:5]]
            return {
                "ok": True,
                "nrows": len(rows),
                "distinct_rows": len(fset),
                "fset": fset,
                "cols": cols,
                "preview": preview,
            }
        except Exception:
            return {
                "ok": False,
                "nrows": -1,
                "distinct_rows": 0,
                "fset": frozenset(),
                "cols": [],
                "preview": [],
            }
        finally:
            conn.set_progress_handler(None, 0)

    def get_col_fanout(self, db_id: str, tbl_name: str, col_name: str) -> tuple[int, int, float] | None:
        cl = self._col_lookup.get(db_id, {})
        canon = cl.get((tbl_name.lower(), col_name.lower()))
        if canon is None:
            return None
        real_t, real_c = canon
        ck = (db_id, real_t.lower(), real_c.lower())
        if ck in self._fanout_cache:
            return self._fanout_cache[ck]

        conn = self._conn(db_id)
        qt = f'"{real_t.replace(chr(34), chr(34) * 2)}"'
        qc = f'"{real_c.replace(chr(34), chr(34) * 2)}"'
        t0 = time.monotonic()
        conn.set_progress_handler(lambda: int(time.monotonic() - t0 >= 5.0), 50000)
        try:
            tot, dist = conn.execute(
                f"SELECT COUNT({qc}), COUNT(DISTINCT {qc}) FROM {qt} WHERE {qc} IS NOT NULL"
            ).fetchone()
            tot = int(tot or 0)
            dist = int(dist or 0)
            fanout = round(tot / dist, 2) if dist > 0 else 1.0
            res = (tot, dist, fanout)
        except Exception:
            res = (0, 0, 1.0)
        finally:
            conn.set_progress_handler(None, 0)
        self._fanout_cache[ck] = res
        return res

    def analyze_joins(self, db_id: str, sql: str) -> list[str]:
        if not sql or "JOIN" not in sql.upper():
            return []
        tbl_lookup = self._tbl_lookup.get(db_id, {})
        alias_map: dict[str, str] = {}
        for t_raw, al_raw in _JOIN_ALIAS_RE.findall(sql):
            if t_raw.lower() in tbl_lookup:
                real_t = tbl_lookup[t_raw.lower()]
                alias_map[t_raw.lower()] = real_t
                if al_raw and al_raw.upper() not in _SQL_KEYWORDS:
                    alias_map[al_raw.lower()] = real_t

        notes = []
        seen = set()
        for l_ref, l_col, r_ref, r_col in _ON_EQ_RE.findall(sql):
            tl = alias_map.get(l_ref.lower()) or tbl_lookup.get(l_ref.lower())
            tr = alias_map.get(r_ref.lower()) or tbl_lookup.get(r_ref.lower())
            if not tl or not tr:
                continue
            fl = self.get_col_fanout(db_id, tl, l_col.strip())
            fr = self.get_col_fanout(db_id, tr, r_col.strip())
            key = (tl, l_col.strip(), tr, r_col.strip())
            if key in seen:
                continue
            seen.add(key)
            if fl and fr:
                if fl[2] > 1.05 or fr[2] > 1.05:
                    non_uniq = []
                    if fl[2] > 1.05:
                        non_uniq.append(f"{tl}.{l_col.strip()} ({fl[2]:.2f} rows/key)")
                    if fr[2] > 1.05:
                        non_uniq.append(f"{tr}.{r_col.strip()} ({fr[2]:.2f} rows/key)")
                    notes.append(f"1-to-many JOIN risk: non-unique {', '.join(non_uniq)}")
                else:
                    notes.append(f"1-to-1 JOIN: {tl}.{l_col.strip()} = {tr}.{r_col.strip()}")
        return notes[:4]

    def _sql_flags(self, sql: str) -> set[str]:
        u = " ".join(sql.split()).upper()
        flags = set()
        if "DISTINCT" in u:
            flags.add("DISTINCT")
        if re.search(r"COUNT\s*\(\s*DISTINCT\b", u):
            flags.add("COUNT(DISTINCT)")
        if "GROUP BY" in u:
            flags.add("GROUP BY")
        if "HAVING" in u:
            flags.add("HAVING")
        if "ORDER BY" in u:
            flags.add("ORDER BY")
        if "LIMIT" in u:
            flags.add("LIMIT")
        if "IS NOT NULL" in u or "IS NULL" in u:
            flags.add("NULL filter")
        if "CAST(" in u or "* 1.0" in u or "* 100.0" in u:
            flags.add("float/CAST")
        if "JOIN" in u:
            flags.add("JOIN")
        return flags

    def probe_pair(
        self,
        db_id: str,
        cand_a: dict,
        cand_b: dict,
    ) -> tuple[str, dict, dict]:

        sql_a = " ".join(str(cand_a["rep_sql"]).strip().split())
        sql_b = " ".join(str(cand_b["rep_sql"]).strip().split())
        ex_a = self.exec_query(db_id, sql_a)
        ex_b = self.exec_query(db_id, sql_b)

        nrows_a = ex_a["nrows"] if ex_a["ok"] else int(cand_a["nrows"])
        dist_a = ex_a["distinct_rows"] if ex_a["ok"] else nrows_a
        nrows_b = ex_b["nrows"] if ex_b["ok"] else int(cand_b["nrows"])
        dist_b = ex_b["distinct_rows"] if ex_b["ok"] else nrows_b
        cols_a = ex_a["cols"] if ex_a["ok"] else (cand_a.get("cols") or [])
        cols_b = ex_b["cols"] if ex_b["ok"] else (cand_b.get("cols") or [])
        prev_a = ex_a["preview"] if ex_a["ok"] else (cand_a.get("preview") or [])
        prev_b = ex_b["preview"] if ex_b["ok"] else (cand_b.get("preview") or [])

        if ex_a["ok"] and ex_b["ok"]:
            fa, fb = ex_a["fset"], ex_b["fset"]
            inter = len(fa & fb)
            if fa == fb:
                rel = "A == B (same set)"
            elif fa < fb:
                rel = f"A is STRICT SUBSET of B ({len(fa)}/{len(fb)} rows)"
            elif fb < fa:
                rel = f"B is STRICT SUBSET of A ({len(fb)}/{len(fa)} rows)"
            else:
                rel = f"overlap={inter}/{max(len(fa), len(fb))} distinct rows"
        else:
            rel = "unavailable"

        flags_a = self._sql_flags(sql_a)
        flags_b = self._sql_flags(sql_b)
        only_a = sorted(flags_a - flags_b)
        only_b = sorted(flags_b - flags_a)
        diff_parts = []
        if only_a:
            diff_parts.append(f"only in A: {', '.join(only_a)}")
        if only_b:
            diff_parts.append(f"only in B: {', '.join(only_b)}")
        clause_line = "; ".join(diff_parts) if diff_parts else "similar structural clauses"

        joins_a = self.analyze_joins(db_id, sql_a)
        joins_b = self.analyze_joins(db_id, sql_b)

        dq_a, dq_toks_a = has_hallucinated_dquote_col(sql_a, prev_a, self.schemas[db_id])
        dq_b, dq_toks_b = has_hallucinated_dquote_col(sql_b, prev_b, self.schemas[db_id])

        lines = [
            "[Quick Diff & DB Diagnostics]",
            f"- Output columns: A has {len(cols_a)} col(s), B has {len(cols_b)} col(s)",
            f"- Execution rows: A={nrows_a} ({dist_a} distinct), B={nrows_b} ({dist_b} distinct); set_relation: {rel}",
            f"- SQL clause diffs: {clause_line}",
        ]
        if joins_a:
            lines.append(f"- A JOIN diagnostics: {'; '.join(joins_a)}")
        if joins_b:
            lines.append(f"- B JOIN diagnostics: {'; '.join(joins_b)}")
        if dq_a:
            lines.append(
                f"- WARNING Candidate A: double-quoted {dq_toks_a} is NOT a column in referenced tables and evaluated as a string literal!"
            )
        if dq_b:
            lines.append(
                f"- WARNING Candidate B: double-quoted {dq_toks_b} is NOT a column in referenced tables and evaluated as a string literal!"
            )

        meta_a = {
            **cand_a,
            "nrows": nrows_a,
            "distinct_rows": dist_a,
            "cols": cols_a,
            "preview": prev_a,
        }
        meta_b = {
            **cand_b,
            "nrows": nrows_b,
            "distinct_rows": dist_b,
            "cols": cols_b,
            "preview": prev_b,
        }
        return "\n".join(lines), meta_a, meta_b


_FORBIDDEN_SUBSTRINGS = (
    "YOUR_SQL_QUERY_HERE",
    "Return ONLY the JSON",
    "Return ONLY the SQL",
    "[Schema Focus]",
    "[Candidate Column IDs]",
    "Response must be in JSON format",
)


def extract_clean_context(raw_user_message: str) -> str:

    text = raw_user_message.split("\n\n[Candidate Column IDs]\n")[0]
    text = re.sub(
        r"\s*Response must be in JSON format:\s*\{[\s\S]*?\}\s*",
        "\n",
        text,
    )
    text = text.replace(
        "Generate a SQLite query to answer this question. Return ONLY the JSON object.",
        "",
    )
    text = text.replace(
        "Generate a SQLite query to answer this question. Return ONLY the SQL query.",
        "",
    )
    text = text.strip()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in text:
            raise ValueError(f"inherited instruction leaked into selector context: {bad}")
    if "[Question]" not in text:
        raise ValueError("selector context missing [Question] block")
    return text


def _truncate_cell(val, max_len: int = 48):
    if val is None:
        return None
    s = str(val)
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return val


def format_execution_block(label: str, cluster: dict) -> str:
    sql = " ".join(str(cluster["rep_sql"]).strip().split())
    nrows = int(cluster["nrows"])
    cols = cluster.get("cols") or []
    preview = cluster.get("preview") or []

    has_null = any(cell is None for row in preview for cell in row)
    flat_vals = [cell for row in preview for cell in row]
    all_zero = bool(flat_vals) and all(
        (isinstance(v, (int, float)) and v == 0) or str(v).strip() in ("0", "0.0") for v in flat_vals
    )

    clean_preview = [[_truncate_cell(c) for c in row[:8]] for row in preview[:5]]
    preview_lines = (
        "\n".join(
            f"  Row {i + 1}: {json.dumps(r, ensure_ascii=False)}" for i, r in enumerate(clean_preview)
        )
        if clean_preview
        else "  (0 rows)"
    )
    return (
        f"[Candidate {label}]\n"
        f"SQL: {sql}\n"
        f"Execution: {nrows} row(s), columns={json.dumps(cols[:12], ensure_ascii=False)}, "
        f"has_null={'yes' if has_null else 'no'}, all_zero={'yes' if all_zero else 'no'}\n"
        f"Sample rows (up to 5):\n"
        f"{preview_lines}"
    )


def render_qwen_prompt_prefix(messages: list[dict]) -> str:

    return (
        f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
        f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


SELECTOR_V2_VERSION = "route3_exec_selector_v2_20261201_v1"


SYSTEM_PROMPT_V2 = (
    "You are an expert SQLite Text-to-SQL verifier. "
    "You are given a database schema, matched cell values, optional hints, a natural-language question, "
    "and two candidate SQLite queries (Candidate A and Candidate B) together with their real "
    "read-only SQLite execution outputs and objective diff/database statistics. "
    "Carefully verify column bindings, join keys, filter values, aggregation/deduplication granularity, "
    "NULL/zero/division edge cases, and whether the returned columns and rows accurately answer the question. "
    "Reply with ONLY a single letter: A or B."
)


def _sql_flags(sql: str) -> set[str]:
    u = " ".join(sql.split()).upper()
    flags = set()
    if "DISTINCT" in u:
        flags.add("DISTINCT")
    if re.search(r"COUNT\s*\(\s*DISTINCT\b", u):
        flags.add("COUNT(DISTINCT)")
    if "GROUP BY" in u:
        flags.add("GROUP BY")
    if "HAVING" in u:
        flags.add("HAVING")
    if "ORDER BY" in u:
        flags.add("ORDER BY")
    if "LIMIT" in u:
        flags.add("LIMIT")
    if "IS NOT NULL" in u or "IS NULL" in u:
        flags.add("NULL filter")
    if "CAST(" in u or "* 1.0" in u or "* 100.0" in u:
        flags.add("float/CAST")
    if "JOIN" in u:
        flags.add("JOIN")
    return flags


def neutral_join_fanouts(probe, db_id: str, sql: str) -> list[str]:

    if not sql or "JOIN" not in sql.upper():
        return []
    tbl_lookup = probe._tbl_lookup.get(db_id, {})
    alias_map: dict[str, str] = {}
    for t_raw, al_raw in _JOIN_ALIAS_RE.findall(sql):
        if t_raw.lower() in tbl_lookup:
            real_t = tbl_lookup[t_raw.lower()]
            alias_map[t_raw.lower()] = real_t
            if al_raw and al_raw.upper() not in _SQL_KEYWORDS:
                alias_map[al_raw.lower()] = real_t

    notes = []
    seen = set()
    for l_ref, l_col, r_ref, r_col in _ON_EQ_RE.findall(sql):
        tl = alias_map.get(l_ref.lower()) or tbl_lookup.get(l_ref.lower())
        tr = alias_map.get(r_ref.lower()) or tbl_lookup.get(r_ref.lower())
        if not tl or not tr:
            continue
        fl = probe.get_col_fanout(db_id, tl, l_col.strip())
        fr = probe.get_col_fanout(db_id, tr, r_col.strip())
        key = (tl, l_col.strip(), tr, r_col.strip())
        if key in seen:
            continue
        seen.add(key)
        if fl and fr:
            parts = []
            parts.append(f"{tl}.{l_col.strip()}={fl[2]:.2f} rows/key")
            parts.append(f"{tr}.{r_col.strip()}={fr[2]:.2f} rows/key")
            notes.append(", ".join(parts))
    return notes[:3]


def format_neutral_pair_context(
    probe,
    db_id: str,
    db_schema: dict,
    cand_a: dict,
    cand_b: dict,
    exec_cache: dict | None = None,
) -> tuple[str, dict, dict]:

    sql_a = " ".join(str(cand_a["rep_sql"]).strip().split())
    sql_b = " ".join(str(cand_b["rep_sql"]).strip().split())

    def get_ex(sql: str, fallback_c: dict) -> dict:
        ck = (db_id, sql)
        if exec_cache is not None and ck in exec_cache:
            return exec_cache[ck]
        res = probe.exec_query(db_id, sql)
        if not res["ok"]:
            res = {
                "ok": False,
                "nrows": int(fallback_c["nrows"]),
                "distinct_rows": int(fallback_c.get("distinct_rows", fallback_c["nrows"])),
                "fset": frozenset(),
                "cols": fallback_c.get("cols") or [],
                "preview": fallback_c.get("preview") or [],
            }
        if exec_cache is not None:
            exec_cache[ck] = res
        return res

    ex_a = get_ex(sql_a, cand_a)
    ex_b = get_ex(sql_b, cand_b)

    nrows_a, dist_a = ex_a["nrows"], ex_a["distinct_rows"]
    nrows_b, dist_b = ex_b["nrows"], ex_b["distinct_rows"]
    cols_a, cols_b = ex_a["cols"], ex_b["cols"]
    prev_a, prev_b = ex_a["preview"], ex_b["preview"]

    if ex_a["ok"] and ex_b["ok"]:
        fa, fb = ex_a["fset"], ex_b["fset"]
        inter = len(fa & fb)
        if fa == fb:
            rel = "A == B"
        elif fa < fb:
            rel = f"A strict subset of B ({len(fa)}/{len(fb)})"
        elif fb < fa:
            rel = f"B strict subset of A ({len(fb)}/{len(fa)})"
        else:
            rel = f"overlap={inter}/{max(len(fa), len(fb))}"
    else:
        rel = "unavailable"

    fa_flags = _sql_flags(sql_a)
    fb_flags = _sql_flags(sql_b)
    only_a = sorted(fa_flags - fb_flags)
    only_b = sorted(fb_flags - fa_flags)
    diff_parts = []
    if only_a:
        diff_parts.append(f"only in A: {', '.join(only_a)}")
    if only_b:
        diff_parts.append(f"only in B: {', '.join(only_b)}")
    clause_line = "; ".join(diff_parts) if diff_parts else "similar structural clauses"

    joins_a = neutral_join_fanouts(probe, db_id, sql_a)
    joins_b = neutral_join_fanouts(probe, db_id, sql_b)
    dq_a, dq_toks_a = has_hallucinated_dquote_col(sql_a, prev_a, db_schema)
    dq_b, dq_toks_b = has_hallucinated_dquote_col(sql_b, prev_b, db_schema)

    lines = [
        "[Quick Diff & DB Facts]",
        f"- Output columns: A={len(cols_a)}, B={len(cols_b)}",
        f"- Execution rows: A={nrows_a} ({dist_a} distinct), B={nrows_b} ({dist_b} distinct); set_relation: {rel}",
        f"- SQL clause diffs: {clause_line}",
    ]
    if joins_a:
        lines.append(f"- JOIN key fanout (A): {'; '.join(joins_a)}")
    if joins_b:
        lines.append(f"- JOIN key fanout (B): {'; '.join(joins_b)}")
    if dq_a:
        lines.append(f"- Non-column double-quoted literal in A: {dq_toks_a}")
    if dq_b:
        lines.append(f"- Non-column double-quoted literal in B: {dq_toks_b}")

    ma = {**cand_a, "nrows": nrows_a, "distinct_rows": dist_a, "cols": cols_a, "preview": prev_a}
    mb = {**cand_b, "nrows": nrows_b, "distinct_rows": dist_b, "cols": cols_b, "preview": prev_b}
    return "\n".join(lines), ma, mb


def build_v2_messages(clean_full_ctx: str, cand_a: dict, cand_b: dict, facts_block: str) -> list[dict]:
    blk_a = format_execution_block("A", cand_a) + f"\nDistinct rows: {cand_a['distinct_rows']}"
    blk_b = format_execution_block("B", cand_b) + f"\nDistinct rows: {cand_b['distinct_rows']}"
    user = (
        f"{clean_full_ctx}\n\n"
        f"{blk_a}\n\n"
        f"{blk_b}\n\n"
        f"{facts_block}\n\n"
        "Which candidate SQLite query better answers the question? Reply with ONLY A or B."
    )
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in user or bad in SYSTEM_PROMPT_V2:
            raise ValueError(f"forbidden inherited string found in Selector v2: {bad}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
        {"role": "user", "content": user},
    ]


SELECTOR_V4A_VERSION = "route3_exec_selector_v4a_20261204_v1"


def _extract_ast_parts(sql: str) -> dict[str, set[str]]:
    parts: dict[str, set[str]] = {
        "tables": set(),
        "columns": set(),
        "aggs": set(),
        "literals": set(),
    }
    if not sql or not sql.strip():
        return parts
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return parts

    cte_names = {cte.alias.casefold() for cte in tree.find_all(exp.CTE) if cte.alias}
    for tbl in tree.find_all(exp.Table):
        if tbl.name:
            tn = tbl.name.strip('`" ').casefold()
            if tn and tn not in cte_names:
                parts["tables"].add(tn)
    for col in tree.find_all(exp.Column):
        if col.name and col.name != "*":
            parts["columns"].add(col.name.strip('`" ').casefold())
    for agg in tree.find_all(exp.AggFunc):
        parts["aggs"].add(type(agg).__name__.upper())
    for lit in tree.find_all(exp.Literal):
        if lit.is_string:
            val = str(lit.this)

            if val and not val.startswith("%"):
                parts["literals"].add(val)
    return parts


def compute_ast_diff_lines(sql_a: str, sql_b: str) -> list[str]:

    pa = _extract_ast_parts(sql_a)
    pb = _extract_ast_parts(sql_b)
    lines: list[str] = []

    def emit_diff(label: str, key: str, cap: int | None = None) -> None:
        only_a = sorted(pa[key] - pb[key])
        only_b = sorted(pb[key] - pa[key])
        if not only_a and not only_b:
            return
        if cap is not None:
            if len(only_a) > cap:
                only_a = only_a[:cap] + [f"+{len(pa[key] - pb[key]) - cap} more"]
            if len(only_b) > cap:
                only_b = only_b[:cap] + [f"+{len(pb[key] - pa[key]) - cap} more"]
        segs = []
        if only_a:
            segs.append(f"only in A: {', '.join(only_a)}")
        if only_b:
            segs.append(f"only in B: {', '.join(only_b)}")
        lines.append(f"- {label}: {'; '.join(segs)}")

    emit_diff("Tables diff", "tables", cap=None)
    emit_diff("Columns diff", "columns", cap=8)
    emit_diff("Aggs diff", "aggs", cap=None)
    emit_diff("String literals diff", "literals", cap=6)
    return lines


def format_v4a_pair_context(
    probe,
    db_id: str,
    db_schema: dict,
    cand_a: dict,
    cand_b: dict,
    exec_cache: dict | None = None,
) -> tuple[str, dict, dict]:

    facts, ma, mb = format_neutral_pair_context(
        probe, db_id, db_schema, cand_a, cand_b, exec_cache=exec_cache
    )
    ast_lines = compute_ast_diff_lines(cand_a["rep_sql"], cand_b["rep_sql"])
    if ast_lines:
        facts = facts + "\n" + "\n".join(ast_lines)
    return facts, ma, mb


def build_v4a_messages(clean_full_ctx: str, cand_a: dict, cand_b: dict, facts_block: str) -> list[dict]:
    msgs = build_v2_messages(clean_full_ctx, cand_a, cand_b, facts_block)
    user_txt = msgs[1]["content"]
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in user_txt or bad in SYSTEM_PROMPT_V2:
            raise ValueError(f"forbidden inherited string found in Selector v4a: {bad}")
    return msgs


MAX_LENGTH = 6144


def _focused_additional_cols_block(
    db_schema: dict, existing_user_text: str, sql_a: str, sql_b: str
) -> str:

    present_low = {
        (t.lower(), c.lower()) for (t, c) in parse_candidate_cols_from_prompt(existing_user_text)
    }
    pa = _extract_ast_parts(sql_a)
    pb = _extract_ast_parts(sql_b)
    ref_cols = pa["columns"] | pb["columns"]
    ref_tbls = pa["tables"] | pb["tables"]

    t_names = db_schema["table_names_original"]
    col_names = db_schema["column_names_original"]
    col_types = db_schema["column_types"]
    pks = set()
    for pk in db_schema.get("primary_keys", []):
        if isinstance(pk, list):
            pks.update(pk)
        else:
            pks.add(pk)
    fks = {c for pair in db_schema.get("foreign_keys", []) for c in pair}

    missing_by_tbl: dict[str, list[str]] = {}
    for idx, (tid, cname) in enumerate(col_names):
        if tid < 0:
            continue
        tname = t_names[tid]
        if (tname.lower(), cname.lower()) in present_low:
            continue
        keep = (cname.lower() in ref_cols) or (tname.lower() in ref_tbls and (idx in pks or idx in fks))
        if keep:
            ctype = str(col_types[idx]).upper()
            pk_tag = " PK" if idx in pks else ""
            missing_by_tbl.setdefault(tname, []).append(f"{_fmt_ident(cname)}:{ctype}{pk_tag}")
    if not missing_by_tbl:
        return ""
    lines = ["[Additional Columns in Full Schema]"]
    for tname in t_names:
        cols = missing_by_tbl.get(tname)
        if cols:
            lines.append(f"- {_fmt_ident(tname)}: {', '.join(cols)}")
    return "\n".join(lines)


def encode_v4a_pair(
    tok: Tokenizer,
    probe: DBProbeSession,
    db_id: str,
    db_schema: dict,
    clean_ctx: str,
    add_cols: str,
    add_fks: str,
    vblock: str,
    cand_a: dict,
    cand_b: dict,
    exec_cache: dict,
) -> list[int] | None:
    facts, ma, mb = format_v4a_pair_context(
        probe, db_id, db_schema, cand_a, cand_b, exec_cache=exec_cache
    )
    full_ctx = insert_before_hint_or_question(clean_ctx, [add_cols, add_fks, vblock])
    ids = tok.encode(
        render_qwen_prompt_prefix(build_v4a_messages(full_ctx, ma, mb, facts)),
        add_special_tokens=False,
    ).ids
    if len(ids) > MAX_LENGTH and add_cols:
        focused_cols = _focused_additional_cols_block(
            db_schema, clean_ctx, cand_a["rep_sql"], cand_b["rep_sql"]
        )
        ctx_focused = insert_before_hint_or_question(clean_ctx, [focused_cols, add_fks, vblock])
        ids = tok.encode(
            render_qwen_prompt_prefix(build_v4a_messages(ctx_focused, ma, mb, facts)),
            add_special_tokens=False,
        ).ids
    if len(ids) > MAX_LENGTH and add_cols:
        ctx_no_cols = insert_before_hint_or_question(clean_ctx, [add_fks, vblock])
        ids = tok.encode(
            render_qwen_prompt_prefix(build_v4a_messages(ctx_no_cols, ma, mb, facts)),
            add_special_tokens=False,
        ).ids
    if len(ids) > MAX_LENGTH:
        return None
    return ids


PRIMARY_KEY_EXAMPLE_LIMIT = 2


def _build_schema_index(db_schema: dict) -> dict:
    t_names = db_schema["table_names_original"]
    col_names = db_schema["column_names_original"]
    tbl_by_l = {t.lower(): t for t in t_names}
    cols_by_tbl_l: dict[str, dict[str, str]] = {t.lower(): {} for t in t_names}
    tbls_by_col_l: dict[str, list[str]] = {}
    pks_by_tbl_l: dict[str, set[str]] = {t.lower(): set() for t in t_names}
    fks_by_tbl_l: dict[str, set[tuple[str, str]]] = {t.lower(): set() for t in t_names}

    for idx, (tid, cname) in enumerate(col_names):
        if tid < 0:
            continue
        tn_l = t_names[tid].lower()
        cn_l = cname.lower()
        cols_by_tbl_l[tn_l][cn_l] = cname
        tbls_by_col_l.setdefault(cn_l, []).append(tn_l)

    for pk in db_schema.get("primary_keys", []):
        pk_ids = pk if isinstance(pk, list) else [pk]
        for cid in pk_ids:
            if 0 <= cid < len(col_names):
                tid, cname = col_names[cid]
                if tid >= 0:
                    pks_by_tbl_l[t_names[tid].lower()].add(cname.lower())

    for c1, c2 in db_schema.get("foreign_keys", []):
        if 0 <= c1 < len(col_names) and 0 <= c2 < len(col_names):
            t1, n1 = col_names[c1]
            t2, n2 = col_names[c2]
            if t1 >= 0 and t2 >= 0:
                tl1, cl1 = t_names[t1].lower(), n1.lower()
                tl2, cl2 = t_names[t2].lower(), n2.lower()
                fks_by_tbl_l[tl1].add((tl1, cl1))
                fks_by_tbl_l[tl1].add((tl2, cl2))
                fks_by_tbl_l[tl2].add((tl1, cl1))
                fks_by_tbl_l[tl2].add((tl2, cl2))

    return {
        "tbl_by_l": tbl_by_l,
        "cols_by_tbl_l": cols_by_tbl_l,
        "tbls_by_col_l": tbls_by_col_l,
        "pks_by_tbl_l": pks_by_tbl_l,
        "fks_by_tbl_l": fks_by_tbl_l,
    }


def _resolve_sql_refs(sql: str, sidx: dict) -> tuple[set[str], set[tuple[str, str]]]:

    ref_tbls: set[str] = set()
    ref_cols: set[tuple[str, str]] = set()
    if not sql or not sql.strip():
        return ref_tbls, ref_cols

    tbl_by_l = sidx["tbl_by_l"]
    cols_by_tbl_l = sidx["cols_by_tbl_l"]
    tbls_by_col_l = sidx["tbls_by_col_l"]

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        cte_names = {cte.alias.casefold() for cte in tree.find_all(exp.CTE) if cte.alias}
        alias_to_tbl: dict[str, str] = {}
        for tbl in tree.find_all(exp.Table):
            if not tbl.name:
                continue
            tn_l = tbl.name.strip('`"[] ').lower()
            if tn_l in tbl_by_l and tn_l not in cte_names:
                ref_tbls.add(tn_l)
                alias_to_tbl[tn_l] = tn_l
                if tbl.alias:
                    alias_to_tbl[tbl.alias.strip('`"[] ').lower()] = tn_l

        for col in tree.find_all(exp.Column):
            if not col.name or col.name == "*":
                continue
            cn_l = col.name.strip('`"[] ').lower()
            tref = (col.table or "").strip('`"[] ').lower()
            if tref and tref in alias_to_tbl:
                tl = alias_to_tbl[tref]
                if cn_l in cols_by_tbl_l[tl]:
                    ref_cols.add((tl, cn_l))
                    continue

            matched = False
            for tl in ref_tbls:
                if cn_l in cols_by_tbl_l[tl]:
                    ref_cols.add((tl, cn_l))
                    matched = True
            if not matched:
                for tl in tbls_by_col_l.get(cn_l, []):
                    ref_cols.add((tl, cn_l))
                    ref_tbls.add(tl)
        return ref_tbls, ref_cols
    except Exception:
        pass

    low = sql.lower()
    for tl in tbl_by_l:
        if re.search(rf"\b{re.escape(tl)}\b", low):
            ref_tbls.add(tl)
    search_tbls = ref_tbls if ref_tbls else set(tbl_by_l.keys())
    for tl in search_tbls:
        for cn_l in cols_by_tbl_l[tl]:
            if cn_l in low:
                ref_cols.add((tl, cn_l))
    return ref_tbls, ref_cols


def extract_pair_anchors(
    db_schema: dict,
    sidx: dict,
    sql_a: str,
    sql_b: str,
    mv2_matches: list[dict] | None,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str]]]:

    ta, ca = _resolve_sql_refs(sql_a, sidx)
    tb, cb = _resolve_sql_refs(sql_b, sidx)
    ref_tbls = ta | tb
    anchor_cols: set[tuple[str, str]] = set(ca | cb)

    for tl in list(ref_tbls):
        for pk_c in sidx["pks_by_tbl_l"].get(tl, ()):
            anchor_cols.add((tl, pk_c))
        for ftl, fcl in sidx["fks_by_tbl_l"].get(tl, ()):
            if ftl in ref_tbls:
                anchor_cols.add((ftl, fcl))

    cols_by_tbl_l = sidx["cols_by_tbl_l"]
    mv_added = 0
    for m in mv2_matches or []:
        t_raw = str(m.get("tbl") or m.get("table") or "").strip().lower()
        c_raw = str(m.get("col") or m.get("column") or "").strip().lower()
        if t_raw in cols_by_tbl_l and c_raw in cols_by_tbl_l[t_raw]:
            if (t_raw, c_raw) not in anchor_cols:
                anchor_cols.add((t_raw, c_raw))
                mv_added += 1
                if mv_added >= 4:
                    break

    if not anchor_cols:
        for tl in sorted(sidx["tbl_by_l"].keys()):
            for cl in sorted(cols_by_tbl_l[tl].keys())[:4]:
                anchor_cols.add((tl, cl))
            break

    only_a = ca - cb
    only_b = cb - ca
    return anchor_cols, only_a, only_b


def build_pasd_clean_context(
    db_id: str,
    question: str,
    evidence: str,
    anchor_cols: set[tuple[str, str]],
    tbl_catalog: dict,
    col_catalog: dict,
) -> str:

    by_tbl: dict[str, list[str]] = {}
    for tl, cl in anchor_cols:
        by_tbl.setdefault(tl, []).append(cl)

    schema_map = []
    for tl in sorted(by_tbl.keys()):
        tmeta = tbl_catalog.get((db_id, tl))
        if tmeta is None:
            continue
        cols_out = []
        for cl in sorted(set(by_tbl[tl])):
            cmeta = col_catalog.get((db_id, tl, cl))
            if cmeta is None:
                continue
            cols_out.append(deepcopy(cmeta))
        if not cols_out:
            continue
        cols_out.sort(key=lambda x: str(x.get("original_column_name") or x["col"]))
        t_out = deepcopy(tmeta)
        t_out["columns"] = cols_out
        schema_map.append(t_out)

    schema_map.sort(key=lambda x: str(x.get("original_table_name") or x["table_name"]))
    tcm = enforce_candidate_boundary({"schema_map": schema_map})
    case = {
        "db_id": db_id,
        "question": question,
        "evidence": evidence or "",
        "table_column_map": tcm,
    }
    msgs = baseline_messages(case)
    clean_ctx = extract_clean_context(msgs[1]["content"])
    if "[Matched Cell Values]" in clean_ctx:
        raise ValueError(f"Unexpected [Matched Cell Values] inside clean PASD context for {db_id}")
    return clean_ctx


def get_cached_col_null_stats(probe, db_id: str, tbl_l: str, col_l: str) -> tuple[int, int, int] | None:

    cache = getattr(probe, "_pasd_null_cache", None)
    if cache is None:
        cache = {}
        probe._pasd_null_cache = cache

    cl = probe._col_lookup.get(db_id, {})
    canon = cl.get((tbl_l, col_l))
    if canon is None:
        return None
    real_t, real_c = canon
    ck = (db_id, real_t.lower(), real_c.lower())
    if ck in cache:
        return cache[ck]

    conn = probe._conn(db_id)
    qt = f'"{real_t.replace(chr(34), chr(34) * 2)}"'
    qc = f'"{real_c.replace(chr(34), chr(34) * 2)}"'
    t0 = time.monotonic()
    conn.set_progress_handler(lambda: int(time.monotonic() - t0 >= 2.0), 50000)
    try:
        row = conn.execute(f"SELECT COUNT(*), COUNT({qc}), COUNT(DISTINCT {qc}) FROM {qt}").fetchone()
        res = (int(row[0] or 0), int(row[1] or 0), int(row[2] or 0))
    except Exception:
        res = None
    finally:
        conn.set_progress_handler(None, 0)
    cache[ck] = res
    return res


def format_diff_col_facts(
    probe,
    db_id: str,
    sidx: dict,
    only_a_cols: set[tuple[str, str]],
    only_b_cols: set[tuple[str, str]],
    cap: int = 6,
) -> list[str]:

    items = [(tl, cl, "only in A") for tl, cl in sorted(only_a_cols)] + [
        (tl, cl, "only in B") for tl, cl in sorted(only_b_cols)
    ]
    lines: list[str] = []
    for tl, cl, side in items[:cap]:
        st = get_cached_col_null_stats(probe, db_id, tl, cl)
        if st is None or st[0] <= 0:
            continue
        tot, nn, dist = st
        real_t = sidx["tbl_by_l"].get(tl, tl)
        real_c = sidx["cols_by_tbl_l"].get(tl, {}).get(cl, cl)
        null_pct = (tot - nn) / tot * 100.0
        lines.append(
            f"- Diff col {real_t}.{real_c} ({side}): non_null={nn}/{tot} (null {null_pct:.1f}%), distinct={dist}"
        )
    return lines


def encode_pasd_pair(
    tok: Tokenizer,
    probe,
    db_id: str,
    question: str,
    evidence: str,
    db_schema: dict,
    sidx: dict,
    tbl_catalog: dict,
    col_catalog: dict,
    mv2_matches: list[dict] | None,
    vblock: str,
    cand_a: dict,
    cand_b: dict,
    exec_cache: dict,
    precomputed: tuple[str, str, str, int, set, set] | None = None,
) -> tuple[list[int] | None, int]:

    if precomputed is not None:
        clean_ctx, add_cols, add_fks, n_anc, only_a, only_b = precomputed
    else:
        anchor_cols, only_a, only_b = extract_pair_anchors(
            db_schema, sidx, cand_a["rep_sql"], cand_b["rep_sql"], mv2_matches
        )
        clean_ctx = build_pasd_clean_context(
            db_id, question, evidence, anchor_cols, tbl_catalog, col_catalog
        )
        add_cols, add_fks = build_additional_schema_blocks(db_schema, clean_ctx)
        n_anc = len(anchor_cols)

    facts, ma, mb = format_v4a_pair_context(
        probe, db_id, db_schema, cand_a, cand_b, exec_cache=exec_cache
    )
    diff_stat_lines = format_diff_col_facts(probe, db_id, sidx, only_a, only_b, cap=6)
    if diff_stat_lines:
        facts = facts + "\n" + "\n".join(diff_stat_lines)

    def _render_ids(blocks: list[str]) -> list[int]:
        full_ctx = insert_before_hint_or_question(clean_ctx, blocks)
        msgs = build_v2_messages(full_ctx, ma, mb, facts)
        user_txt = msgs[1]["content"]
        for bad in _FORBIDDEN_SUBSTRINGS:
            if bad in user_txt or bad in SYSTEM_PROMPT_V2:
                raise ValueError(f"forbidden inherited string found in v4a-PASD: {bad}")
        if user_txt.count("[Matched Cell Values]") > 1:
            raise ValueError(f"Double [Matched Cell Values] detected for {db_id}")
        return tok.encode(render_qwen_prompt_prefix(msgs), add_special_tokens=False).ids

    ids = _render_ids([add_cols, add_fks, vblock])
    if len(ids) > MAX_LENGTH and add_cols:
        focused_cols = _focused_additional_cols_block(
            db_schema, clean_ctx, cand_a["rep_sql"], cand_b["rep_sql"]
        )
        ids = _render_ids([focused_cols, add_fks, vblock])
    if len(ids) > MAX_LENGTH and add_cols:
        ids = _render_ids([add_fks, vblock])
    if len(ids) > MAX_LENGTH:
        return None, n_anc
    return ids, n_anc


_RE_FROM = re.compile(r"\bFROM\b(.+?)(?:\bWHERE\b|\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)", re.I)


_RE_WHERE = re.compile(r"\bWHERE\b(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)", re.I)


_RE_SEL = re.compile(r"\bSELECT\b(.+?)\bFROM\b", re.I)


_RE_AGG_COL = re.compile(r"\b(?:COUNT|SUM|AVG|MAX|MIN)\s*\(\s*(?:DISTINCT\s+)?([^()*,]+?)\s*\)", re.I)


def _exec_one(conn: sqlite3.Connection, sql: str, timeout_s: float = 1.5):
    t_end = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > t_end else 0, 10000)
    try:
        return conn.execute(sql).fetchone()
    except Exception:
        return None
    finally:
        conn.set_progress_handler(None, 0)


def _split_clauses(sql: str) -> tuple[str, str, str]:
    s = re.sub(r"\s+", " ", (sql or "").strip().rstrip(";"))
    ms = _RE_SEL.search(s)
    mf = _RE_FROM.search(s)
    mw = _RE_WHERE.search(s)
    return (
        ms.group(1).strip() if ms else "",
        mf.group(1).strip() if mf else "",
        mw.group(1).strip() if mw else "",
    )


def _extract_agg_col(sel: str) -> str | None:
    m = _RE_AGG_COL.search(sel or "")
    if not m:
        return None
    col = m.group(1).strip()
    if not col or " " in col.replace("`", "").strip() and "`" not in col:
        return None
    return col


def _get_sql_stats(conn: sqlite3.Connection, sql: str, cache: dict) -> dict:
    key = (sql or "").strip()
    if key in cache:
        return cache[key]
    sel, frm, whr = _split_clauses(key)
    st = {"from_n": None, "filt_n": None, "col": None, "col_stats": None}
    if frm and "SELECT" not in frm.upper():
        r_f = _exec_one(conn, f"SELECT COUNT(*) FROM {frm}")
        if r_f is not None and r_f[0] is not None:
            st["from_n"] = int(r_f[0])
        if whr:
            r_w = _exec_one(conn, f"SELECT COUNT(*) FROM {frm} WHERE {whr}")
            if r_w is not None and r_w[0] is not None:
                st["filt_n"] = int(r_w[0])
        else:
            st["filt_n"] = st["from_n"]
        col = _extract_agg_col(sel)
        st["col"] = col
        if col:
            q = f"SELECT COUNT(*), COUNT({col}), COUNT(DISTINCT {col}) FROM {frm}" + (
                f" WHERE {whr}" if whr else ""
            )
            r_c = _exec_one(conn, q)
            if r_c is not None and len(r_c) == 3 and all(v is not None for v in r_c):
                st["col_stats"] = (int(r_c[0]), int(r_c[1]), int(r_c[2]))
    cache[key] = st
    return st


def compute_v6_rich_sqlite_lines(
    conn: sqlite3.Connection, sql_a: str, sql_b: str, cache: dict
) -> list[str]:

    sa = _get_sql_stats(conn, sql_a, cache)
    sb = _get_sql_stats(conn, sql_b, cache)
    lines: list[str] = []

    if sa["from_n"] is not None and sb["from_n"] is not None and sa["from_n"] != sb["from_n"]:
        lines.append(f"- FROM/JOIN base rows: A={sa['from_n']}, B={sb['from_n']}")

    if sa["filt_n"] is not None and sb["filt_n"] is not None and sa["filt_n"] != sb["filt_n"]:
        lines.append(f"- Filtered rows (pre-agg/pre-LIMIT): A={sa['filt_n']}, B={sb['filt_n']}")

    da, db_ = ("DISTINCT" in (sql_a or "").upper()), ("DISTINCT" in (sql_b or "").upper())
    col_diff = (sa["col"] or "").lower() != (sb["col"] or "").lower()
    if (da != db_) or col_diff:
        parts = []
        for tag, st in (("A", sa), ("B", sb)):
            cs = st["col_stats"]
            if cs is not None and (cs[0] != cs[1] or cs[1] != cs[2]):
                parts.append(f"{tag}({st['col']}): total={cs[0]}, non_null={cs[1]}, distinct={cs[2]}")
        if parts:
            lines.append("- Target col cardinality: " + "; ".join(parts))

    return lines


def sanitize_sql_display(sql: str) -> str:

    import re as _re

    u = " ".join(str(sql).strip().split())
    u = u.rstrip(";").strip()
    aliases = {}

    def _def_repl(m):
        kw, tbl, al = m.group(1), m.group(2), m.group(3)
        aliases[al.upper()] = tbl
        return f"{kw} {tbl}"

    pat = _re.compile(
        r"\b(FROM|JOIN)\s+(`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[A-Za-z_][\w.]*)\s+(?:AS\s+)?(T[1-4])\b", _re.I
    )
    u = pat.sub(_def_repl, u)
    for al, tbl in aliases.items():
        u = _re.sub(rf"\b{_re.escape(al)}\b", tbl, u, flags=_re.I)
    u = u.rstrip(";").strip()
    return u


EXEC_COLS_RE = re.compile(r"(columns=)(\[.*?\])(, has_null=)")


def _clean_exec_line(line: str) -> str:
    def repl(m):
        try:
            cols = json.loads(m.group(2))
            cols = [re.sub(r"\bT[1-4]\.", "", str(c)) for c in cols]
            return m.group(1) + json.dumps(cols, ensure_ascii=False) + m.group(3)
        except Exception:
            return m.group(0)

    return EXEC_COLS_RE.sub(repl, line)


def sanitize_prompt_text(txt: str) -> tuple[str, dict]:
    lines = txt.split("\n")
    out = []
    stats = {
        "sql_lines": 0,
        "sql_changed": 0,
        "t_before": 0,
        "t_after": 0,
        "semi_before": 0,
        "semi_after": 0,
    }
    prev = ""
    for line in lines:
        if prev.strip() in ("[Candidate A]", "[Candidate B]") and line.startswith("SQL: "):
            raw = line[5:]
            new = sanitize_sql_display(raw)
            stats["sql_lines"] += 1
            stats["sql_changed"] += int(new != raw)
            stats["t_before"] += int(bool(re.search(r"\bT[1-4]\b", raw)))
            stats["t_after"] += int(bool(re.search(r"\bT[1-4]\b", new)))
            stats["semi_before"] += int(raw.rstrip().endswith(";"))
            stats["semi_after"] += int(new.rstrip().endswith(";"))
            line = "SQL: " + new
        elif line.startswith("Execution: ") and "columns=" in line:
            line = _clean_exec_line(line)
        out.append(line)
        prev = line
    return "\n".join(out), stats
