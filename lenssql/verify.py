from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import sqlglot
from sqlglot import exp

from .execution import connect, resolve_db
from .runtime import query, random_sql
from .display import display_column, protect_sql, sanitize_sql_display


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
    def __init__(self, db_root: Path, schemas_by_db: dict[str, dict], *, runtime=None) -> None:
        self.runtime = runtime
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
            c = connect(p, runtime=self.runtime)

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
        result = query(conn, sql, "representative", timeout, "cluster_preview", sample=True)
        if result is None:
            return dict(ok=False, nrows=-1, distinct_rows=0, fset=frozenset(), cols=[], preview=[])
        cols, rows = result
        fset = frozenset(rows)
        preview = [[str(v) if isinstance(v, bytes) else v for v in r] for r in rows[:5]]
        return dict(ok=True, nrows=len(rows), distinct_rows=len(fset), fset=fset,
                    cols=cols, preview=preview)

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
        sql = f"SELECT COUNT({qc}), COUNT(DISTINCT {qc}) FROM {qt} WHERE {qc} IS NOT NULL"
        result = query(conn, sql, "join_fanout", 5.0, "unit_fanout", steps=50000, first=True)
        if result is None:
            res = (0, 0, 1.0)
        else:
            tot, dist = result[1][0]
            res = (tot, dist, round(tot / dist, 2) if dist else 1.0)
        self._fanout_cache[ck] = res
        return res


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
    return s if isinstance(val, bytes) else val


def format_execution_block(label: str, cluster: dict) -> str:
    sql = sanitize_sql_display(cluster["rep_sql"])
    nrows = int(cluster["nrows"])
    cols = [display_column(c) for c in (cluster.get("cols") or [])]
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


VERIFIER_SYSTEM = (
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


def execution_evidence(
    probe,
    db_id: str,
    db_schema: dict,
    cand_a: dict,
    cand_b: dict,
    exec_cache: dict | None = None,
) -> tuple[str, dict, dict]:

    # Use the exact representatives for execution and cache identity. A cluster
    # can contain several queries with different row order and multiplicity.
    sql_a = cand_a["rep_sql"]
    sql_b = cand_b["rep_sql"]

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


def verifier_messages(clean_full_ctx: str, cand_a: dict, cand_b: dict, facts_block: str) -> list[dict]:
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
        if bad in user or bad in VERIFIER_SYSTEM:
            raise ValueError(f"Generator instruction in verifier input: {bad}")
    return [
        {"role": "system", "content": VERIFIER_SYSTEM},
        {"role": "user", "content": user},
    ]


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


def pair_evidence(
    probe,
    db_id: str,
    db_schema: dict,
    cand_a: dict,
    cand_b: dict,
    exec_cache: dict | None = None,
) -> tuple[str, dict, dict]:

    facts, ma, mb = execution_evidence(
        probe, db_id, db_schema, cand_a, cand_b, exec_cache=exec_cache
    )
    ast_lines = compute_ast_diff_lines(cand_a["rep_sql"], cand_b["rep_sql"])
    if ast_lines:
        facts = facts + "\n" + "\n".join(ast_lines)
    return facts, ma, mb


_RE_FROM = re.compile(r"\bFROM\b(.+?)(?:\bWHERE\b|\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)", re.I)
_RE_WHERE = re.compile(r"\bWHERE\b(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)", re.I)
_RE_SEL = re.compile(r"\bSELECT\b(.+?)\bFROM\b", re.I)
_RE_AGG_COL = re.compile(r"\b(?:COUNT|SUM|AVG|MAX|MIN)\s*\(\s*(?:DISTINCT\s+)?([^()*,]+?)\s*\)", re.I)


def _exec_one(conn: sqlite3.Connection, sql: str, timeout_s: float = 1.5, stage="aggregate"):
    # A fresh draw of a random predicate would describe a different result.
    if random_sql(sql):
        if getattr(conn, "runtime", None) is not None:
            conn.runtime.log(stage, sql, "volatile_probe", fallback="omit_statistic")
        return None
    result = query(conn, sql, stage, timeout_s, "omit_statistic", steps=10000, first=True)
    return result[1][0] if result and result[1] else None


def _split_clauses(sql: str) -> tuple[str, str, str]:
    masked, restore = protect_sql(sql or "")
    s = " ".join(masked.split()).rstrip(";").strip()
    ms = _RE_SEL.search(s)
    mf = _RE_FROM.search(s)
    mw = _RE_WHERE.search(s)
    return (
        restore(ms.group(1).strip()) if ms else "",
        restore(mf.group(1).strip()) if mf else "",
        restore(mw.group(1).strip()) if mw else "",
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
        r_f = _exec_one(conn, f"SELECT COUNT(*) FROM {frm}", stage="from_rows")
        if r_f is not None and r_f[0] is not None:
            st["from_n"] = int(r_f[0])
        if whr:
            r_w = _exec_one(conn, f"SELECT COUNT(*) FROM {frm} WHERE {whr}", stage="filtered_rows")
            if r_w is not None and r_w[0] is not None:
                st["filt_n"] = int(r_w[0])
        else:
            st["filt_n"] = st["from_n"]
        col = _extract_agg_col(sel)
        st["col"] = col
        if col:
            q = f"SELECT COUNT(*), COUNT({col}), COUNT(DISTINCT {col}) FROM {frm}" + (f" WHERE {whr}" if whr else "")
            r_c = _exec_one(conn, q, stage="target_cardinality")
            if r_c is not None and len(r_c) == 3 and all(v is not None for v in r_c):
                st["col_stats"] = (int(r_c[0]), int(r_c[1]), int(r_c[2]))
    cache[key] = st
    return st



def aggregate_evidence(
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



def focused_columns(db_schema: dict, existing_user_text: str, sql_a: str, sql_b: str) -> str:
    """Fallback when full additional columns exceed 6144 tokens: keep only SQL-referenced + PK/FK missing cols."""
    from .values import parse_candidate_cols_from_prompt
    from .prompts import _fmt_ident

    present_low = {(t.lower(), c.lower()) for (t, c) in parse_candidate_cols_from_prompt(existing_user_text)}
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
