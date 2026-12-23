import logging
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import sqlglot
from sqlglot import expressions as exp

logger = logging.getLogger(__name__)


SQL_KEYWORDS = {
    "select",
    "from",
    "where",
    "join",
    "inner",
    "left",
    "right",
    "full",
    "outer",
    "cross",
    "on",
    "group",
    "by",
    "order",
    "having",
    "limit",
    "offset",
    "as",
    "and",
    "or",
    "not",
    "in",
    "is",
    "null",
    "like",
    "between",
    "case",
    "when",
    "then",
    "else",
    "end",
    "distinct",
    "union",
    "all",
    "exists",
    "with",
    "over",
    "partition",
    "into",
    "desc",
    "asc",
    "cast",
    "iif",
    "substr",
    "strftime",
    "julianday",
    "avg",
    "sum",
    "min",
    "max",
    "count",
    "real",
    "float",
    "int",
    "integer",
}


def normalize_identifier(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.strip()
    if (len(s) >= 2) and (
        (s[0] == "`" and s[-1] == "`")
        or (s[0] == '"' and s[-1] == '"')
        or (s[0] == "[" and s[-1] == "]")
    ):
        s = s[1:-1]
    return s.strip()


def load_db_schema(sqlite_path: str) -> Dict[str, Any]:
    conn = sqlite3.connect(Path(sqlite_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        tables: Dict[str, List[str]] = {}
        table_lookup: Dict[str, str] = {}
        col_lookup: Dict[str, Dict[str, str]] = {}
        col_types: Dict[str, Dict[str, str]] = {}
        primary_keys: Dict[str, List[str]] = {}
        foreign_keys: Dict[str, List[Dict[str, str]]] = {}

        table_rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        for (table_name_raw,) in table_rows:
            table_name = str(table_name_raw)
            if table_name.startswith("sqlite_"):
                continue
            table_lookup[table_name.lower()] = table_name

            pragma_sql = f'PRAGMA table_info("{table_name.replace(chr(34), chr(34) * 2)}")'
            cols = conn.execute(pragma_sql).fetchall()
            col_names: List[str] = []
            col_map: Dict[str, str] = {}
            type_map: Dict[str, str] = {}
            pk_cols: List[str] = []
            for row in cols:
                col_name = str(row[1])
                col_type = str(row[2] or "")
                is_pk = int(row[5] or 0)
                col_names.append(col_name)
                col_map[col_name.lower()] = col_name
                type_map[col_name] = col_type
                if is_pk > 0:
                    pk_cols.append(col_name)

            fk_sql = f'PRAGMA foreign_key_list("{table_name.replace(chr(34), chr(34) * 2)}")'
            fk_rows = conn.execute(fk_sql).fetchall()
            fk_list: List[Dict[str, str]] = []
            for fk_row in fk_rows:
                ref_table = str(fk_row[2] or "")
                src_col = str(fk_row[3] or "")
                ref_col = str(fk_row[4] or "")
                if not ref_table or not src_col or not ref_col:
                    continue
                fk_list.append(
                    {
                        "column": src_col,
                        "referenced_table": ref_table,
                        "referenced_column": ref_col,
                    }
                )

            tables[table_name] = col_names
            col_lookup[table_name] = col_map
            col_types[table_name] = type_map
            primary_keys[table_name] = pk_cols
            foreign_keys[table_name] = fk_list

        return {
            "tables": tables,
            "table_lookup": table_lookup,
            "col_lookup": col_lookup,
            "col_types": col_types,
            "primary_keys": primary_keys,
            "foreign_keys": foreign_keys,
        }
    finally:
        conn.close()


def extract_table_refs(sql: str, schema: Dict[str, Any]) -> Tuple[Set[str], Dict[str, str]]:
    table_set: Set[str] = set()
    alias_to_table: Dict[str, str] = {}

    pattern = re.compile(
        r"(?is)\b(?:FROM|JOIN)\s+([`\"\[]?[A-Za-z_][\w]*[`\"\]]?)\s*(?:AS\s+)?([A-Za-z_][\w]*)?"
    )
    for m in pattern.finditer(sql):
        table_token = normalize_identifier(m.group(1))
        alias_token = normalize_identifier(m.group(2) or "")
        if not table_token:
            continue

        canonical_table = schema["table_lookup"].get(table_token.lower())
        if not canonical_table:
            continue

        table_set.add(canonical_table)
        if alias_token:
            alias_to_table[alias_token.lower()] = canonical_table
        alias_to_table[canonical_table.lower()] = canonical_table

    return table_set, alias_to_table


def add_column(
    table_to_cols: Dict[str, Set[str]],
    table_name: str,
    col_name: str,
    schema: Dict[str, Any],
) -> None:
    col_map = schema["col_lookup"].get(table_name, {})
    canonical_col = col_map.get(col_name.lower())
    if canonical_col:
        table_to_cols[table_name].add(canonical_col)


def extract_qualified_columns(
    sql: str,
    alias_to_table: Dict[str, str],
    table_to_cols: Dict[str, Set[str]],
    schema: Dict[str, Any],
) -> None:
    pattern = re.compile(
        r"(?is)([`\"\[]?[A-Za-z_][\w]*[`\"\]]?)\s*\.\s*(`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[A-Za-z_][\w]*)"
    )

    for m in pattern.finditer(sql):
        left_raw = normalize_identifier(m.group(1))
        col_raw = normalize_identifier(m.group(2))
        if not left_raw or not col_raw:
            continue

        table_name = alias_to_table.get(left_raw.lower())
        if not table_name:
            continue
        add_column(table_to_cols, table_name, col_raw, schema)


def extract_unqualified_columns(
    sql: str,
    candidate_tables: Set[str],
    alias_to_table: Dict[str, str],
    table_to_cols: Dict[str, Set[str]],
    schema: Dict[str, Any],
) -> None:
    if not candidate_tables:
        return

    col_to_tables: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for t in candidate_tables:
        for c in schema["tables"].get(t, []):
            col_to_tables[c.lower()].append((t, c))

    token_pattern = re.compile(r"`[^`]+`|\[[^\]]+\]|\"[^\"]+\"|\b[A-Za-z_][\w]*\b")
    for tok in token_pattern.findall(sql):
        name = normalize_identifier(tok)
        if not name:
            continue

        lname = name.lower()
        if lname in SQL_KEYWORDS:
            continue
        if lname in alias_to_table:
            continue
        if lname in schema["table_lookup"]:
            continue

        matches = col_to_tables.get(lname, [])
        if len(matches) == 1:
            t, c = matches[0]
            table_to_cols[t].add(c)


def _extract_top_level_subqueries(sql: str) -> Tuple[str, List[str]]:

    if not sql:
        return sql, []

    stack: List[int] = []
    candidates: List[Tuple[int, int, str]] = []

    for i, ch in enumerate(sql):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            start = stack.pop()
            inner = sql[start + 1 : i]
            if inner.lstrip().lower().startswith("select"):
                candidates.append((start, i, inner))

    if not candidates:
        return sql, []

    top_level: List[Tuple[int, int, str]] = []
    for i, (s1, e1, q1) in enumerate(candidates):
        contained = False
        for j, (s2, e2, _q2) in enumerate(candidates):
            if i == j:
                continue
            if s2 < s1 and e1 < e2:
                contained = True
                break
        if not contained:
            top_level.append((s1, e1, q1))

    masked_chars = list(sql)
    subqueries: List[str] = []
    for s, e, q in top_level:
        for k in range(s, e + 1):
            masked_chars[k] = " "
        subqueries.append(q)

    return "".join(masked_chars), subqueries


def _split_top_level_set_ops(sql: str) -> List[str]:

    if not sql or not isinstance(sql, str):
        return []

    depth = 0
    in_single = False
    in_double = False
    i = 0
    n = len(sql)
    pieces: List[str] = []
    start = 0
    lower_sql = sql.lower()
    ops = [" union all ", " union ", " intersect ", " except "]

    while i < n:
        ch = sql[i]

        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue

        if in_single or in_double:
            i += 1
            continue

        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")" and depth > 0:
            depth -= 1
            i += 1
            continue

        if depth == 0:
            matched = False
            for op in ops:
                if lower_sql.startswith(op, i):
                    seg = sql[start:i].strip()
                    if seg:
                        pieces.append(seg)
                    i += len(op)
                    start = i
                    matched = True
                    break
            if matched:
                continue

        i += 1

    tail = sql[start:].strip()
    if tail:
        pieces.append(tail)

    return pieces


def _extract_single_scope_schema_link(sql: str, schema: Dict[str, Any]) -> Dict[str, List[str]]:

    masked_sql, subqueries = _extract_top_level_subqueries(sql)

    table_set, alias_to_table = extract_table_refs(masked_sql, schema)
    table_to_cols: Dict[str, Set[str]] = defaultdict(set)

    extract_qualified_columns(masked_sql, alias_to_table, table_to_cols, schema)
    extract_unqualified_columns(masked_sql, table_set, alias_to_table, table_to_cols, schema)

    for sub_sql in subqueries:
        sub_link = extract_golden_schema_link(sub_sql, schema)
        for t_name, cols in sub_link.items():
            table_set.add(t_name)
            if cols:
                table_to_cols[t_name].update(cols)

    for t in table_set:
        table_to_cols.setdefault(t, set())

    return {t: sorted(list(cols)) for t, cols in sorted(table_to_cols.items(), key=lambda x: x[0])}


def _extract_golden_schema_link_regex(sql: str, schema: Dict[str, Any]) -> Dict[str, List[str]]:
    merged: Dict[str, Set[str]] = defaultdict(set)
    parts = _split_top_level_set_ops(sql)
    if not parts:
        parts = [sql]

    for part in parts:
        part_link = _extract_single_scope_schema_link(part, schema)
        for t_name, cols in part_link.items():
            merged.setdefault(t_name, set())
            for c in cols:
                merged[t_name].add(c)

    return {t: sorted(list(cols)) for t, cols in sorted(merged.items(), key=lambda x: x[0])}


def _first_query_ancestor(node: Any) -> Any:
    cur = getattr(node, "parent", None)
    query_types = (exp.Select, exp.Union, exp.Intersect, exp.Except)
    while cur is not None:
        if isinstance(cur, query_types):
            return cur
        cur = getattr(cur, "parent", None)
    return None


def _find_unique_table_for_col(
    col_name: str, candidate_tables: Set[str], schema: Dict[str, Any]
) -> str:
    matches: List[str] = []
    for table_name in candidate_tables:
        if col_name.lower() in schema.get("col_lookup", {}).get(table_name, {}):
            matches.append(table_name)
            if len(matches) > 1:
                return ""
    return matches[0] if len(matches) == 1 else ""


def _extract_golden_schema_link_sqlglot(sql: str, schema: Dict[str, Any]) -> Dict[str, List[str]]:
    if sqlglot is None or exp is None:
        raise RuntimeError("sqlglot is not available")

    root = sqlglot.parse_one(sql, read="sqlite")
    merged: Dict[str, Set[str]] = defaultdict(set)

    def walk_query(node: Any, outer_alias_to_table: Dict[str, str], visible_ctes: Set[str]) -> None:
        if node is None:
            return

        node_with = getattr(node, "args", {}).get("with")
        local_ctes = set(visible_ctes)
        if isinstance(node_with, exp.With):
            for cte in node_with.expressions or []:
                cte_name = normalize_identifier(cte.alias_or_name or "")
                if cte_name:
                    local_ctes.add(cte_name.lower())
                walk_query(cte.this, outer_alias_to_table, local_ctes)

        if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
            walk_query(node.this, outer_alias_to_table, local_ctes)
            walk_query(node.expression, outer_alias_to_table, local_ctes)
            return

        if not isinstance(node, exp.Select):
            if isinstance(node, exp.Subquery):
                walk_query(node.this, outer_alias_to_table, local_ctes)
            return

        alias_to_table: Dict[str, str] = dict(outer_alias_to_table)
        local_tables: Set[str] = set()

        for table_expr in node.find_all(exp.Table):
            if _first_query_ancestor(table_expr) is not node:
                continue

            table_name = normalize_identifier(table_expr.name or "")
            if not table_name:
                continue
            if table_name.lower() in local_ctes:
                continue

            canonical_table = schema.get("table_lookup", {}).get(table_name.lower())
            if not canonical_table:
                continue

            local_tables.add(canonical_table)
            alias_name = normalize_identifier(table_expr.alias_or_name or "")
            if alias_name:
                alias_to_table[alias_name.lower()] = canonical_table
            alias_to_table[canonical_table.lower()] = canonical_table
            merged.setdefault(canonical_table, set())

        unqualified_cols: List[str] = []
        for col_expr in node.find_all(exp.Column):
            if _first_query_ancestor(col_expr) is not node:
                continue

            col_name = normalize_identifier(col_expr.name or "")
            if not col_name:
                continue

            table_qualifier = normalize_identifier(col_expr.table or "")
            if table_qualifier:
                resolved_table = alias_to_table.get(table_qualifier.lower())
                if not resolved_table:
                    direct = schema.get("table_lookup", {}).get(table_qualifier.lower())
                    if direct:
                        resolved_table = direct
                if resolved_table:
                    add_column(merged, resolved_table, col_name, schema)
                continue

            unqualified_cols.append(col_name)

        for col_name in unqualified_cols:
            resolved = _find_unique_table_for_col(col_name, local_tables, schema)
            if resolved:
                add_column(merged, resolved, col_name, schema)
                continue

            outer_tables = {t for t in outer_alias_to_table.values()}
            resolved_outer = _find_unique_table_for_col(col_name, outer_tables, schema)
            if resolved_outer:
                add_column(merged, resolved_outer, col_name, schema)

        for subquery in node.find_all(exp.Subquery):
            if _first_query_ancestor(subquery) is not node:
                continue
            walk_query(subquery.this, alias_to_table, local_ctes)

    walk_query(root, {}, set())
    return {t: sorted(list(cols)) for t, cols in sorted(merged.items(), key=lambda x: x[0])}


def extract_golden_schema_link(sql: str, schema: Dict[str, Any]) -> Dict[str, List[str]]:
    if sqlglot is None or exp is None:
        return _extract_golden_schema_link_regex(sql, schema)

    try:
        return _extract_golden_schema_link_sqlglot(sql, schema)
    except Exception as e:
        logger.debug("sqlglot parse failed, fallback to regex: %s", e)
        return _extract_golden_schema_link_regex(sql, schema)
