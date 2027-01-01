from __future__ import annotations

import copy
import math
import re
from copy import deepcopy
from typing import Any, Dict

from .values import parse_candidate_cols_from_prompt


def norm(value):
    return str(value or "").strip().casefold()


def table_name(table):
    return table.get("original_table_name") or table.get("table_name") or ""


def column_name(column):
    return column.get("original_column_name") or column.get("col") or column.get("column_name") or ""


def schema_pairs(schema):
    return {
        (norm(table_name(table)), norm(column_name(column)))
        for table in schema.get("schema_map", [])
        for column in table.get("columns", [])
    }


def project_schema(schema, selected):

    selected = {(norm(t), norm(c)) for t, c in selected}
    unknown = selected - schema_pairs(schema)
    if unknown:
        raise ValueError(f"selection contains unknown columns: {sorted(unknown)}")
    result = {"schema_map": []}
    for table in schema.get("schema_map", []):
        tn = norm(table_name(table))
        columns = [
            copy.deepcopy(c) for c in table.get("columns", []) if (tn, norm(column_name(c))) in selected
        ]
        if not columns:
            continue
        item = copy.deepcopy(table)
        item["columns"] = columns
        item["primary_keys"] = [c for c in table.get("primary_keys", []) if (tn, norm(c)) in selected]
        item["foreign_keys"] = [
            copy.deepcopy(fk)
            for fk in table.get("foreign_keys", [])
            if (tn, norm(fk.get("column"))) in selected
            and (norm(fk.get("referenced_table")), norm(fk.get("referenced_column"))) in selected
        ]
        result["schema_map"].append(item)
    return result


VERSION = "candidate_relationship_boundary_v1"


def enforce_candidate_boundary(schema):
    pairs = schema_pairs(schema)
    result = project_schema(schema, pairs)
    external = []
    for table in schema.get("schema_map", []):
        name = norm(table_name(table))
        for fk in table.get("foreign_keys", []):
            a = (name, norm(fk.get("column")))
            b = (norm(fk.get("referenced_table")), norm(fk.get("referenced_column")))
            if a not in pairs or b not in pairs:
                external.append(
                    {
                        "table": table_name(table),
                        **copy.deepcopy(fk),
                        "not_fully_available_in_candidate_pool": True,
                    }
                )
    result["external_relationships_not_queryable"] = external
    result["metadata_policy_version"] = VERSION
    if schema_pairs(result) != pairs:
        raise ValueError("relationship cleanup changed selected columns")
    return result


def build_sql_generation_prompt(question: str, schema_info: Dict, evidence: str = "") -> tuple:

    schema_map = schema_info.get("schema_map", [])

    type_alias = {
        "integer": "INTEGER",
        "int": "INTEGER",
        "real": "REAL",
        "float": "REAL",
        "double": "REAL",
        "text": "TEXT",
        "string": "TEXT",
        "date": "DATE",
        "datetime": "DATETIME",
        "boolean": "BOOLEAN",
        "bool": "BOOLEAN",
    }

    db_id = ""
    all_fk_lines = []
    schema_desc = []

    for table in schema_map:
        db_id = db_id or table.get("db_id", "")
        table_name = table.get("original_table_name", table.get("table_name", ""))
        columns = table.get("columns", [])
        primary_keys = set(table.get("primary_keys", []))
        foreign_keys = table.get("foreign_keys", [])

        fk_by_column = {}
        for fk in foreign_keys:
            src_col = fk.get("column", "")
            ref_table = fk.get("referenced_table", "")
            ref_col = fk.get("referenced_column", "")
            if src_col and ref_table and ref_col:
                fk_by_column[src_col] = (ref_table, ref_col)
                all_fk_lines.append(f"{table_name}.{src_col} = {ref_table}.{ref_col}")

        schema_desc.append(f"# Table: {table_name}")
        schema_desc.append("[")
        for col in columns:
            col_name = col.get("original_column_name") or col.get("col") or col.get("column_name", "")
            col_type_raw = str(col.get("type", "")).strip().lower()
            col_type = type_alias.get(col_type_raw, str(col.get("type", "")).upper())
            original_col_name = str(col.get("original_column_name", "") or "")
            col_desc = str(col.get("description", "") or "")
            value_desc = str(col.get("value_description", "") or "")
            examples = col.get("examples", [])

            _need_bt = bool(re.search(r"[^a-zA-Z0-9_]", col_name))
            _disp = f"`{col_name}`" if _need_bt else col_name
            col_parts = [f"{_disp}:{col_type}"]
            if col_name in primary_keys:
                col_parts.append("Primary Key")

            desc_parts = []
            if col_desc and col_desc != original_col_name:
                desc_parts.append(col_desc)
            if value_desc:
                desc_parts.append(value_desc)
            if desc_parts:
                col_parts.append("; ".join(desc_parts))

            if col_name in fk_by_column:
                ref_table, ref_col = fk_by_column[col_name]
                col_parts.append(f"Maps to {ref_table}({ref_col})")

            if examples:
                _raw_ex_len = sum(len(str(e)) for e in examples)
                if _raw_ex_len <= 1000:
                    MAX_EX_TOTAL_LEN = 300
                    MAX_SINGLE_EX_LEN = 100
                    ex_parts = []
                    for e in examples:
                        s = str(e).strip()
                        if len(s) > MAX_SINGLE_EX_LEN:
                            s = s[: MAX_SINGLE_EX_LEN - 3] + "..."

                        s_escaped = s.replace("'", "''")
                        ex_parts.append(f"'{s_escaped}'")
                        if len(", ".join(ex_parts)) > MAX_EX_TOTAL_LEN:
                            ex_parts.pop()
                            break
                    if ex_parts:
                        col_parts.append(f"Examples: [{', '.join(ex_parts)}]")

            schema_desc.append(f"({', '.join(col_parts)}),")
        schema_desc.append("]")
        schema_desc.append("")

    schema_text_parts = [
        f"[DB_ID] {db_id}",
        "[Schema]",
        "\n".join(schema_desc).rstrip(),
    ]
    if all_fk_lines:
        schema_text_parts.append("[Foreign Keys]")
        for fk_line in all_fk_lines:
            schema_text_parts.append(f"- {fk_line}")

    schema_text = "\n".join(part for part in schema_text_parts if part)

    system_prompt = """You are an expert SQLite query generator. Given a natural language question and database schema information, generate a correct SQLite query.

Follow these strict rules:
1. Use EXACTLY the tables and columns provided in the schema. Never hallucinate columns (e.g., do not invent `name`, `id`, `year` if they are not explicitly listed).
2. For joins, use the exact foreign key relationships provided. If you need to filter by a property in another table, make sure to JOIN that table.
3. Use appropriate SQL syntax compatible with SQLite. SQLite does NOT support functions like `YEAR()`, `MONTH()`, `DAY()`, `SUBTRACT()`, `DATE_TRUNC`, or `EXTRACT`. Use `STRFTIME('%Y', date_col) = 'YYYY'` instead of `YEAR()`. Use `-` instead of `SUBTRACT()`.
4. When calculating ratios or percentages, ALWAYS cast the numerator to REAL (e.g., `CAST(SUM(...) AS REAL) / COUNT(...)`) to avoid integer division. If asked for a percentage, multiply by 100.
5. Do NOT use `PERCENTILE`, `MEDIAN`, `STRING_AGG`. Use `GROUP_CONCAT()` instead of `STRING_AGG`.
6. Column names with spaces, hyphens, or other special characters MUST be enclosed in backticks, even when prefixed with a table alias (e.g., T1.`Examination Date`, T2.`T-BIL`).
7. ALWAYS use table aliases (e.g., T1, T2) and qualify EVERY column name with its table alias to avoid ambiguous column names.
8. Pay close attention to question wording. If it asks for 'first name' or 'last name', use `first_name` or `last_name` from the schema, do not use `name`.
9. Do NOT use `DISTINCT` inside `COUNT()` unless the question explicitly asks for 'unique' or 'different' items.
10. For NULL checks, use `IS NULL` or `IS NOT NULL`. Do not add `OR col = ''` unless requested.
11. Ensure valid SQL syntax: `SELECT ... FROM ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT ...`. Never put `LIMIT` before `GROUP BY`.
12. Return ONLY the JSON response with the 'sql' key, no markdown formatting or extra text.
"""

    user_prompt = f"""[Schema Info]
{schema_text}

"""

    if evidence:
        user_prompt += f"[Hint]\n{evidence}\n\n"

    user_prompt += f"""[Question]
{question}

Generate a SQLite query to answer this question. Return ONLY the SQL query.

Response must be in JSON format:
{{
    "sql": "YOUR_SQL_QUERY_HERE"
}}"""

    return system_prompt, user_prompt


REPLACEMENTS = {
    "7. ALWAYS use table aliases (e.g., T1, T2) and qualify EVERY column name with its table alias to avoid ambiguous column names.": "7. Bind each column to its correct table. Use table aliases and qualified references to avoid ambiguity, especially in joins.",
    "9. Do NOT use `DISTINCT` inside `COUNT()` unless the question explicitly asks for 'unique' or 'different' items.": "9. Count entities at the requested granularity. Use COUNT(DISTINCT ...) when deduplication is needed, including when joins multiply rows.",
}


def revise_system(system):
    for old, new in REPLACEMENTS.items():
        if system.count(old) != 1:
            raise ValueError("upstream rule drift; revise version explicitly")
        system = system.replace(old, new)
    return system


def generator_messages(case, schema=None):
    system, user = build_sql_generation_prompt(
        case["question"],
        schema if schema is not None else case["table_column_map"],
        case.get("evidence") or "",
    )
    return [{"role": "system", "content": revise_system(system)}, {"role": "user", "content": user}]


def list_messages(case):
    result = generator_messages(case)
    if len(result) != 2 or [m["role"] for m in result] != ["system", "user"]:
        raise ValueError("SQL-only message contract changed")
    return result


_FORBIDDEN_ROAD3 = (
    "YOUR_SQL_QUERY_HERE",
    "Return ONLY the JSON",
    "Return ONLY the SQL",
    "[Schema Focus]",
    "[Candidate Column IDs]",
    "Response must be in JSON format",
)


def _fmt_ident(name: str) -> str:
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        return name
    return f"`{name}`"


def format_matched_values_block(matches: list[dict]) -> str:
    if not matches:
        return ""
    lines = ["[Matched Cell Values]"]
    for m in matches:
        t = _fmt_ident(m["tbl"])
        c = _fmt_ident(m["col"])
        v = str(m["val"]).replace("'", "''")
        lines.append(f"{t}.{c} = '{v}'")
    return "\n".join(lines)


def build_additional_schema_blocks(db_schema: dict, existing_user_text: str) -> tuple[str, str]:

    present_low = {
        (t.lower(), c.lower()) for (t, c) in parse_candidate_cols_from_prompt(existing_user_text)
    }
    t_names = db_schema["table_names_original"]
    col_names = db_schema["column_names_original"]
    col_types = db_schema["column_types"]

    pks = set()
    for pk in db_schema.get("primary_keys", []):
        if isinstance(pk, list):
            pks.update(pk)
        else:
            pks.add(pk)

    missing_by_tbl: dict[str, list[str]] = {}
    for idx, (tid, cname) in enumerate(col_names):
        if tid < 0:
            continue
        tname = t_names[tid]
        if (tname.lower(), cname.lower()) in present_low:
            continue
        ctype = str(col_types[idx]).upper()
        pk_tag = " PK" if idx in pks else ""
        missing_by_tbl.setdefault(tname, []).append(f"{_fmt_ident(cname)}:{ctype}{pk_tag}")

    cols_block = ""
    if missing_by_tbl:
        lines = ["[Additional Columns in Full Schema]"]
        for tname in t_names:
            if tname in missing_by_tbl:
                lines.append(f"# Table: {_fmt_ident(tname)} ({', '.join(missing_by_tbl[tname])})")
        cols_block = "\n".join(lines)

    existing_low = existing_user_text.lower()
    extra_fks = []
    for c1, c2 in db_schema.get("foreign_keys", []):
        t1_id, n1 = col_names[c1]
        t2_id, n2 = col_names[c2]
        t1, t2 = t_names[t1_id], t_names[t2_id]
        fk_sig1 = f"{t1}.{n1}".lower()
        fk_sig2 = f"{t2}.{n2}".lower()
        if fk_sig1 not in existing_low or fk_sig2 not in existing_low:
            extra_fks.append(f"- {_fmt_ident(t1)}.{_fmt_ident(n1)} = {_fmt_ident(t2)}.{_fmt_ident(n2)}")

    fks_block = ""
    if extra_fks:
        fks_block = "[Additional Foreign Keys]\n" + "\n".join(extra_fks)

    return cols_block, fks_block


def insert_before_hint_or_question(user_text: str, blocks: list[str]) -> str:
    payload = "\n\n".join(b for b in blocks if b)
    if not payload:
        return user_text
    if "\n[Hint]\n" in user_text:
        return user_text.replace("\n[Hint]\n", f"\n{payload}\n\n[Hint]\n", 1)
    if "\n[Question]\n" in user_text:
        return user_text.replace("\n[Question]\n", f"\n{payload}\n\n[Question]\n", 1)
    raise ValueError("Neither [Hint] nor [Question] anchor found")


def clean_fsql_user_for_road3(raw_user: str) -> str:
    text = raw_user.split("\n\n[Candidate Column IDs]\n")[0]
    text = re.sub(r"\s*Response must be in JSON format:\s*\{[\s\S]*?\}\s*", "\n", text)
    text = (
        text.replace(
            "Generate a SQLite query to answer this question. Return ONLY the SQL query.",
            "",
        )
        .replace(
            "Generate a SQLite query to answer this question. Return ONLY the JSON object.",
            "",
        )
        .strip()
    )
    for bad in _FORBIDDEN_ROAD3:
        if bad in text:
            raise ValueError(f"Road3 leaked forbidden substring: {bad}")
    return text


ROAD2_CDX_SYSTEM_PROMPT = """You are an expert SQLite query generator. Given a database ID, candidate and additional full schema DDL blocks, matched cell values, optional evidence, and a natural language question, generate one accurate executable SQLite query.

Follow these strict rules:
1. Use EXACTLY the tables and columns provided in the DDL schema. Prioritize [Candidate Schema (DDL)] first, and consult [Additional Columns in Full Schema (DDL)] whenever the candidate projection omits a needed table, column, or join key.
2. For joins, use the declared FOREIGN KEY relationships or matching join keys. Bind every column to its exact table using table aliases to avoid ambiguity.
3. Use valid SQLite syntax. SQLite does NOT support `YEAR()`, `MONTH()`, `DAY()`, `SUBTRACT()`, `DATE_TRUNC()`, or `EXTRACT()`. Use `STRFTIME('%Y', date_col) = 'YYYY'` instead of `YEAR()`.
4. When calculating ratios or percentages, ALWAYS cast the numerator to REAL (e.g., `CAST(SUM(...) AS REAL) / COUNT(...)`) to avoid integer division. If asked for a percentage, multiply by 100.
5. Do NOT use `PERCENTILE`, `MEDIAN`, or `STRING_AGG`. Use `GROUP_CONCAT()` instead of `STRING_AGG`.
6. Quote column or table identifiers containing spaces, hyphens, or special characters (using double quotes or backticks) whenever referenced, including with table aliases.
7. Pay close attention to question wording (e.g., `first name` / `last name` vs `name`, exact requested output columns and order).
8. Count entities at the requested granularity. Use `COUNT(DISTINCT ...)` when deduplication is needed or when 1:N joins multiply rows.
9. For NULL checks, use `IS NULL` or `IS NOT NULL`. Do not add `OR col = ''` unless requested.
10. Ensure valid SQLite clause ordering: `SELECT ... FROM ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT ...`. Never place `LIMIT` before `GROUP BY`.
11. [Matched Cell Values] shows real database values matched to the question/evidence; prefer those exact literals when filtering.
12. Return ONLY one SQLite query wrapped strictly in <sql>...</sql> tags, with no markdown fences, JSON wrapper, or extra text outside the tags."""


def format_cdx_completion(sql: str) -> str:
    clean = str(sql).strip()
    if "<sql>" in clean or "</sql>" in clean:
        raise ValueError("Reserved <sql> delimiter appears inside target SQL")
    return f"<sql>\n{clean}\n</sql>"


def _ddl_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _matched_ident(name: str) -> str:
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        return name
    return f"`{name}`"


def _ddl_comment(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\\\")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _ddl_value(v: Any) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if isinstance(v, float) and not math.isfinite(v):
            return repr(str(v))
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)
    sv = str(v)
    if len(sv) > 48:
        sv = sv[:45] + "..."
    return "'" + sv.replace("'", "''") + "'"


def _norm_type(raw_type: str) -> str:
    typ = str(raw_type or "").strip().upper()
    typ = {
        "INT": "INTEGER",
        "FLOAT": "REAL",
        "DOUBLE": "REAL",
        "STRING": "TEXT",
        "NUMBER": "REAL",
        "BOOLEAN": "INTEGER",
    }.get(typ, typ)
    if typ and not re.fullmatch(r"[A-Z][A-Z0-9_ ]*(?:\(\d+(?:\s*,\s*\d+)?\))?", typ):
        return "TEXT"
    return typ


def _format_matched_values(matches: list[dict]) -> str:
    if not matches:
        return ""
    lines = ["[Matched Cell Values]"]
    for m in matches:
        t = _matched_ident(m["tbl"])
        c = _matched_ident(m["col"])
        v = str(m["val"]).replace("'", "''")
        lines.append(f"{t}.{c} = '{v}'")
    return "\n".join(lines)


def _render_table_ddl_block(
    table_name: str,
    col_specs: list[dict],
    pk_cols: list[str],
    fk_list: list[tuple[str, str, str]],
    include_desc: bool = True,
    example_cap: int = 4,
    pk_example_cap: int = 2,
) -> str:

    if not col_specs and not fk_list:
        return ""
    pk_set = {p.lower() for p in pk_cols}
    visible_cols = {c["name"].lower() for c in col_specs}
    pk_all_visible = bool(pk_cols) and all(p.lower() in visible_cols for p in pk_cols)

    fields: list[tuple[str, str]] = []
    for cs in col_specs:
        cname = cs["name"]
        typ = _norm_type(cs.get("type", ""))
        decl = _ddl_ident(cname) + (f" {typ}" if typ else "")
        if pk_all_visible and len(pk_cols) == 1 and cname.lower() == pk_cols[0].lower():
            decl += " PRIMARY KEY"

        notes: list[str] = []
        if include_desc:
            for dk in ("desc", "extra_desc"):
                dv = str(cs.get(dk) or "").strip()
                if dv:
                    notes.append(dv)
        cap = pk_example_cap if (cname.lower() in pk_set) else example_cap
        exs = (cs.get("examples") or [])[:cap] if cap > 0 else []
        if exs:
            if typ in {"BLOB", "BINARY", "VARBINARY"}:
                notes.append("Binary example payloads omitted")
            else:
                notes.append("Examples: " + ", ".join(_ddl_value(v) for v in exs))
        fields.append((decl, _ddl_comment("; ".join(notes))))

    if pk_all_visible and len(pk_cols) > 1:
        fields.append(("PRIMARY KEY (" + ", ".join(_ddl_ident(p) for p in pk_cols) + ")", ""))

    for src_col, ref_tbl, ref_col in fk_list:
        fields.append(
            (
                f"FOREIGN KEY ({_ddl_ident(src_col)}) REFERENCES {_ddl_ident(ref_tbl)} ({_ddl_ident(ref_col)})",
                "",
            )
        )

    lines = [f"CREATE TABLE {_ddl_ident(table_name)} ("]
    for idx, (decl, cmt) in enumerate(fields):
        comma = "," if idx < len(fields) - 1 else ""
        lines.append(f"  {decl}{comma}" + (f" -- {cmt}" if cmt else ""))
    lines.append(");")
    return "\n".join(lines)


def build_dual_ddl_user_prompt(
    db_id: str,
    question: str,
    evidence: str,
    candidate_tables: list[dict],
    additional_tables: list[dict] | None,
    additional_fks: list[tuple[str, str, str, str]] | None,
    matched_values: list[dict],
    add_example_cap: int = 4,
    add_include_desc: bool = True,
    add_candidate_tables_only: bool = False,
) -> str:

    sections: list[str] = [f"[DB_ID] {db_id}"]

    cand_blocks = []
    cand_tbl_names = set()
    for tbl in candidate_tables:
        cand_tbl_names.add(tbl["name"].lower())
        blk = _render_table_ddl_block(
            tbl["name"],
            tbl["columns"],
            tbl.get("primary_keys", []),
            tbl.get("foreign_keys", []),
            include_desc=True,
            example_cap=4,
            pk_example_cap=2,
        )
        if blk:
            cand_blocks.append(blk)
    sections.append("[Candidate Schema (DDL)]\n" + "\n\n".join(cand_blocks))

    if additional_tables:
        add_blocks = []
        for tbl in additional_tables:
            if add_candidate_tables_only and tbl["name"].lower() not in cand_tbl_names:
                continue
            blk = _render_table_ddl_block(
                tbl["name"],
                tbl["columns"],
                tbl.get("primary_keys", []),
                tbl.get("foreign_keys", []),
                include_desc=add_include_desc,
                example_cap=add_example_cap,
                pk_example_cap=min(2, add_example_cap),
            )
            if blk:
                add_blocks.append(blk)
        if additional_fks:
            fk_lines = ["-- Additional Foreign Keys:"]
            for st, sc, dt, dc in additional_fks:
                fk_lines.append(
                    f"-- FOREIGN KEY ({_ddl_ident(st)}.{_ddl_ident(sc)}) REFERENCES {_ddl_ident(dt)}.{_ddl_ident(dc)}"
                )
            add_blocks.append("\n".join(fk_lines))
        if add_blocks:
            sections.append("[Additional Columns in Full Schema (DDL)]\n" + "\n\n".join(add_blocks))

    mv_block = _format_matched_values(matched_values)
    if mv_block:
        sections.append(mv_block)

    ev = (evidence or "").strip()
    if ev:
        sections.append(f"[Evidence]\n{ev}")
    sections.append(f"[Question]\n{question.strip()}")

    return "\n\n".join(sections)


def build_cdx_messages(user_content: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ROAD2_CDX_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def prepare_spider_single_tables(
    tables_schema: dict,
    col_examples_db: dict[str, list],
) -> list[dict]:

    t_names = tables_schema["table_names_original"]
    c_names = tables_schema["column_names_original"]
    c_types = tables_schema["column_types"]
    col_pretty = tables_schema.get("column_names", c_names)

    pk_indices = set()
    for pk in tables_schema.get("primary_keys", []):
        if isinstance(pk, list):
            pk_indices.update(pk)
        else:
            pk_indices.add(pk)

    fks_by_tbl: dict[str, list[tuple[str, str, str]]] = {tn: [] for tn in t_names}
    for c1, c2 in tables_schema.get("foreign_keys", []):
        t1_id, n1 = c_names[c1]
        t2_id, n2 = c_names[c2]
        t1, t2 = t_names[t1_id], t_names[t2_id]
        fks_by_tbl[t1].append((n1, t2, n2))

    pks_by_tbl: dict[str, list[str]] = {tn: [] for tn in t_names}
    cols_by_tbl: dict[str, list[dict]] = {tn: [] for tn in t_names}
    for idx, (tid, cname) in enumerate(c_names):
        if tid < 0 or cname == "*":
            continue
        tn = t_names[tid]
        pretty_c = col_pretty[idx][1] if idx < len(col_pretty) else cname
        exs = list(col_examples_db.get(f"{tn.lower()}\t{cname.lower()}", []))[:4]
        cols_by_tbl[tn].append(
            {
                "name": cname,
                "type": str(c_types[idx]),
                "desc": pretty_c if pretty_c else cname,
                "extra_desc": "",
                "examples": exs,
            }
        )
        if idx in pk_indices:
            pks_by_tbl[tn].append(cname)

    out = []
    for tn in t_names:
        if cols_by_tbl[tn]:
            out.append(
                {
                    "name": tn,
                    "columns": cols_by_tbl[tn],
                    "primary_keys": pks_by_tbl[tn],
                    "foreign_keys": fks_by_tbl[tn],
                }
            )
    return out


PRIMARY_KEY_EXAMPLE_LIMIT = 2


def name(table):
    return table.get("original_table_name") or table["table_name"]


def column(col):
    return col.get("original_column_name") or col["col"]


def render(case, db, physical_schema, tables_catalog, descriptions=None):

    clone = deepcopy(case)
    tables = {name(t): t for t in clone["table_column_map"]["schema_map"]}
    original = {(t, column(c)) for t, row in tables.items() for c in row["columns"]}
    dbcols, dbfks = physical_schema
    catalog = {(name(t), column(c)): c for t in tables_catalog for c in t["columns"]}
    added = {}
    displayed = {}
    advertised = set()
    for source, table in tables.items():
        for fk in table.get("foreign_keys", []):
            left, right, target = (
                fk.get("column"),
                fk.get("referenced_column"),
                fk.get("referenced_table"),
            )
            if not (left and right and target):
                continue
            members = [(source, left), (target, right)]
            advertised.update(members)
            edge = f"{source}.{left} = {target}.{right}"
            if (
                target not in tables
                or tuple(v.casefold() for v in (source, left, target, right)) not in dbfks
            ):
                continue
            if any(c not in dbcols.get(t, {}) for t, c in members):
                continue
            displayed[edge] = f"Connects records in {source} to matching records in {target}."
            for t, c in members:
                if (t, c) not in original and (t, c) not in added:
                    entry = deepcopy(catalog.get((t, c), {}))
                    entry.update(original_column_name=c, type=entry.get("type") or dbcols[t][c])
                    tables[t]["columns"].append(entry)
                    added[t, c] = edge
    capped_primary_keys = 0
    described_columns = []
    for table_name, table in tables.items():
        primary_keys = set(table.get("primary_keys") or ())
        for col in table["columns"]:
            col_name = column(col)
            examples = col.get("examples") or []
            if col_name in primary_keys and len(examples) > PRIMARY_KEY_EXAMPLE_LIMIT:
                col["examples"] = examples[:PRIMARY_KEY_EXAMPLE_LIMIT]
                capped_primary_keys += 1
            if descriptions and not str(col.get("description") or "").strip():
                supplement = descriptions.get((db, table_name.casefold(), col_name.casefold()))
                if supplement:
                    col["description"] = supplement
                    described_columns.append((table_name, col_name))
    messages = list_messages(clone)
    user = messages[1]["content"]
    head, marker, body = user.partition("\n[Foreign Keys]\n")
    if marker:

        def describe(line):
            note = displayed.get(line.removeprefix("- ")) if line.startswith("- ") else None
            return f"{line}  {note}" if note else line

        rel, sep, tail = body.partition("\n\n")
        messages[1]["content"] = head + marker + "\n".join(map(describe, rel.splitlines())) + sep + tail
    assert set(added) <= advertised
    return (
        messages,
        sorted(added),
        displayed,
        original,
        advertised,
        capped_primary_keys,
        described_columns,
    )


def prepare_bird_tables_pair(
    db: str,
    physical_schema: tuple,
    tables_catalog: list,
    case: dict,
    tables_schema: dict,
    v6_meta: dict,
    col_examples_db: dict[str, list],
) -> tuple[list[dict], list[dict], list[tuple[str, str, str, str]]]:

    _, added_fk_cols, _, _, _, _, _ = render(case, db, physical_schema, tables_catalog)
    schema_map = case["table_column_map"]["schema_map"]
    dbcols, dbfks = physical_schema
    catalog = {(name(t).lower(), column(c).lower()): c for t in tables_catalog for c in t["columns"]}

    cand_cols_by_tbl: dict[str, list[dict]] = {}
    cand_set: set[tuple[str, str]] = set()
    cand_tbl_order: list[str] = []
    for t in schema_map:
        tn = name(t)
        cand_tbl_order.append(tn)
        cols = list(t.get("columns", []))
        cand_cols_by_tbl[tn] = cols
        for c in cols:
            cand_set.add((tn.lower(), column(c).lower()))

    for tbl_name, col_name in added_fk_cols:
        if (tbl_name.lower(), col_name.lower()) not in cand_set and tbl_name in cand_cols_by_tbl:
            entry = dict(catalog.get((tbl_name.lower(), col_name.lower()), {}))
            entry["original_column_name"] = col_name
            entry["type"] = entry.get("type") or dbcols.get(tbl_name, {}).get(col_name, "TEXT")
            cand_cols_by_tbl[tbl_name].append(entry)
            cand_set.add((tbl_name.lower(), col_name.lower()))

    t_names = tables_schema["table_names_original"]
    c_names = tables_schema["column_names_original"]
    c_types = tables_schema["column_types"]
    pk_indices = set()
    for pk in tables_schema.get("primary_keys", []):
        if isinstance(pk, list):
            pk_indices.update(pk)
        else:
            pk_indices.add(pk)

    pks_by_tbl: dict[str, list[str]] = {tn: [] for tn in t_names}
    full_cols_by_tbl: dict[str, list[tuple[str, str]]] = {tn: [] for tn in t_names}
    for idx, (tid, cname) in enumerate(c_names):
        if tid < 0 or cname == "*":
            continue
        tn = t_names[tid]
        full_cols_by_tbl[tn].append((cname, str(c_types[idx])))
        if idx in pk_indices:
            pks_by_tbl[tn].append(cname)

    def make_col_spec(tbl_n: str, col_n: str, col_type: str, orig_entry: dict | None = None) -> dict:
        v6 = v6_meta.get((db.casefold(), tbl_n.casefold(), col_n.casefold()))
        desc = ""
        extra = ""
        if v6:
            desc = (v6.get("retrieval_desc") or "").strip()
            parts = []
            for fld in ("gen_disambig_note", "domain_formula"):
                val = (v6.get(fld) or "").strip()
                if val:
                    parts.append(val)
            extra = " ".join(parts)
        if not desc:
            if orig_entry and orig_entry.get("description"):
                desc = str(orig_entry["description"]).strip()
            elif (tbl_n.lower(), col_n.lower()) in catalog:
                desc = str(catalog[(tbl_n.lower(), col_n.lower())].get("description") or "").strip()

        exs = []
        if orig_entry and orig_entry.get("examples"):
            exs = list(orig_entry["examples"])[:4]
        if not exs:
            exs = list(col_examples_db.get(f"{tbl_n.lower()}\t{col_n.lower()}", []))[:4]
        return {"name": col_n, "type": col_type, "desc": desc, "extra_desc": extra, "examples": exs}

    cand_fks_by_tbl: dict[str, list[tuple[str, str, str]]] = {tn: [] for tn in cand_tbl_order}
    extra_fks_list: list[tuple[str, str, str, str]] = []
    seen_fk = set()
    for c1, c2 in tables_schema.get("foreign_keys", []):
        t1_id, n1 = c_names[c1]
        t2_id, n2 = c_names[c2]
        t1, t2 = t_names[t1_id], t_names[t2_id]
        fk_key = (t1.lower(), n1.lower(), t2.lower(), n2.lower())
        if fk_key in seen_fk:
            continue
        seen_fk.add(fk_key)
        in_cand = (t1.lower(), n1.lower()) in cand_set and (t2.lower(), n2.lower()) in cand_set
        if in_cand and t1 in cand_fks_by_tbl:
            cand_fks_by_tbl[t1].append((n1, t2, n2))
        else:
            extra_fks_list.append((t1, n1, t2, n2))

    candidate_tables = []
    for tn in cand_tbl_order:
        specs = []
        for c in cand_cols_by_tbl[tn]:
            cn = column(c)
            ct = str(c.get("type") or dbcols.get(tn, {}).get(cn, "TEXT"))
            specs.append(make_col_spec(tn, cn, ct, orig_entry=c))
        candidate_tables.append(
            {
                "name": tn,
                "columns": specs,
                "primary_keys": pks_by_tbl.get(tn, []),
                "foreign_keys": cand_fks_by_tbl.get(tn, []),
            }
        )

    additional_tables = []
    for tn in t_names:
        rem_specs = []
        for cn, ct in full_cols_by_tbl[tn]:
            if (tn.lower(), cn.lower()) in cand_set:
                continue
            rem_specs.append(make_col_spec(tn, cn, ct, orig_entry=None))
        if rem_specs:
            additional_tables.append(
                {
                    "name": tn,
                    "columns": rem_specs,
                    "primary_keys": pks_by_tbl.get(tn, []),
                    "foreign_keys": [],
                }
            )

    return candidate_tables, additional_tables, extra_fks_list


BASE_A = 'You are an expert SQLite Text-to-SQL engineer. Given a database schema, matched cell values from the database, optional hints, and a question:\n1. Briefly reason in at most 3 short bullet points covering: (a) exact target output columns, (b) exact tables, join keys, and matched filter values, (c) SQLite edge cases (NULL checks, REAL division casting, ORDER BY / LIMIT).\n2. Follow these strict SQLite & schema rules:\n   - Schema binding: Every column MUST belong to the exact table listed under `[Schema]` or `[Additional Columns in Full Schema]`. Never attach a column to the wrong table or invent columns.\n   - Quoting & SQLite syntax: Enclose table or column names containing spaces, hyphens, or special characters in backticks (e.g., T1.`School Name`, T2.`T-BIL`). Use `STRFTIME(\'%Y\', col)` instead of `YEAR()`, `-` instead of `SUBTRACT()`, and `CAST(x AS REAL) / y` for ratios/percentages.\n   - DISTINCT discipline: Do NOT add `DISTINCT` or `COUNT(DISTINCT ...)` by default. Only use `DISTINCT` when the question explicitly asks for distinct/unique values (e.g., "different", "distinct", "unique"), or when a 1:N join would visibly duplicate the specific entity being listed. For standard "how many ..." questions over joined tables, count rows directly (`COUNT(T1.col)` or `COUNT(*)`) unless deduplication is explicitly required.\n3. Then output the final executable SQLite query inside a single ```sql ... ``` code block.'

BASE_B = 'You are an expert SQLite Text-to-SQL engineer. Given a database schema, matched cell values from the database, optional hints, and a question:\n1. Briefly reason in at most 3 short bullet points:\n   - (a) Target output columns (exact order & count requested) and whether `DISTINCT` is genuinely required.\n   - (b) Verified `table.column` bindings and join keys copied verbatim from `[Schema]` / `[Additional Columns in Full Schema]` and `[Matched Cell Values]`.\n   - (c) SQLite edge cases (backticks for spaces/hyphens, `CAST(num AS REAL) / den`, `STRFTIME`, `IS NOT NULL` when ranking with NULLs, `ORDER BY ... LIMIT`).\n2. Strict SQLite & schema rules:\n   - Never attach a column to the wrong table or invent columns; verify every `alias.col` belongs to that exact table in the schema above.\n   - Enclose any column or table name with spaces, hyphens, or special characters in backticks (e.g., T1.`First Date`, T2.`T-BIL`). Never use `YEAR()`, `SUBTRACT()`, `DATEDIFF()`, or `GREATEST()`.\n   - Do NOT add `DISTINCT` or `COUNT(DISTINCT ...)` by default. Standard "how many ..." queries count joined rows directly (`COUNT(T1.id)` or `COUNT(*)`); only add `DISTINCT` when the question explicitly asks for distinct/unique items or listing unique names across a 1:N join.\n3. Then output the final executable SQLite query inside a single ```sql ... ``` code block.'


BASE_V1 = 'You are an expert SQLite Text-to-SQL engineer. Given a database schema, matched cell values from the database, optional hints, and a question:\n1. Briefly reason in at most 3 short bullet points covering: (a) target output columns and granularity, (b) exact tables, join keys, and matched filter values, (c) edge cases (NULL, DISTINCT, division casting, ORDER BY / LIMIT).\n2. Then output the final executable SQLite query inside a single ```sql ... ``` code block.'
