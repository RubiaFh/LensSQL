from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from .runtime import Connection, Execution, install_clock, query


def resolve_db(root, db):

    directories = [Path(root) / db, Path(root) / Path(root).name / db]
    candidates = []
    for directory in directories:
        for suffix in (".sqlite", ".sqlite3", ".db"):
            path = directory / f"{db}{suffix}"
            if path.is_file():
                return path
        if directory.is_dir():
            candidates.extend(
                p for p in directory.iterdir() if p.suffix in (".sqlite", ".sqlite3", ".db")
            )
    if len(candidates) != 1:
        raise FileNotFoundError(f"cannot uniquely resolve SQLite: {directories}")
    return candidates[0]


def extract_structured(raw):

    objects, blocks = [], []
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            objects.append(("JSON", obj))
    except (ValueError, TypeError):
        pass
    inside, body = None, []
    for line in raw.splitlines(keepends=True):
        fence = re.fullmatch(r"[ \t]*(`{3,}|~{3,})([A-Za-z0-9_+ -]*)\s*", line.rstrip("\r\n"))
        if inside is None:
            if fence:
                inside, body = fence.group(1)[0], []
        elif fence and fence.group(1)[0] == inside and not fence.group(2).strip():
            blocks.append("".join(body).strip())
            inside, body = None, []
        else:
            body.append(line)
    for block in reversed(blocks):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                objects.append(("fenced_JSON", obj))
        except ValueError:
            pass
    for method, obj in objects:
        if isinstance(obj.get("sql"), str) and obj["sql"].strip():
            return obj["sql"].strip(), method
    for match in reversed(list(re.finditer(r'(?<!\\)"sql"\s*:\s*', raw))):
        try:
            value, _ = json.JSONDecoder().raw_decode(raw[match.end() :])
            if isinstance(value, str) and value.strip():
                return value.strip(), "complete_SQL_string_in_partial_JSON"
        except ValueError:
            pass
    for block in reversed(blocks):
        if re.match(r"^\s*(?:SELECT\b|WITH\b|\(+\s*SELECT\b)", block, re.I):
            return block, "last_SQL_fence"
    if re.match(r"^\s*(?:SELECT\b|WITH\b|\(+\s*SELECT\b)", raw, re.I):
        return raw.strip(), "plain_SQL"
    return "", "unavailable"


def extract_from_response(raw):
    sql, method = extract_structured(raw)
    if sql:
        return sql, method
    start = re.search(r"(?im)^[ \t]*(?:SELECT\b|WITH\b)", raw)
    if not start:
        return "", "unavailable"
    text = raw[start.start() :]
    quote, block_comment, line_comment, depth = None, False, False, 0
    i = 0
    while i < len(text):
        ch = text[i]
        pair = text[i : i + 2]
        if line_comment:
            if ch == "\n":
                line_comment = False
            i += 1
            continue
        if block_comment:
            if pair == "*/":
                block_comment = False
                i += 2
            else:
                i += 1
            continue
        if quote:
            if ch == quote:
                if i + 1 < len(text) and text[i + 1] == quote and quote != "]":
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if pair == "--":
            line_comment = True
            i += 2
            continue
        if pair == "/*":
            block_comment = True
            i += 2
            continue
        if ch in "'\"`[":
            quote = "]" if ch == "[" else ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == ";":
            return text[: i + 1].strip(), "first_SQL_statement_in_prose"
        elif ch == "\n" and depth == 0:
            following = text[i + 1 :]
            if re.match(
                r"[ \t]*(?:The query\b|This query\b|Explanation:|Note:|If \$|```|~~~)", following, re.I
            ):
                return text[:i].strip(), "first_SQL_paragraph_in_prose"
            blank = re.match(r"[ \t]*\r?\n[ \t]*", following)
            if blank:
                next_text = following[blank.end() :]
                if not re.match(
                    r"(?:SELECT|FROM|WHERE|JOIN|INNER|LEFT|RIGHT|FULL|CROSS|ON|AND|OR|GROUP|ORDER|HAVING|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT|WINDOW)\b|--|/\*",
                    next_text,
                    re.I,
                ):
                    return text[:i].strip(), "first_SQL_paragraph_in_prose"
        i += 1
    return text.strip(), "first_SQL_paragraph_in_prose"


_TAGGED_SQL_RE = re.compile(r"<sql>\s*([\s\S]*?)\s*</sql>", re.I)


def extract_sql(text: str) -> tuple[str, str]:

    if not text:
        return "", "empty"
    m = _TAGGED_SQL_RE.findall(text)
    if m:
        sql = m[-1].strip()
        if sql:
            return sql, "sql_tag"
    sql, method = extract_from_response(text)
    return (sql or "").strip(), method


def _fset_hash(rows: list[tuple]) -> str:
    def norm_v(v):
        if isinstance(v, float) and v.is_integer():
            return ("int", int(v))
        return (type(v).__name__, repr(v))
    # Keep the historical serialized values. Integer-valued REALs carry an
    # integer payload, while SQLite INTEGERs carry their repr. The sort key
    # distinguishes these before comparing payloads of incompatible types.
    def order(row):
        return tuple((tag, isinstance(payload, str), payload) for tag, payload in row)

    typed = sorted({tuple(norm_v(v) for v in r) for r in rows}, key=order)
    return hashlib.sha256(json.dumps(typed, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _exec_exact(conn: sqlite3.Connection, sql: str, timeout_s: float, *, reference=False):
    if not sql or not sql.strip():
        return ("empty", None, 0, [])
    result = query(conn, sql, "training_target" if reference else "candidate",
                   timeout_s, "skip_question" if reference else "discard_candidate",
                   steps=5000, sample=not reference)
    if result is None:
        return ("exec_err", None, 0, [])
    _, rows = result
    prev = [
        [v if isinstance(v, (int, float, str, type(None))) else str(v) for v in r] for r in rows[:5]
    ]
    return ("ok", _fset_hash(rows), len(rows), prev)


def _is_all_null_preview(nrows: int, preview: list) -> bool:
    if nrows <= 0 or not preview:
        return False
    return all(all(cell is None for cell in row) for row in preview)


def _is_all_zero_preview(nrows: int, preview: list) -> bool:
    if nrows <= 0 or not preview:
        return False
    vals = [cell for row in preview for cell in row]
    return bool(vals) and all(
        (isinstance(v, (int, float)) and v == 0) or str(v).strip() in ("0", "0.0") for v in vals
    )


def cluster_results(
    rec: dict, arm_names: tuple[str, str, str] = ("list", "ddl", "base")
) -> list[dict]:

    by_h: dict[str, dict] = {}
    for arm in arm_names:
        for item in rec["arms"][arm]:
            if item["st"] != "ok" or item["hash"] is None:
                continue
            h = item["hash"]
            if h not in by_h:
                by_h[h] = {
                    "hash": h,
                    "votes": 0,
                    "arm_votes": Counter(),
                    "sql_counts": Counter(),
                    "nrows": item["nrows"],
                    "preview": item["prev"],
                    "all_null": _is_all_null_preview(item["nrows"], item["prev"]),
                    "all_zero": _is_all_zero_preview(item["nrows"], item["prev"]),
                }
            by_h[h]["votes"] += 1
            by_h[h]["arm_votes"][arm] += 1
            by_h[h]["sql_counts"][item["sql"]] += 1

    cls = []
    for g in by_h.values():
        sql_cnt = g["sql_counts"]
        rep_sql = min(sql_cnt.keys(), key=lambda s: (-sql_cnt[s], len(s)))
        cls.append(
            {
                "hash": g["hash"],
                "votes": g["votes"],
                "arm_votes": dict(g["arm_votes"]),
                "nrows": g["nrows"],
                "preview": g["preview"],
                "rep_sql": rep_sql,
                "all_null": g["all_null"],
                "all_zero": g["all_zero"],
            }
        )

    cls.sort(
        key=lambda c: (
            c["nrows"] > 0,
            not c["all_null"],
            c["votes"],
            len(c["arm_votes"]),
            -len(c["rep_sql"]),
        ),
        reverse=True,
    )
    for i, c in enumerate(cls):
        c["rank"] = i
    return cls


def weighted_clusters(raw_clusters, wb: float):
    """Weight each draw. Successful zero-row results compete with all other results."""
    out = []
    for c in raw_clusters:
        av = c["arm_votes"]
        votes = av.get("list", 0) + av.get("ddl", 0) + wb * av.get("base", 0)
        out.append(dict(c, votes=float(votes)))
    out.sort(key=lambda c: (
        -c["votes"], c["all_null"], -sum(c["arm_votes"].values()),
        -len(c["arm_votes"]), len(c["rep_sql"])
    ))
    for rank, c in enumerate(out):
        c["rank"] = rank
    return out


def connect(path, *, runtime=None):
    runtime = runtime or Execution(path)
    if runtime.database.resolve() != Path(path).resolve():
        raise ValueError("Execution context belongs to another database")
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, factory=Connection)
    conn.runtime = runtime
    install_clock(conn, runtime.as_of)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA trusted_schema=OFF")

    def authorize(action, arg1, arg2, database, trigger):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in {
            "load_extension",
            "writefile",
            "readfile",
        }:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorize)
    return conn
