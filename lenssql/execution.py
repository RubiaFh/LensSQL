from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path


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


def legacy_extract(raw):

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


def legacy_extract_sql(raw):
    sql, method = legacy_extract(raw)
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


def extract_cdx_sql(text: str) -> tuple[str, str]:

    if not text:
        return "", "empty"
    m = _TAGGED_SQL_RE.findall(text)
    if m:
        sql = m[-1].strip()
        if sql:
            return sql, "sql_tag"
    sql, method = legacy_extract_sql(text)
    return (sql or "").strip(), method


def _fset_hash(rows: list[tuple]) -> str:
    def norm_v(v):
        if isinstance(v, float) and v.is_integer():
            return ("int", int(v))
        return (type(v).__name__, repr(v))

    typed = sorted({tuple(norm_v(v) for v in r) for r in rows})
    return hashlib.sha256(
        json.dumps(typed, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _exec_exact(conn: sqlite3.Connection, sql: str, timeout_s: float):
    if not sql or not sql.strip():
        return ("empty", None, 0, [])
    t0 = time.perf_counter()
    conn.set_progress_handler(lambda: int(time.perf_counter() - t0 >= timeout_s), 5000)
    try:
        rows = conn.execute(sql).fetchall()
        prev = [
            [v if isinstance(v, (int, float, str, type(None))) else str(v) for v in r] for r in rows[:5]
        ]
        return ("ok", _fset_hash(rows), len(rows), prev)
    except Exception:
        return ("exec_err", None, 0, [])
    finally:
        conn.set_progress_handler(None, 0)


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


def build_3way_clusters_fixed(
    rec: dict, arm_names: tuple[str, str, str] = ("fsql", "cdx", "base_cot")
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


def eval_policy_plusnull(c_by_sid, h_logits, early_exit_min, mode, beta):

    picks_sql = {}
    calls = 0
    for sid, cls in sorted(c_by_sid.items()):
        ne = [c for c in cls if c["nrows"] > 0][:4]
        if not ne:
            picks_sql[sid] = ""
            continue
        if len(ne) == 1:
            picks_sql[sid] = ne[0]["rep_sql"]
            continue
        if early_exit_min is not None and ne[0]["votes"] >= early_exit_min:
            bi = 0
            if _is_all_zero_preview(ne[bi]["nrows"], ne[bi].get("preview", [])) or _is_all_null_preview(
                ne[bi]["nrows"], ne[bi].get("preview", [])
            ):
                for idx in range(1, len(ne)):
                    if not _is_all_zero_preview(
                        ne[idx]["nrows"], ne[idx].get("preview", [])
                    ) and not _is_all_null_preview(ne[idx]["nrows"], ne[idx].get("preview", [])):
                        bi = idx
                        break
            picks_sql[sid] = ne[bi]["rep_sql"]
            continue
        m = len(ne)
        calls += m * (m - 1)
        scores = []
        for i in range(m):
            tot = 0.0
            for j in range(m):
                if i == j:
                    continue
                ha, hb = ne[i]["hash"], ne[j]["hash"]
                d0 = h_logits.get((sid, ha, hb))
                d1 = h_logits.get((sid, hb, ha))
                if d0 is not None and d1 is not None:
                    s_ij = 0.5 * (d0 - d1)
                elif d0 is not None:
                    s_ij = d0
                elif d1 is not None:
                    s_ij = -d1
                else:
                    s_ij = 0.0
                tot += s_ij + beta * math.log((ne[i]["votes"] + 0.5) / (ne[j]["votes"] + 0.5))
            scores.append((tot, ne[i]["votes"], -i, i))
        scores.sort(reverse=True)
        order = [x[3] for x in scores]
        bi = order[0]
        if _is_all_zero_preview(ne[bi]["nrows"], ne[bi].get("preview", [])) or _is_all_null_preview(
            ne[bi]["nrows"], ne[bi].get("preview", [])
        ):
            for idx in order[1:]:
                if not _is_all_zero_preview(
                    ne[idx]["nrows"], ne[idx].get("preview", [])
                ) and not _is_all_null_preview(ne[idx]["nrows"], ne[idx].get("preview", [])):
                    bi = idx
                    break
        picks_sql[sid] = ne[bi]["rep_sql"]
    return {"picks_sql": picks_sql, "avg_calls": round(calls / max(1, len(c_by_sid)), 3)}


def weighted_clusters(raw_clusters, wb: float):
    out = []
    for c in raw_clusters:
        c2 = copy.deepcopy(c)
        av = c.get("arm_votes") or {}
        eff = float(av.get("fsql", 0)) + float(av.get("cdx", 0)) + wb * float(av.get("base_cot", 0))
        c2["votes"] = eff
        out.append(c2)
    ne_all = [c for c in out if c.get("nrows", 0) > 0]
    ne_all.sort(key=lambda c: (-c["votes"], c.get("rank", 0)))

    rest = [c for c in out if c.get("nrows", 0) <= 0]
    return ne_all + rest


def connect(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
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
