from __future__ import annotations

import csv
import difflib
import gzip
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from .execution import resolve_db

_NUMERIC_TYPE_RE = re.compile(
    r"^(INT|INTEGER|BIGINT|SMALLINT|TINYINT|REAL|FLOAT|DOUBLE|NUMERIC|DECIMAL|BOOLEAN|BOOL|BLOB)\b",
    re.I,
)


_PURE_NUM_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)$")


_DATE_YMD_RE = re.compile(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b")


_DATE_MDY_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")


_ISO_DATE_VAL_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?$")


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['\-_/][A-Za-z0-9]+)*")


_QUOTED_RE = re.compile(r"'([^']{2,64})'|\"([^\"]{2,64})\"|`([^`]{2,64})`")


_LIT_RE = re.compile(r"'([^']{2,})'")


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "done",
        "during",
        "each",
        "else",
        "for",
        "from",
        "get",
        "give",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "list",
        "many",
        "may",
        "me",
        "more",
        "most",
        "much",
        "must",
        "my",
        "name",
        "names",
        "no",
        "not",
        "now",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "please",
        "same",
        "see",
        "she",
        "should",
        "show",
        "since",
        "so",
        "some",
        "such",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "database",
        "table",
        "tables",
        "column",
        "columns",
        "row",
        "rows",
        "record",
        "records",
        "value",
        "values",
        "number",
        "numbers",
        "total",
        "average",
        "highest",
        "lowest",
        "largest",
        "smallest",
        "maximum",
        "minimum",
        "count",
        "percentage",
        "percent",
        "rate",
        "ratio",
        "difference",
        "sum",
        "find",
        "calculate",
        "compute",
        "identify",
        "provide",
        "state",
        "mention",
        "refer",
        "refers",
        "means",
        "mean",
        "among",
        "per",
        "year",
        "years",
        "date",
        "dates",
        "time",
        "times",
        "day",
        "days",
        "month",
        "months",
        "id",
        "ids",
        "code",
        "type",
        "category",
        "status",
        "first",
        "last",
        "top",
        "bottom",
        "order",
        "order",
        "descending",
        "ascending",
        "all",
        "any",
        "true",
        "false",
        "null",
        "none",
        "max",
        "min",
        "avg",
        "sum",
        "asc",
        "desc",
        "divide",
        "multiply",
        "subtract",
        "add",
        "sql",
        "sqlite",
        "query",
    }
)


_UNQUOTED_1GRAM_BAN = _STOPWORDS | frozenset(
    {
        "school",
        "schools",
        "student",
        "students",
        "user",
        "users",
        "post",
        "posts",
        "game",
        "games",
        "team",
        "teams",
        "player",
        "players",
        "book",
        "books",
        "movie",
        "movies",
        "film",
        "films",
        "song",
        "songs",
        "album",
        "albums",
        "artist",
        "artists",
        "race",
        "races",
        "driver",
        "drivers",
        "card",
        "cards",
        "city",
        "state",
        "country",
        "county",
        "district",
        "region",
        "area",
        "address",
        "company",
        "group",
        "member",
        "members",
        "age",
        "score",
        "scores",
        "rank",
        "rating",
        "price",
        "cost",
        "amount",
        "level",
        "title",
        "description",
        "text",
        "link",
        "url",
        "email",
        "phone",
        "comment",
        "comments",
        "tag",
        "tags",
        "match",
        "matches",
        "season",
        "league",
        "club",
        "event",
        "events",
        "account",
        "accounts",
        "loan",
        "loans",
        "order",
        "orders",
        "client",
        "clients",
        "customer",
        "customers",
        "product",
        "products",
        "result",
        "results",
        "free",
        "high",
        "low",
        "new",
        "old",
        "good",
        "bad",
        "big",
        "small",
        "long",
        "short",
        "full",
        "half",
        "main",
        "major",
        "minor",
        "public",
        "private",
    }
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def stem_word(w: str) -> str:
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "zes")) and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    if w.endswith("ed") and len(w) > 5:
        return w[:-2]
    if w.endswith("ing") and len(w) > 6:
        return w[:-3]
    return w


def stem_phrase(s: str) -> str:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return " ".join(stem_word(t) for t in toks)


def _is_pure_number_str(s: str) -> bool:
    return bool(_PURE_NUM_RE.match(s.strip()))


def build_or_load_cache(
    split: str,
    db_root: Path,
    db_ids: list[str],
    cache_path: Path,
    rebuild: bool = False,
) -> dict[str, dict[str, list[str]]]:

    if cache_path.exists() and not rebuild:
        log(f"Loading cached value index from {cache_path}")
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if all(db in data for db in db_ids):
            return data
        log(f"Cache incomplete for {split}; rebuilding missing DBs...")
    else:
        data = {}

    todo = [db for db in sorted(set(db_ids)) if db not in data or rebuild]
    log(f"Building real-SQLite value cache ({split}) for {len(todo)} DBs -> {cache_path}")
    t0 = time.monotonic()
    for idx, db in enumerate(todo, 1):
        db_t0 = time.monotonic()
        db_path = Path(resolve_db(db_root, db)).resolve()
        conn = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
        conn.execute("PRAGMA query_only=ON")
        db_map: dict[str, list[str]] = {}
        try:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for tbl in tables:
                qtbl = f'"{tbl.replace(chr(34), chr(34) * 2)}"'
                cols_info = conn.execute(f"PRAGMA table_info({qtbl})").fetchall()

                try:
                    t_chk = time.monotonic()
                    conn.set_progress_handler(lambda: int(time.monotonic() - t_chk >= 5.0), 50000)
                    nrows_est = conn.execute(f"SELECT COUNT(*) FROM {qtbl}").fetchone()[0]
                except Exception:
                    nrows_est = 999999
                finally:
                    conn.set_progress_handler(None, 0)

                for _, col, ctype, _, _, _ in cols_info:
                    if ctype and _NUMERIC_TYPE_RE.match(ctype.strip()):
                        continue
                    qcol = f'"{col.replace(chr(34), chr(34) * 2)}"'
                    try:
                        sample_rows = conn.execute(
                            f"SELECT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL LIMIT 50"
                        ).fetchall()
                        text_samples = [str(r[0]) for r in sample_rows if isinstance(r[0], str)]
                        if not text_samples:
                            continue
                        avg_len = sum(len(s) for s in text_samples) / len(text_samples)
                        if nrows_est > 200000 and avg_len > 60:
                            continue

                        t_q = time.monotonic()
                        conn.set_progress_handler(lambda: int(time.monotonic() - t_q >= 12.0), 50000)
                        rows = conn.execute(
                            f"SELECT DISTINCT {qcol} FROM {qtbl} "
                            f"WHERE {qcol} IS NOT NULL AND typeof({qcol}) = 'text' "
                            f"AND length({qcol}) BETWEEN 2 AND 80 LIMIT 50000"
                        ).fetchall()
                    except Exception:
                        rows = []
                    finally:
                        conn.set_progress_handler(None, 0)

                    vals = []
                    seen = set()
                    for (v,) in rows:
                        if not isinstance(v, str):
                            continue
                        vs = v.strip()
                        if len(vs) < 2 or len(vs) > 80 or _is_pure_number_str(vs):
                            continue
                        if vs not in seen:
                            seen.add(vs)
                            vals.append(vs)
                    if vals:
                        db_map[f"{tbl}\t{col}"] = vals
        finally:
            conn.close()
        data[db] = db_map
        el = time.monotonic() - t0
        eta = el / idx * (len(todo) - idx)
        n_vals = sum(len(v) for v in db_map.values())
        log(
            f"  [{idx}/{len(todo)}] {db}: {len(db_map)} text cols, {n_vals} values "
            f"({time.monotonic() - db_t0:.1f}s, elapsed {el:.1f}s, ETA {eta:.1f}s)"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    log(f"Saved cache -> {cache_path} ({cache_path.stat().st_size / 1e6:.2f} MB)")
    return data


class DBValueIndex:
    def __init__(self, db_id: str, col_values: dict[str, list[str]]) -> None:
        self.db_id = db_id
        self.exact_map: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        self.stem_map: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        self.tok_inv: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        self.all_short_entries: list[tuple[str, str, str, str]] = []

        for key, vals in col_values.items():
            tbl, col = key.split("\t", 1)
            for raw in vals:
                n = norm_str(raw)
                if not n:
                    continue
                self.exact_map[n].append((tbl, col, raw))
                sp = stem_phrase(raw)
                if sp:
                    self.stem_map[sp].append((tbl, col, raw))
                toks = [t for t in re.findall(r"[a-z0-9]+", n) if len(t) >= 3 and t not in _STOPWORDS]
                for t in set(toks):
                    if len(self.tok_inv[t]) < 600:
                        self.tok_inv[t].append((tbl, col, raw, n))
                if len(n) <= 40:
                    self.all_short_entries.append((tbl, col, raw, n))


def _extract_spans(query_text: str) -> tuple[list[tuple[str, bool, int]], list[str]]:

    spans: dict[str, tuple[bool, int]] = {}

    for m in _QUOTED_RE.finditer(query_text):
        q = next(g for g in m.groups() if g is not None).strip()
        if len(q) >= 2 and not _is_pure_number_str(q):
            spans[q] = (True, max(1, len(q.split())))

    for y, mo, d in _DATE_YMD_RE.findall(query_text):
        if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            spans[f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"] = (True, 1)
    for p1, p2, y in _DATE_MDY_RE.findall(query_text):
        m_i, d_i = int(p1), int(p2)
        if 1 <= m_i <= 12 and 1 <= d_i <= 31:
            spans[f"{int(y):04d}-{m_i:02d}-{d_i:02d}"] = (True, 1)
        if 1 <= d_i <= 12 and 1 <= m_i <= 31:
            spans[f"{int(y):04d}-{d_i:02d}-{m_i:02d}"] = (True, 1)

    toks = _TOKEN_RE.findall(query_text)
    toks_low = [t.lower() for t in toks]
    n = len(toks)
    for w in range(1, 5):
        for i in range(0, n - w + 1):
            sub_raw = toks[i : i + w]
            sub_low = toks_low[i : i + w]
            if w == 1:
                t_raw, t_low = sub_raw[0], sub_low[0]
                if len(t_low) < 2 or _is_pure_number_str(t_low):
                    continue

                is_proper = t_raw[0].isupper() or ("-" in t_raw) or any(ch.isdigit() for ch in t_raw)
                if t_low in _STOPWORDS:
                    continue
                if not is_proper and t_low in _UNQUOTED_1GRAM_BAN:
                    continue
                if len(t_low) < 3 and not is_proper:
                    continue
                span = t_raw
            else:
                if all(t in _STOPWORDS for t in sub_low):
                    continue
                if sub_low[0] in _STOPWORDS or sub_low[-1] in _STOPWORDS:
                    continue
                span = " ".join(sub_raw)
            if span not in spans:
                spans[span] = (False, w)

    out = [(s, meta[0], meta[1]) for s, meta in spans.items()]
    return out, toks_low


def link_question(
    idx: DBValueIndex,
    question: str,
    evidence: str,
    candidate_cols: set[tuple[str, str]] | None = None,
    top_k: int = 10,
) -> list[dict]:
    query_text = f"{question}\n{evidence}".strip()
    spans, q_toks_low = _extract_spans(query_text)
    q_tok_set = set(q_toks_low)
    cand_low = {(t.lower(), c.lower()) for (t, c) in (candidate_cols or set())}

    best_by_entry: dict[tuple[str, str, str], dict] = {}

    def record_hit(
        tbl: str, col: str, raw: str, base_score: float, tier: int, matched_span: str, quoted: bool
    ) -> None:

        score = base_score
        col_toks = set(re.findall(r"[a-z0-9]+", col.lower()))
        if col_toks & q_tok_set:
            score += 0.04
        if (tbl.lower(), col.lower()) in cand_low:
            score += 0.04
        key = (tbl, col, raw)
        prev = best_by_entry.get(key)
        if prev is None or score > prev["score"]:
            best_by_entry[key] = {
                "tbl": tbl,
                "col": col,
                "val": raw,
                "score": round(score, 4),
                "tier": tier,
                "span": matched_span,
                "quoted": quoted,
            }

    for span, is_quoted, nw in spans:
        nspan = norm_str(span)
        if not nspan or _is_pure_number_str(nspan):
            continue

        hits1 = idx.exact_map.get(nspan)
        if hits1:
            if is_quoted or nw >= 2 or len(hits1) <= 8 or span[0].isupper():
                base = 1.00 + 0.05 * min(nw, 4) + (0.15 if is_quoted else 0.0)
                if span == hits1[0][2]:
                    base += 0.02
                for tbl, col, raw in hits1[:12]:
                    record_hit(tbl, col, raw, base, 1, span, is_quoted)

        sp = stem_phrase(span)
        if sp:
            hits2 = idx.stem_map.get(sp)
            if hits2 and (is_quoted or nw >= 2 or len(hits2) <= 6):
                base = 0.88 + 0.04 * min(nw, 4) + (0.12 if is_quoted else 0.0)
                for tbl, col, raw in hits2[:8]:
                    if norm_str(raw) != nspan:
                        record_hit(tbl, col, raw, base, 2, span, is_quoted)

        if len(nspan) >= 5 or is_quoted:
            stoks = [t for t in re.findall(r"[a-z0-9]+", nspan) if len(t) >= 3 and t not in _STOPWORDS]

            cand_entries: dict[tuple[str, str, str], str] = {}
            for st in stoks:
                for tbl, col, raw, nval in idx.tok_inv.get(st, []):
                    cand_entries[(tbl, col, raw)] = nval
                stem_st = stem_word(st)
                if stem_st != st and len(stem_st) >= 3:
                    for tbl, col, raw, nval in idx.tok_inv.get(stem_st, []):
                        cand_entries[(tbl, col, raw)] = nval

            if not cand_entries and (is_quoted or (nw >= 1 and span[0].isupper() and len(nspan) >= 5)):
                pref = nspan[:4]
                for tbl, col, raw, nval in idx.all_short_entries:
                    if nval.startswith(pref):
                        cand_entries[(tbl, col, raw)] = nval

            if cand_entries:
                is_date_span = bool(_ISO_DATE_VAL_RE.match(nspan))
                scored_cands = []
                for (tbl, col, raw), nval in cand_entries.items():
                    if nval == nspan:
                        continue

                    if is_date_span or _ISO_DATE_VAL_RE.match(nval):
                        if nval.startswith(nspan):
                            sc = 0.86 + (0.05 if is_quoted else 0.0)
                            scored_cands.append((sc, 2, tbl, col, raw))
                        continue

                    if (
                        len(nspan) >= 5
                        and (nw >= 2 or is_quoted or span[0].isupper())
                        and len(nval) <= len(nspan) + 40
                        and re.search(rf"(^|[^a-z0-9]){re.escape(nspan)}([^a-z0-9]|$)", nval)
                    ):
                        sc = 0.86 + 0.03 * min(nw, 3) + (0.10 if is_quoted else 0.0)
                        scored_cands.append((sc, 2, tbl, col, raw))
                        continue
                    if abs(len(nval) - len(nspan)) <= 12:
                        ratio = difflib.SequenceMatcher(None, nspan, nval).ratio()
                        if ratio >= 0.80:
                            sc = 0.70 + 0.16 * ratio + (0.10 if is_quoted else 0.0)
                            scored_cands.append((sc, 3, tbl, col, raw))
                scored_cands.sort(key=lambda x: -x[0])
                for sc, tier, tbl, col, raw in scored_cands[:6]:
                    record_hit(tbl, col, raw, sc, tier, span, is_quoted)

    ranked = sorted(best_by_entry.values(), key=lambda d: (-d["score"], d["tier"], len(d["val"])))
    out = []
    col_counts: dict[tuple[str, str], int] = defaultdict(int)
    for item in ranked:
        ck = (item["tbl"], item["col"])
        if not item["quoted"] and col_counts[ck] >= 2:
            continue
        col_counts[ck] += 1
        out.append(item)
        if len(out) >= top_k:
            break
    return out


def parse_candidate_cols_from_prompt(prompt_text: str) -> set[tuple[str, str]]:

    cols = set()
    cur_tbl = None
    for line in prompt_text.splitlines():
        s = line.strip()
        if s.startswith("# Table:"):
            cur_tbl = s.split(":", 1)[1].strip()
        elif cur_tbl and s.startswith("(") and ":" in s:
            cname = s[1:].split(":", 1)[0].strip().strip("`")
            cols.add((cur_tbl, cname))
    return cols


_GRADE_SPAN_K_RE = re.compile(
    r"\bkindergarten\s+(?:to|through|-)\s+(\d{1,2})(?:st|nd|rd|th)?\s+grade\b", re.I
)


_GRADE_SPAN_NUM_RE = re.compile(
    r"\bgrades?\s+(\d{1,2})(?:st|nd|rd|th)?\s+(?:to|through|-)\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I
)


_TIME_ZERO_RE = re.compile(r"\b0:0?(\d+):(\d{2}(?:\.\d+)?)\b")


def _clean_desc_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _load_db_csv_descriptions(db_sqlite_path: Path) -> dict[tuple[str, str], str]:

    desc_dir = db_sqlite_path.parent / "database_description"
    if not desc_dir.exists():
        return {}
    out: dict[tuple[str, str], str] = {}
    for csv_path in sorted(desc_dir.glob("*.csv")):
        tbl_low = csv_path.stem.strip().lower()
        try:
            with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if not row:
                        continue

                    nrow = {str(k).strip().lower(): (v or "") for k, v in row.items() if k is not None}
                    orig = _clean_desc_text(nrow.get("original_column_name", ""))
                    if not orig:
                        continue
                    cname = _clean_desc_text(nrow.get("column_name", ""))
                    cdesc = _clean_desc_text(nrow.get("column_description", ""))
                    vdesc = _clean_desc_text(nrow.get("value_description", ""))

                    parts = []
                    for piece in (cdesc, vdesc):
                        if not piece:
                            continue
                        pl = piece.lower()
                        if pl in (orig.lower(), cname.lower()):
                            continue
                        if any(pl == p.lower() or pl in p.lower() for p in parts):
                            continue
                        parts.append(piece)
                    combined = "; ".join(parts)
                    if len(combined) > 90:
                        combined = combined[:87].rstrip() + "..."
                    if combined:
                        out[(tbl_low, orig.lower())] = combined
        except Exception:
            continue
    return out


def _extract_lowcard_enums(
    db_profile: dict, db_cache: dict[str, list[str]]
) -> list[tuple[str, str, str, set[str]]]:

    out: list[tuple[str, str, str, set[str]]] = []
    cols_prof = (db_profile or {}).get("columns", {})
    for key, vals in db_cache.items():
        tbl, col = key.split("\t", 1)
        prof = cols_prof.get(key, {})
        is_low = prof.get("is_enum", False) or (1 <= len(vals) <= 30)
        if not is_low or len(vals) > 30:
            continue
        for raw in vals:
            r = str(raw).strip()
            if len(r) < 2 or _is_pure_number_str(r):
                continue
            vstems = {
                stem_word(t)
                for t in re.findall(r"[a-z0-9]+", r.lower())
                if len(t) >= 2 and t not in _STOPWORDS
            }
            if vstems:
                out.append((tbl, col, r, vstems))
    return out


def link_question_v2(
    idx: DBValueIndex,
    lowcard_enums: list[tuple[str, str, str, set[str]]],
    question: str,
    evidence: str,
    candidate_cols: set[tuple[str, str]] | None = None,
    top_k: int = 12,
) -> list[dict]:

    base_hits = link_question(idx, question, evidence, candidate_cols=candidate_cols, top_k=top_k)
    best_by_entry: dict[tuple[str, str, str], dict] = {
        (h["tbl"], h["col"], h["val"]): dict(h) for h in base_hits
    }

    query_text = f"{question}\n{evidence}".strip()
    q_toks = re.findall(r"[a-z0-9]+", query_text.lower())
    q_stems = {stem_word(t) for t in q_toks if len(t) >= 2 and t not in _STOPWORDS}
    cand_low = {(t.lower(), c.lower()) for (t, c) in (candidate_cols or set())}

    def record_t4(tbl: str, col: str, raw: str, base_score: float, span: str, quoted: bool) -> None:
        score = base_score
        col_stems = {stem_word(t) for t in re.findall(r"[a-z0-9]+", col.lower()) if len(t) >= 2}
        if col_stems & q_stems:
            score += 0.04
        if (tbl.lower(), col.lower()) in cand_low:
            score += 0.04
        key = (tbl, col, raw)
        prev = best_by_entry.get(key)
        if prev is None or score > prev["score"]:
            best_by_entry[key] = {
                "tbl": tbl,
                "col": col,
                "val": raw,
                "score": round(score, 4),
                "tier": 4,
                "span": span,
                "quoted": quoted,
            }

    syn_spans: list[str] = []
    for m in _GRADE_SPAN_K_RE.finditer(query_text):
        syn_spans.append(f"K-{int(m.group(1))}")
    for m in _GRADE_SPAN_NUM_RE.finditer(query_text):
        syn_spans.append(f"{int(m.group(1))}-{int(m.group(2))}")
    for sp in syn_spans:
        hits = idx.exact_map.get(norm_str(sp), [])
        for tbl, col, raw in hits[:6]:
            record_t4(tbl, col, raw, 1.15, sp, True)

    for m in _TIME_ZERO_RE.finditer(query_text):
        pref = f"{int(m.group(1))}:{m.group(2)}".lower()
        orig_s = m.group(0)
        matched_t = []
        for tbl, col, raw, nval in idx.all_short_entries:
            if nval == pref or nval.startswith(pref):
                matched_t.append((tbl, col, raw, 0.98 if nval == pref else 0.92))
        matched_t.sort(key=lambda x: (-x[3], len(x[2])))
        for tbl, col, raw, sc in matched_t[:4]:
            record_t4(tbl, col, raw, sc, orig_s, True)

    for tbl, col, raw, vstems in lowcard_enums:
        inter = q_stems & vstems
        if not inter:
            continue
        cov = len(inter) / len(vstems)
        if cov < 0.50:
            continue
        col_stems = {stem_word(t) for t in re.findall(r"[a-z0-9]+", col.lower()) if len(t) >= 2}
        if len(inter) == 1:
            single = next(iter(inter))
            if len(vstems) > 1:
                continue
            if (single in _UNQUOTED_1GRAM_BAN) and not (col_stems & q_stems):
                continue
        jacc = len(inter) / max(1, len(vstems))
        sc = 0.85 + 0.05 * jacc
        record_t4(tbl, col, raw, sc, " ".join(sorted(inter)), False)

    ranked = sorted(best_by_entry.values(), key=lambda d: (-d["score"], d["tier"], len(d["val"])))
    out = []
    col_counts: dict[tuple[str, str], int] = defaultdict(int)
    for item in ranked:
        ck = (item["tbl"], item["col"])
        if not item["quoted"] and col_counts[ck] >= 2:
            continue
        col_counts[ck] += 1
        out.append(item)
        if len(out) >= top_k:
            break
    return out
