from __future__ import annotations

import json
import re
from typing import Dict, List, Tuple

STOP = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "for",
    "to",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "who",
    "whose",
    "how",
    "many",
    "much",
    "list",
    "show",
    "name",
    "give",
    "find",
    "all",
    "by",
    "with",
    "from",
    "at",
    "on",
    "as",
    "that",
    "than",
    "more",
    "less",
    "most",
    "least",
    "between",
    "each",
    "per",
    "its",
    "his",
    "her",
    "their",
    "please",
    "me",
    "top",
    "over",
    "under",
    "not",
    "no",
    "do",
    "does",
    "did",
    "can",
    "could",
    "has",
    "have",
    "had",
    "it",
    "be",
    "been",
    "being",
    "number",
    "total",
    "average",
    "rank",
    "order",
    "sorted",
    "descending",
    "ascending",
    "rate",
    "ratio",
    "percentage",
    "percent",
    "year",
    "date",
}


TOK = re.compile(r"[a-z0-9]+")


def norm(s) -> str:
    return (s or "").strip().lower()


class Metadata:
    def __init__(self, schemas_path: str):
        with open(schemas_path, encoding="utf-8") as source:
            schemas = json.load(source)
        self.tbl_cols: Dict[str, Dict[str, set]] = {}
        self.fk_adj: Dict[str, Dict[str, set]] = {}
        self.fk_set: Dict[str, set] = {}
        self.pk_set: Dict[str, set] = {}
        self.col_desc: Dict[Tuple[str, str, str], str] = {}
        for db, tables in schemas.items():
            tc, adj, fs, ps = {}, {}, set(), set()
            for t in tables:
                tl = norm(t.get("original_table_name") or t.get("table_name"))
                cs = {}
                for c in t.get("columns", []):
                    cn = norm(c.get("original_column_name") or c.get("col"))
                    if cn:
                        cs[cn] = c
                        self.col_desc[(db, tl, cn)] = norm(c.get("description") or "")
                tc[tl] = set(cs)
                for k in t.get("primary_keys") or []:
                    if norm(k) in cs:
                        ps.add((tl, norm(k)))
                for fk in t.get("foreign_keys") or []:
                    fc = norm(fk.get("column"))
                    rt = norm(fk.get("referenced_table"))
                    rc = norm(fk.get("referenced_column"))
                    if fc in cs:
                        fs.add((tl, fc))
                    if rc in tc.get(rt, set()):
                        fs.add((rt, rc))
                    if fc and rt:
                        adj.setdefault(tl, set()).add(rt)
                        adj.setdefault(rt, set()).add(tl)
            self.tbl_cols[db], self.fk_adj[db] = tc, adj
            self.fk_set[db], self.pk_set[db] = fs, ps

    def neighbors(self, db: str, tabs: set) -> set:
        nbr = set()
        for t in tabs:
            nbr |= self.fk_adj.get(db, {}).get(t, set())
        return nbr - tabs


def case_candidates(case_info: Dict, meta: Metadata) -> List[Tuple[str, str]]:

    db = case_info["db_id"]
    tabs, pcols = case_info["tabs"], case_info["pcols"]
    nbr = meta.neighbors(db, tabs)
    cand = (
        set(pcols)
        | {(t, c) for t in tabs for c in meta.tbl_cols.get(db, {}).get(t, set())}
        | {(t, c) for t in nbr for c in meta.tbl_cols.get(db, {}).get(t, set())}
    )
    return sorted(cand)


def literals_of(q: str, ev: str) -> List[str]:
    text = norm(q) + " . " + norm(ev)
    lits = set()
    for m in re.findall(r"'([^']+)'", text):
        s = m.strip()
        if 1 < len(s) < 60:
            lits.add(norm(s))
    for m in re.findall(r"\b\d{2,}(?:\.\d+)?\b", q or ""):
        lits.add(m)
    tks = TOK.findall(norm(text))
    for n in (2, 3, 4):
        for i in range(len(tks) - n + 1):
            if tks[i] in STOP or tks[i + n - 1] in STOP:
                continue
            gram = " ".join(tks[i : i + n])
            if len(gram) >= 3:
                lits.add(gram)
    return [l for l in lits if len(l) >= 3][:60]
