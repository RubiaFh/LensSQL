"""Materialize the independent unadapted Base pool from 16 direct and 8 reasoning draws."""

import argparse
import json
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from lenssql.data import checked_db, emit, records
from lenssql.execution import connect, resolve_db, extract_sql
from lenssql.versions import MERGED_VERSION, INDEPENDENT
from lenssql.runtime import clock_option, Execution, query


def result(conn, sql, timeout, *, target=False):
    output = query(conn, sql, "merged_target" if target else "merged_candidate", timeout,
                   "skip_question" if target else "discard_candidate", sample=not target)
    if output is None:
        return None
    cols, rows = output
    return frozenset(rows), cols, len(rows), [list(r) for r in rows[:5]]


def merge(conn, target, queries):
    gold = result(conn, target, 15, target=True)
    if not gold or not gold[2]:
        return []
    by_set, seen = defaultdict(list), {}
    hits = 0
    deadline = time.monotonic() + 20
    for i, sql in enumerate(queries):
        if not sql.strip():
            continue
        if sql not in seen:
            if time.monotonic() <= deadline:
                seen[sql] = result(conn, sql, 5)
            else:
                seen[sql] = None
                if getattr(conn, "runtime", None) is not None:
                    conn.runtime.log("merged_candidate", sql, "budget_exhausted", fallback="discard_candidate")
        execution = seen[sql]
        if execution and execution[2]:
            if i < 16:
                hits += execution[0] == gold[0]
            by_set[execution[0]].append(sql)
    if hits > 14:
        return []
    out = []
    for fset, members in sorted(by_set.items(), key=lambda kv: -len(kv[1]))[:6]:
        count = Counter(members)
        rep = min(count, key=lambda s: (-count[s], len(s)))
        _, cols, n, preview = seen[members[0]]
        out.append(dict(rank=len(out), votes=len(members), nrows=n, cols=cols, preview=preview,
                        is_correct=fset == gold[0], rep_sql=rep))
    return out


def samples(path, version, count):
    seen = set()
    for row in records(path):
        sid = row["sample_id"]
        if row.get("prompt_version") != version or sid in seen or len(row["samples"]) != count:
            raise ValueError(f"Invalid unadapted sample block {sid}")
        seen.add(sid)
        ordered = sorted(row["samples"], key=lambda s: s["k"])
        if [s["k"] for s in ordered] != list(range(count)):
            raise ValueError(f"Unexpected sample order for {sid}")
        yield sid, [s["sql"] if "sql" in s else extract_sql(s["content"])[0] for s in ordered]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("direct", "reasoning", "contexts", "databases", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--quarantine", type=Path, help="Exclude unresolved training IDs")
    clock_option(p)
    p.add_argument("--random-cache", type=Path, help="Private directory for random SQL results")
    args = p.parse_args()
    excluded = json.loads(args.quarantine.read_text(encoding="utf8")) if args.quarantine else []
    if not isinstance(excluded, list) or any(not isinstance(k, str) for k in excluded):
        p.error("--quarantine must be a JSON array of training IDs")
    exclude = set(excluded)
    direct = dict(samples(args.direct, INDEPENDENT["direct"], 16))
    reasoning = dict(samples(args.reasoning, INDEPENDENT["reason"], 8))
    contexts = {c["sample_id"]: c for c in records(args.contexts)}
    if not reasoning or not reasoning.keys() <= (direct.keys() & contexts.keys()):
        p.error("Missing source questions for the independent pool")
    start = time.monotonic()
    with (
        args.out.open("x", encoding="utf8") as out,
        Path(str(args.out) + ".events.jsonl").open("x", encoding="utf8") as events,
    ):
        for i, sid in enumerate(sorted(reasoning), 1):
            if sid in exclude:
                continue
            c = contexts[sid]
            if c["source"] != "train":
                raise ValueError("Training contexts only")
            db = checked_db(c["db_id"])
            path = resolve_db(args.databases, db)
            runtime = Execution(path, as_of=args.as_of, events=events, random_cache=args.random_cache)
            runtime.begin(sid)
            with closing(connect(path, runtime=runtime)) as conn:
                clusters = merge(conn, c["target_SQL"], direct[sid] + reasoning[sid])
            emit(out, dict(sample_id=sid, db_id=db, clusters=clusters, version=MERGED_VERSION,
                           sources=INDEPENDENT, as_of=args.as_of))
            if i % 2 == 0 or i == len(reasoning):
                print(i, len(reasoning), "ETA (s)", round((time.monotonic()-start)*(len(reasoning)-i)/i), flush=True)


if __name__ == "__main__":
    main()
