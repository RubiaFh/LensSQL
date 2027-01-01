import argparse
import json
import time
from contextlib import closing
from pathlib import Path

from lenssql.data import checked_db, emit, read, records
from lenssql.execution import connect, resolve_db
from lenssql.runtime import clock_option, Execution, query


def execute(conn, sql, timeout=30.0, *, stage="prediction"):
    if not sql or not sql.strip():
        if getattr(conn, "runtime", None) is not None:
            conn.runtime.log(stage, "", "empty_sql", fallback="no_match")
        return None
    result = query(conn, sql, stage, timeout, "no_match")
    return frozenset(result[1]) if result else None


def main():
    parser = argparse.ArgumentParser(description="Compute single-database execution accuracy on BIRD dev.")
    parser.add_argument("--bird", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    clock_option(parser)
    args = parser.parse_args()
    root = args.bird / "dev"
    data = read(root / "dev.json")
    preds = list(records(args.predictions))
    by_id = {r["question_id"]: r for r in preds}
    if (
        len(preds) != len(by_id)
        or len(data) != len(preds)
        or set(by_id) != {r["question_id"] for r in data}
    ):
        raise ValueError("A complete BIRD-dev prediction file with unique question IDs is required")
    clocks = {p.get("as_of") for p in preds if "as_of" in p}
    if clocks and (clocks != {args.as_of} or any("as_of" not in p for p in preds)):
        parser.error("Prediction clock differs from the requested evaluation clock")
    correct = 0
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        (args.out / "verdicts.jsonl").open("w", encoding="utf8") as f,
        (args.out / "execution.jsonl").open("w", encoding="utf8") as events,
    ):
        for i, row in enumerate(data, 1):
            db = checked_db(row["db_id"])
            pred = by_id[row["question_id"]]
            if pred["db_id"] != db:
                raise ValueError("Wrong database for question")
            path = resolve_db(root / "dev_databases", db)
            runtime = Execution(path, as_of=args.as_of, events=events)
            runtime.begin(db + "::" + str(row["question_id"]))
            with closing(connect(path, runtime=runtime)) as c:
                ref = execute(c, row["SQL"], stage="reference")
                answer = execute(c, pred["prediction"])
            match = ref is not None and answer == ref
            correct += int(match)
            emit(f, dict(question_id=row["question_id"], correct=match, reference_failed=ref is None))
            if i % 25 == 0 or i == len(data):
                print(
                    f"{i}/{len(data)} ETA {(time.monotonic() - start) * (len(data) - i) / i:.1f}s",
                    flush=True,
                )
    result = dict(n=len(data), correct=correct, ex_pct=100 * correct / len(data), as_of=args.as_of)
    print(result)
    (args.out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
