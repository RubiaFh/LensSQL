import argparse
import json
import time
from contextlib import closing
from pathlib import Path

from lenssql.data import checked_db, emit, read, records
from lenssql.execution import connect, resolve_db


def execute(conn, sql, timeout=30.0):
    if not sql or not sql.strip():
        return None
    end = time.monotonic() + timeout
    conn.set_progress_handler(lambda: time.monotonic() >= end, 20000)
    try:
        return frozenset(conn.execute(sql).fetchall())
    except Exception:
        return None
    finally:
        conn.set_progress_handler(None, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bird", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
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
    correct = 0
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "verdicts.jsonl").open("w", encoding="utf8") as f:
        for i, row in enumerate(data, 1):
            db = checked_db(row["db_id"])
            pred = by_id[row["question_id"]]
            if pred["db_id"] != db:
                raise ValueError("Wrong database for question")
            with closing(connect(resolve_db(root / "dev_databases", db))) as c:
                ref = execute(c, row["SQL"])
                answer = execute(c, pred["prediction"])
            match = ref is not None and answer == ref
            correct += int(match)
            emit(f, dict(question_id=row["question_id"], correct=match, reference_failed=ref is None))
            if i % 25 == 0 or i == len(data):
                print(
                    f"{i}/{len(data)} ETA {(time.monotonic() - start) * (len(data) - i) / i:.1f}s",
                    flush=True,
                )
    result = dict(n=len(data), correct=correct, ex_pct=100 * correct / len(data))
    print(result)
    (args.out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
