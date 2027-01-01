"""Single-database execution accuracy using the upstream Spider execution matcher."""
import argparse
import json
import sys
import time
from pathlib import Path

from lenssql.data import checked_db, emit, read, records
from lenssql.execution import connect
from lenssql.runtime import clock_option, Execution


class ReadOnlySQLite:
    """Use the project's restricted connection only within the upstream executor."""

    def __init__(self, original, as_of=None):
        self.as_of = as_of
        self.original = original

    def connect(self, db):
        return connect(Path(db), runtime=Execution(db, as_of=self.as_of))

    def __getattr__(self, key):
        return getattr(self.original, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Output of preprocessing.spider")
    parser.add_argument("--evaluator", type=Path, required=True, help="Trusted test-suite-sql-eval checkout")
    parser.add_argument("--gold", type=Path, required=True, help="Gold SQL<TAB>db_id, in input order")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    clock_option(parser)
    args = parser.parse_args()
    root = args.dataset / "dev"
    questions = read(root / "dev.json")
    rows = list(records(args.predictions))
    clocks = {r.get("as_of") for r in rows if "as_of" in r}
    if clocks and (clocks != {args.as_of} or any("as_of" not in r for r in rows)):
        parser.error("Prediction clock differs from the requested evaluation clock")
    index = {r["question_id"]: r for r in rows}
    lines = args.gold.read_text(encoding="utf-8-sig").splitlines()
    if (not questions or len(questions) != len(lines) or len(lines) != len(rows)
            or set(index) != set(range(len(questions)))):
        raise ValueError("Require one aligned reference and prediction per question")
    tasks = []
    for qid, (q, line) in enumerate(zip(questions, lines)):
        gold, db = line.rsplit("\t", 1)
        db = checked_db(db.strip())
        pred = index[qid]
        if (q["question_id"] != qid or db != q["db_id"] or db != pred["db_id"]
                or pred["sample_id"] != f"{db}::{qid}" or not gold.strip()):
            raise ValueError(f"Gold or prediction not aligned at row {qid}")
        path = root / "dev_databases" / db / (db + ".sqlite")
        if not path.is_file() or [p for p in path.parent.iterdir() if ".sqlite" in p.name] != [path]:
            raise ValueError(f"Single-database evaluation requires exactly {path}")
        sql = pred["prediction"].replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
        tasks.append((path, sql, gold.strip()))
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh output directory")
    sys.path.insert(0, str(args.evaluator.resolve()))
    import exec_eval
    if Path(exec_eval.__file__).resolve() != (args.evaluator / "exec_eval.py").resolve():
        raise ImportError("Unexpected Spider evaluator")
    args.out.mkdir(parents=True, exist_ok=True)
    start, correct = time.monotonic(), 0
    sqlite = exec_eval.sqlite3
    exec_eval.sqlite3 = ReadOnlySQLite(sqlite, args.as_of)
    try:
        with (args.out / "verdicts.jsonl").open("w", encoding="utf8") as f:
            for qid, (db, pred, gold) in enumerate(tasks):
                # Match evaluation.py's prediction normalization and exec flags.
                ok = bool(pred) and bool(exec_eval.eval_exec_match(
                    str(db), pred.replace("value", "1"), gold, False, False, False
                ))
                correct += int(ok)
                emit(f, dict(question_id=qid, db_id=questions[qid]["db_id"], correct=ok))
                done = qid + 1
                if done % 25 == 0 or done == len(tasks):
                    eta = (time.monotonic() - start) * (len(tasks) - done) / done
                    print(f"{done}/{len(tasks)} ETA {eta:.1f}s", flush=True)
    finally:
        exec_eval.sqlite3 = sqlite
    report = dict(n=len(tasks), correct=correct, ex_pct=100 * correct / len(tasks), as_of=args.as_of)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
