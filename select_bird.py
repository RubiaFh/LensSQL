import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

from lenssql.data import emit, records
from lenssql.execution import eval_policy_plusnull
from lenssql.pairs import needs_verification
from lenssql.versions import VERIFIERS


def scales(q, c):
    qv = [r["diff"] if "diff" in r else r["logit_A"] - r["logit_B"] for r in records(q)]
    cv = [r["diff"] if "diff" in r else r["logit_A"] - r["logit_B"] for r in records(c)]
    result = {"q": statistics.pstdev(qv), "c": math.sqrt(statistics.mean(z * z for z in cv))}
    if not all(math.isfinite(z) and z > 0 for z in result.values()):
        raise ValueError("Invalid validation scale")
    return result


def load_scores(source, work, groups, scale):
    terms = {}
    for kind in VERIFIERS:
        expected = set()
        for r in records(source / (kind + ".jsonl")):
            key = (r["sample_id"], r["i"], r["j"])
            if key in expected or r["prompt_version"] != VERIFIERS[kind]:
                raise ValueError("Unexpected or duplicate verifier input")
            expected.add(key)
        for r in records(work / (kind + ".jsonl")):
            sid, i, j = r["sample_id"], r["i"], r["j"]
            if (
                r["prompt_version"] != VERIFIERS[kind]
                or (sid, i, j) not in expected
                or not math.isfinite(r["diff"])
            ):
                raise ValueError(f"Incompatible {kind} scores")
            expected.remove((sid, i, j))
            group = groups[sid]
            key = sid, group[i]["hash"], group[j]["hash"]
            terms.setdefault(key, []).append(r["diff"] / scale[kind])
        if expected:
            raise ValueError(f"{len(expected)} missing {kind} scores")
    scores = {k: 1.578 * statistics.mean(v) for k, v in terms.items()}
    for sid, options in groups.items():
        if needs_verification(options):
            for a, b in itertools.permutations(options, 2):
                if (sid, a["hash"], b["hash"]) not in scores:
                    raise ValueError(f"No verifier covers a required comparison in {sid}")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument(
        "--val-q", type=Path, required=True, help="Local validation_logits.jsonl from the Q verifier"
    )
    parser.add_argument(
        "--val-c", type=Path, required=True, help="Local validation_logits.jsonl from the C verifier"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = sorted(records(args.pairs / "clusters.jsonl"), key=lambda r: r["question_id"])
    pools = {r["sample_id"]: r["clusters"] for r in rows}
    if len(rows) != len(pools) or not rows:
        raise ValueError("Duplicate or missing question IDs")
    logits = load_scores(args.pairs, args.scores, pools, scales(args.val_q, args.val_c))
    sql = eval_policy_plusnull(pools, logits, 12.0, "weighted", 0.50)["picks_sql"]
    args.out.mkdir(parents=True, exist_ok=True)
    official = {}
    with (args.out / "predictions.jsonl").open("w", encoding="utf8") as f:
        for row in rows:
            db, qid = row["db_id"], row["question_id"]
            text = sql[row["sample_id"]]
            official[str(qid)] = text + "\t----- bird -----\t" + db
            emit(f, dict(question_id=qid, db_id=db, prediction=text))
    (args.out / "predict_dev.json").write_text(
        json.dumps(official, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
