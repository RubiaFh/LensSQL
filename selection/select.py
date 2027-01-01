"""Select queries for BIRD or a Spider split prepared with preprocessing.spider."""
import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from lenssql.data import emit, records
from lenssql.ranking import calibration, check_input, choose, needs_verification
from lenssql.versions import POLICY_VERSION, ROUTING_THRESHOLD, SHORTLIST_SIZE, VERIFIER


def inputs_and_scores(rows, inputs, scores, adapter_id):
    by_id = {r["sample_id"]: r for r in rows}
    required = set()
    for r in rows:
        if not needs_verification(r["clusters"], r["tau"]):
            if r["over_length"]:
                raise ValueError("Length skip on unverified question")
            continue
        pairs = set(itertools.combinations(range(len(r["clusters"])), 2))
        for a, b in r["over_length"]:
            if (a, b) not in pairs:
                raise ValueError("Invalid omitted pair")
            pairs.remove((a, b))
        for i, j in pairs:
            required.update([(r["sample_id"], i, j), (r["sample_id"], j, i)])
    expected = {}
    for rec in records(inputs):
        check_input(rec)
        sid, i, j = rec["sample_id"], rec["i"], rec["j"]
        key = sid, i, j
        if key not in required:
            raise ValueError(f"Unexpected or duplicate input {key}")
        opts = by_id[sid]["clusters"]
        if rec.get("as_of") != by_id[sid].get("as_of"):
            raise ValueError("Pair and shortlist clocks differ")
        if rec["result_hashes"] != [opts[i]["hash"], opts[j]["hash"]]:
            raise ValueError("Stale shortlist")
        required.remove(key)
        expected[key] = rec["input_hash"]
    if required:
        raise ValueError(f"{len(required)} missing verifier inputs")
    result = defaultdict(dict)
    for rec in records(scores):
        sid, i, j = rec["sample_id"], rec["i"], rec["j"]
        key = sid, i, j
        if (key not in expected or rec.get("adapter_id") != adapter_id
                or rec.get("prompt_version") != VERIFIER
                or rec.get("policy_version") != POLICY_VERSION
                or rec.get("input_hash") != expected[key] or not math.isfinite(rec["diff"])):
            raise ValueError(f"Stale, duplicate or invalid verifier score {key}")
        del expected[key]
        result[sid][i, j] = rec["diff"]
    if expected:
        raise ValueError(f"{len(expected)} missing verifier scores")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True, help="Directional scores from selection.score")
    parser.add_argument("--calibration", type=Path, required=True, help="Verifier best_adapter/calibration.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", choices=["bird", "spider"], default="bird")
    args = parser.parse_args()
    rows = sorted(records(args.pairs / "clusters.jsonl"), key=lambda r: r["question_id"])
    if not rows or any(len(rows) != len({r[k] for r in rows}) for k in ("question_id", "sample_id")):
        raise ValueError("Empty or duplicate sample IDs")
    # Pair construction records whether routing was enabled.
    tau = rows[0]["tau"]
    as_of = rows[0].get("as_of")
    for r in rows:
        if (r.get("policy_version") != POLICY_VERSION or r["cutoff"] != SHORTLIST_SIZE
                or len(r["clusters"]) > SHORTLIST_SIZE or r["tau"] != tau or r.get("as_of") != as_of
                or tau not in (None, ROUTING_THRESHOLD)):
            raise ValueError("Incompatible shortlist run")
    stamp = calibration(args.calibration)
    sigma = stamp["sigma"]
    logits = inputs_and_scores(rows, args.pairs / "pairs.jsonl", args.scores, stamp["adapter_id"])
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    official, queries = {}, []
    used, competitive, unresolved = 0, 0, 0
    with (args.out / "predictions.jsonl").open("w", encoding="utf8") as f:
        for row in rows:
            sid, db, qid = row["sample_id"], row["db_id"], row["question_id"]
            opts = row["clusters"]
            pred, scores = choose(opts, logits.get(sid, {}), sigma, tau)
            verify = needs_verification(opts, tau)
            competitive += len(opts) >= 2
            if verify:
                used += len(logits.get(sid, {}))
            unresolved += pred is None
            sql = "" if pred is None else opts[pred]["rep_sql"]
            official[str(qid)] = sql + "\t----- bird -----\t" + db
            queries.append(sql.replace("\r", " ").replace("\n", " ").replace("\t", " "))
            emit(f, dict(question_id=qid, db_id=db, sample_id=sid, prediction=sql,
                         selected_index=pred, scores=scores, verification_requested=verify, as_of=as_of))
    if args.format == "bird":
        (args.out / "predict_dev.json").write_text(json.dumps(official, ensure_ascii=False), encoding="utf8")
    else:
        (args.out / "pred.sql").write_text("\n".join(queries) + "\n", encoding="utf8")
    run = dict(as_of=as_of, policy_version=POLICY_VERSION, adapter_id=stamp["adapter_id"], tau=tau,
               shortlist_size=SHORTLIST_SIZE, sigma=sigma, questions=len(rows),
               competitive=competitive, unresolved=unresolved, score_rows_used=used)
    (args.out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf8")
    print(json.dumps(run))


if __name__ == "__main__":
    main()
