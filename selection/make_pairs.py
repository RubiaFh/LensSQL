import argparse
import hashlib
import itertools
import json
import time
from contextlib import ExitStack, closing
from pathlib import Path

from tokenizers import Tokenizer

from lenssql.data import emit, read, records
from lenssql.execution import _exec_exact
from lenssql.runtime import clock_option
from lenssql.pairs import (
    Encoder,
    execute,
    load_draws,
    shortlist,
    training_pairs,
)
from lenssql.ranking import fingerprint, needs_verification
from lenssql.versions import INDEPENDENT, FOLD_VERSION, MERGED_VERSION, POLICY_VERSION, ROUTING_THRESHOLD, SHORTLIST_SIZE
from preprocessing.prepare import db_groups


def main():
    ap = argparse.ArgumentParser(description="Prepare ordered verifier inputs for training or selection.")
    ap.add_argument("split", choices=["train", "dev"])
    ap.add_argument("--bird", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--draws", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--validation-dbs", nargs="+", help="Training databases to reserve for verifier validation"
    )
    ap.add_argument("--route", action="store_true", help="Skip strongly supported leaders before scoring")
    ap.add_argument("--merged", type=Path, help="Independent Base clusters from training.merged_base")
    ap.add_argument("--quarantine", type=Path, help="Training sample IDs with unresolved supervision")
    clock_option(ap)
    ap.add_argument("--random-cache", type=Path, help="Local, private directory for random SQL results")
    args = ap.parse_args()
    if args.split == "train" and args.route:
        ap.error("Consensus routing is an inference setting")
    tau = ROUTING_THRESHOLD if args.route else None
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Use a fresh output directory")
    train = args.split == "train"
    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    root = args.bird / args.split
    dataset = read(root / "dataset.json")["dataset"] if (root / "dataset.json").exists() else "bird"
    if not train and (args.merged or args.quarantine):
        ap.error("Additional supervision is only accepted during training")
    merged = {}
    if args.merged:
        for r in records(args.merged):
            sid = r["sample_id"]
            if (r.get("version") != MERGED_VERSION or r.get("sources") != INDEPENDENT or sid in merged
                    or r.get("as_of") != args.as_of or not sid.startswith(r["db_id"] + "::")):
                raise ValueError("Incompatible or duplicate independent pool")
            merged[sid] = r["clusters"]
    excluded = read(args.quarantine) if args.quarantine else []
    if not isinstance(excluded, list) or any(not isinstance(k, str) for k in excluded):
        ap.error("--quarantine must be a JSON array of training IDs")
    hold = set(excluded)
    if train and not args.merged:
        print("Fresh Base only. Supply --merged to include the independent training pool.", flush=True)
    schemas = {r["db_id"]: r for r in read(root / f"{args.split}_tables.json")}
    split = read(args.inputs / "folds.json") if train else {}
    validation = set(args.validation_dbs or [])
    if train and (not validation or not validation < set(schemas)):
        ap.error("Provide a nonempty proper subset of BIRD training databases with --validation-dbs")
    if not train and validation:
        ap.error("--validation-dbs only applies to training")
    contexts, draws = {}, {}
    if train:
        if split.get("version") != FOLD_VERSION or set(split["A"]) & set(split["B"]):
            raise ValueError("Training fold overlap")
    else:
        all_ids = {r["db_id"] + "::" + str(r["question_id"]) for r in read(root / "dev.json")}
    for part in ["A", "B"] if train else [""]:
        entries = list(records(args.inputs / part / "context.jsonl"))
        sids = {ctx["sample_id"] for ctx in entries}
        if len(sids) != len(entries) or sids & contexts.keys() or not sids:
            raise ValueError("Empty or duplicate contexts")
        if train and sids != set(split[part]):
            raise ValueError("Fold mismatch")
        if not train and not sids.issubset(all_ids):
            raise ValueError("Expected BIRD-dev inputs")
        if any(ctx["source"] != args.split or (("target_SQL" in ctx) != train) for ctx in entries):
            raise ValueError("Incompatible context split")
        contexts.update({ctx["sample_id"]: ctx for ctx in entries})
        draws.update(load_draws(args.draws / part, entries, args.split, dataset))
    if train:
        if args.merged and not merged.keys() & contexts.keys():
            ap.error("The independent pool does not cover the supplied training inputs")
        contexts = {sid: contexts[sid] for sid in sorted(contexts)
                    if sid not in hold or contexts[sid]["db_id"] in validation}
        available = {row["db_id"] for row in contexts.values()}
        if not validation < available:
            ap.error("Validation databases must be a proper subset of the retained training databases")
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        events = stack.enter_context((args.out / "execution.jsonl").open("x", encoding="utf8"))
        settings = dict(as_of=args.as_of, random_cache=args.random_cache is not None,
                        policy_version=POLICY_VERSION, dataset=dataset, split=args.split)
        (args.out / "execution.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
        keys = (
            ["proposed", "validation", "review"]
            if train
            else ["pairs", "clusters"]
        )
        files = {
            k: stack.enter_context((args.out / (k + ".jsonl")).open("w", encoding="utf8")) for k in keys
        }
        processed = 0
        start = time.monotonic()
        for db, items in db_groups(contexts.values()).items():
            with closing(Encoder(root / (args.split + "_databases"), schemas[db], tok,
                                 as_of=args.as_of, events=events, random_cache=args.random_cache)) as encoder:
                for _, ctx in items:
                    sid = ctx["sample_id"]
                    encoder.runtime.begin(sid)
                    cache = {"stats": {}, "execution": {}}
                    data = execute(encoder.conn, draws[sid])
                    if train:
                        state, gold, n, _ = _exec_exact(encoder.conn, ctx["target_SQL"], 30, reference=True)
                        if state == "ok" and n > 0:
                            options, pairs = training_pairs(data, gold, db in validation, merged.get(sid, ()))
                            file = files["validation" if db in validation else "proposed"]
                            for row in encoder.directions(ctx, options, pairs, cache, training=True):
                                if db not in validation:
                                    i, j = sorted([row["i"], row["j"]])
                                    review = dict(
                                        pair_id=row["base_pair_id"],
                                        question=ctx["question"],
                                        evidence=ctx["evidence"],
                                        db_id=db,
                                        reference=ctx["target_SQL"],
                                        match=options[i]["rep_sql"],
                                        alternative=options[j]["rep_sql"],
                                    )
                                    key = hashlib.sha256(
                                        json.dumps(review, sort_keys=True).encode()
                                    ).hexdigest()
                                    row["review_id"] = key
                                    if row["orient"] == 0:
                                        emit(
                                            files["review"],
                                            dict(review, review_id=key, approved=False),
                                        )
                                row["as_of"] = args.as_of
                                emit(file, row)
                    else:
                        options = shortlist(data, dataset)
                        skipped = []
                        if needs_verification(options, tau):
                            pairs = list(itertools.combinations(range(len(options)), 2))
                            seen = set()
                            for row in encoder.directions(ctx, options, pairs, cache):
                                i, j = row["i"], row["j"]
                                seen.add((i, j))
                                row.update(policy_version=POLICY_VERSION, as_of=args.as_of,
                                           result_hashes=[options[i]["hash"], options[j]["hash"]])
                                row["input_hash"] = fingerprint(row)
                                emit(files["pairs"], row)
                            skipped = [[i, j] for i, j in pairs if (i, j) not in seen]
                        emit(files["clusters"], dict(
                            sample_id=sid, db_id=db, question_id=ctx["question_id"],
                            clusters=options, policy_version=POLICY_VERSION, as_of=args.as_of,
                            cutoff=SHORTLIST_SIZE, tau=tau, over_length=skipped,
                        ))
                    processed += 1
                    if processed % 10 == 0 or processed == len(contexts):
                        print(
                            f"{processed}/{len(contexts)} ETA {(time.monotonic() - start) * (len(contexts) - processed) / processed:.1f}s",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
