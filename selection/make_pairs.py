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
from lenssql.pairs import (
    Encoder,
    execute,
    load_draws,
    needs_verification,
    shortlist,
    training_pairs,
)
from lenssql.versions import VERIFIERS
from preprocessing.prepare import db_groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "dev"])
    ap.add_argument("--bird", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--draws", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--validation-dbs", nargs="+", help="Training databases to reserve for verifier validation"
    )
    args = ap.parse_args()
    train = args.split == "train"
    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    root = args.bird / args.split
    schemas = {r["db_id"]: r for r in read(root / f"{args.split}_tables.json")}
    split = read(args.inputs / "folds.json") if train else {}
    validation = set(args.validation_dbs or [])
    if train and (not validation or not validation < set(schemas)):
        ap.error("Provide a nonempty proper subset of BIRD training databases with --validation-dbs")
    if not train and validation:
        ap.error("--validation-dbs only applies to training")
    contexts, draws = {}, {}
    if train:
        if set(split["A"]) & set(split["B"]):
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
        draws.update(load_draws(args.draws / part, entries))
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        keys = (
            ["q_proposed", "q_val", "c_proposed", "c_val", "review"]
            if train
            else ["q", "c", "clusters"]
        )
        files = {
            k: stack.enter_context((args.out / (k + ".jsonl")).open("w", encoding="utf8")) for k in keys
        }
        processed = 0
        start = time.monotonic()
        for db, items in db_groups(contexts.values()).items():
            with closing(Encoder(root / (args.split + "_databases"), schemas[db], tok)) as encoder:
                for _, ctx in items:
                    sid = ctx["sample_id"]
                    cache = {"stats": {}, "execution": {}}
                    data = execute(encoder.conn, draws[sid])
                    if train:
                        state, gold, n, _ = _exec_exact(encoder.conn, ctx["target_SQL"], 30)
                        if state == "ok" and n > 0:
                            for kind in VERIFIERS:
                                options, pairs = training_pairs(data, gold, kind, db in validation)
                                file = files[kind + ("_val" if db in validation else "_proposed")]
                                for row in encoder.directions(ctx, options, pairs, kind, cache, True):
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
                                    emit(file, row)
                    else:
                        options = shortlist(data)
                        emit(
                            files["clusters"],
                            dict(
                                sample_id=sid,
                                db_id=db,
                                question_id=ctx["question_id"],
                                clusters=options,
                            ),
                        )
                        if needs_verification(options):
                            pairs = list(itertools.combinations(range(len(options)), 2))
                            for kind in VERIFIERS:
                                for row in encoder.directions(ctx, options, pairs, kind, cache):
                                    emit(files[kind], row)
                    processed += 1
                    if processed % 25 == 0 or processed == len(contexts):
                        print(
                            f"{processed}/{len(contexts)} ETA {(time.monotonic() - start) * (len(contexts) - processed) / processed:.1f}s",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
