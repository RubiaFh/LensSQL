import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import GroupKFold

from lenssql.data import read
from preprocessing.rewrite_prompt import PROMPT_VERSION_V2
from preprocessing.schema import questions

from .corpus import build_withrewrite_corpus
from .features import FEATURE_NAMES, case_score_features, worst_gold_rank
from .projection import CAP, cell_values, project
from .runtime import fingerprint

VERSION = "bird-ranker-v1"


def fit(corpus):
    x, y, w, g = (corpus[k] for k in ("features", "labels", "case_weight", "groups"))
    if len(np.unique(g)) < 5:
        raise ValueError("Five distinct BIRD training databases are required")

    def classifier(seed):
        return HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1, random_state=seed
        )

    oof = np.full(len(y), np.nan, dtype=np.float32)
    start = time.monotonic()
    for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(x, y, g)):
        if len(np.unique(y[tr])) < 2 or set(g[tr]) & set(g[te]):
            raise ValueError("Invalid classifier fold")
        ranker = classifier(1200 + i).fit(x[tr], y[tr], sample_weight=w[tr])
        oof[te] = ranker.predict_proba(x[te])[:, 1]
        print(f"Fold {i + 1}/5 ETA {(time.monotonic() - start) * (4 - i) / (i + 1):.1f}s", flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete cross-fitting")
    features, targets = [], []
    for i, case in enumerate(corpus["cases"]):
        a, b = corpus["case_starts"][i : i + 2]
        if a == b:
            raise ValueError(f"No candidates for {case['key']}")
        features.append(case_score_features(oof[a:b], case))
        targets.append(worst_gold_rank(oof[a:b], case, CAP))
    budget = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.95,
        max_iter=160,
        learning_rate=0.07,
        max_leaf_nodes=15,
        l2_regularization=2.0,
        random_state=700,
    )
    budget.fit(np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32))
    model = dict(
        version=VERSION,
        names=list(FEATURE_NAMES),
        ranker=classifier(202).fit(x, y, sample_weight=w),
        budget=budget,
        train_dbs=corpus["db_names"],
    )
    return oof, model


def main():
    ap = argparse.ArgumentParser(
        description="Fit the BIRD column ranker or export BIRD-dev projections"
    )
    ap.add_argument("split", choices=["train", "dev"])
    ap.add_argument("--bird", required=True, type=Path)
    ap.add_argument("--schemas", required=True, type=Path)
    ap.add_argument("--candidates", required=True, type=Path)
    ap.add_argument("--labels", type=Path, help="Train-only labels from preprocessing.schema")
    ap.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Output on train. On dev, use only your trusted local training output",
    )
    ap.add_argument("--bge", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--width", choices=["threshold", "quantile"], default="threshold")
    args = ap.parse_args()
    train = args.split == "train"
    if train != (args.labels is not None) or (train and args.width != "threshold"):
        ap.error("Training requires --labels and threshold width. Dev must omit --labels.")
    root = args.bird / args.split
    rows = list(questions(root, args.split))
    raw = read(args.candidates)
    if len(raw) != len(rows) or any(
        r.get("prompt_version") != PROMPT_VERSION_V2
        or r.get("fingerprint") != fingerprint(x)
        or fingerprint(r) != fingerprint(x)
        for x, r in zip(rows, raw)
    ):
        raise ValueError("Retrieval file and split do not match")
    from graph.encoders import LocalBGE

    with TemporaryDirectory() as td:
        corpus = build_withrewrite_corpus(
            tag=args.split,
            base_path=args.candidates,
            gold_path=args.labels,
            schemas_path=args.schemas,
            values=cell_values(root / (args.split + "_databases"), read(args.schemas)),
            bge=LocalBGE(args.bge),
            tmp=Path(td),
        )
    if train:
        scores, model = fit(corpus)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.model)
    else:
        model = joblib.load(args.model)
        if model["version"] != VERSION or model["names"] != list(FEATURE_NAMES):
            raise ValueError("Ranker contract mismatch")
        if set(model["train_dbs"]) & set(corpus["db_names"]):
            raise ValueError("Train and dev database overlap")
        scores = model["ranker"].predict_proba(corpus["features"])[:, 1]
    tables = {s["db_id"]: s for s in read(root / (args.split + "_tables.json"))}
    head = model["budget"] if args.width == "quantile" else None
    selected = project(corpus, scores, tables, rows, train, head)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
