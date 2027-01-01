# Training

Use the [workspace settings](../README.md#usage) and [prepared training inputs](../preprocessing/README.md#prepare-prompts). Serve the unadapted backbone as `BASE_ID`. Choose fresh checkpoint directories.

## Prepare the List schedule

Generate one greedy response and three sampled responses per training question.

```bash
python -m generation.sample --api-base "$API" --model "$BASE_ID" \
  --input "$TRAIN/list.jsonl" --n 1 --temperature 0 --out "$RUN/greedy.jsonl"
python -m generation.sample --api-base "$API" --model "$BASE_ID" \
  --input "$TRAIN/list.jsonl" --n 3 --temperature 0.7 --out "$RUN/sampled.jsonl"
python -m training.build_schedule --inputs "$TRAIN" --bird "$BIRD" \
  --greedy "$RUN/greedy.jsonl" --sampled "$RUN/sampled.jsonl"
```

To use an existing allocation, skip sampling and pass the prior JSON schedule (`sample_ids`) and JSONL bucket records (`sample_id` and `schedule_bucket`) instead.

```bash
python -m training.build_schedule --inputs "$TRAIN" --prior "$PRIOR" --buckets "$BUCKETS"
```

Both commands write `$TRAIN/schedule.json`.

## Train List and DDL

```bash
python -m training.train_list --base "$BASE" --train "$TRAIN/train_list.jsonl" \
  --schedule "$TRAIN/schedule.json" --out "$RUN/list"
python -m training.train_ddl --base "$BASE" --train "$TRAIN/train_ddl.jsonl" \
  --out "$RUN/ddl"
```

Use `$RUN/list/best_adapter` and `$RUN/ddl/best_adapter` for [inference](../selection/README.md).

## Generate held-out candidates

```bash
python -m training.folds --train "$TRAIN"
```

The command writes `folds.json` and directories `A/` and `B/` under `$TRAIN`. Select the sampling population with optional `--eligible` (a JSON array of `db::question_id` strings) and `--contexts` (a separate prompt directory).

For each fold, train the adapters and generate the held-out candidates. Run both blocks with `F=A`, then repeat with `F=B`.

```bash
F=A
IN="$TRAIN/$F"
OUT="$RUN/folds/$F"
python -m training.train_list --base "$BASE" --train "$IN/train_list.jsonl" \
  --schedule "$IN/schedule.json" --out "$OUT/list"
python -m training.train_ddl --base "$BASE" --train "$IN/train_ddl.jsonl" --out "$OUT/ddl"
```

Serve the fold's adapters under `FOLD_LIST_ID` and `FOLD_DDL_ID`. Generate all four files for that fold before switching folds.

```bash
D="$RUN/train-draws/$F"
python -m generation.sample --api-base "$API" --input "$IN/list.jsonl" --model "$FOLD_LIST_ID" --out "$D/list.jsonl"
python -m generation.sample --api-base "$API" --input "$IN/ddl.jsonl" --model "$FOLD_DDL_ID" --out "$D/ddl.jsonl"
python -m generation.sample --api-base "$API" --input "$IN/v1.jsonl" --model "$BASE_ID" --out "$D/v1.jsonl"
python -m generation.sample --api-base "$API" --input "$IN/a.jsonl" --model "$BASE_ID" --out "$D/a.jsonl"
```

## Prepare the independent Base pool

Run once on the training prompts outside the fold directories.

```bash
python -m generation.sample --api-base "$API" --model "$BASE_ID" --input "$TRAIN/direct.jsonl" \
  --n 16 --temperature 0.7 --seed 12345 --seed-stride 1000 --max-tokens 2048 --out "$RUN/direct.jsonl"
python -m generation.sample --api-base "$API" --model "$BASE_ID" --input "$TRAIN/reason.jsonl" \
  --n 8 --temperature 0.7 --seed 12345 --max-tokens 768 --out "$RUN/reason.jsonl"
python -m training.merged_base --direct "$RUN/direct.jsonl" --reasoning "$RUN/reason.jsonl" \
  --contexts "$TRAIN/context.jsonl" --databases "$BIRD/train/train_databases" --out "$RUN/merged.jsonl"
```

## Build verifier pairs

List the held-out BIRD training database names in `$RUN/validation-dbs.txt`, one per line. If using `--quarantine`, pass the same JSON array of excluded training IDs to both `training.merged_base` and `selection.make_pairs train`.

```bash
PAIRS="$RUN/train-pairs"
mapfile -t VAL_DBS < "$RUN/validation-dbs.txt"
python -m selection.make_pairs train --bird "$BIRD" --base "$BASE" --inputs "$TRAIN" \
  --draws "$RUN/train-draws" --merged "$RUN/merged.jsonl" \
  --validation-dbs "${VAL_DBS[@]}" --out "$PAIRS"
```

Review `$PAIRS/review.jsonl` against the training databases. Set `approved` to `true` for accepted pairs and leave all other fields intact.

```bash
python -m training.approve_pairs --pairs "$PAIRS" --review "$PAIRS/review.jsonl"
```

## Train the verifier

```bash
python -m training.train_verifier --base "$BASE" --train "$PAIRS/train.jsonl" \
  --val "$PAIRS/validation.jsonl" --out "$RUN/verifier"
```

Keep `$RUN/verifier/best_adapter/calibration.json` with the verifier adapter for [scoring and selection](../selection/README.md#score-and-select).
