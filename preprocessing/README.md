# Schema and prompt preparation

Start with the [workspace settings](../README.md#usage). Choose one split per run.

## BIRD

```text
$BIRD/<split>/
  <split>.json
  <split>_tables.json
  <split>_databases/<db_id>/
    <db_id>.sqlite
    database_description/    # optional CSV metadata
```

Use the original training row order and the supplied dev question IDs. Select the appropriate configuration.

```bash
# BIRD training
DATA="$BIRD"
SPLIT=train
JOB="$RUN/train"
```

```bash
# BIRD evaluation
DATA="$BIRD"
SPLIT=dev
JOB="$RUN/bird-dev"
```

## Spider evaluation

Set `QUESTIONS` and `TABLES` to the question and schema JSON files. Set `DATABASE` to the SQLite root. Give each split its own `JOB` directory. Keep the gold SQL file for [evaluation](../evaluation/README.md#spider).

```bash
SPLIT=dev
JOB="$RUN/spider-dev"
DATA="$JOB/data"
python -m preprocessing.spider --questions "$QUESTIONS" --tables "$TABLES" \
  --database "$DATABASE" --out "$DATA"
```

## Prepare schemas

```bash
python -m preprocessing.schema "$SPLIT" --bird "$DATA" --out "$JOB/meta"
```

Use `meta/schemas.json` and, for training, `meta/labels.json` in [retrieval](../retrieval/README.md). Return here with `$JOB/projections.json`.

## Training inputs

Export the BIRD review file and complete the `decision` field in each record. Preserve the original fields and fingerprint.

```bash
python -m preprocessing.curation --bird "$BIRD" --out "$RUN/bird-reviews.jsonl"
```

| Decision | Additional fields |
| --- | --- |
| `keep` | None |
| `correct` | `replacement_sql` and `reason` |
| `drop` | `reason` |

For DDL, place `train_spider.json`, `tables.json` and `database/` under `$SPIDER`. Supply `$RUN/spider-reviews.jsonl` with one record per reviewed example, e.g. `{"sample_id":"spider::demo::17","approved":true}`. Use the supplied question ID or the zero-based row index if absent.

## Prepare prompts

Run the command for your split with a fresh output directory. Pass the complete projection file from retrieval.

```bash
# Training
python -m preprocessing.prepare train --bird "$DATA" --base "$BASE" \
  --projections "$JOB/projections.json" --reviews "$RUN/bird-reviews.jsonl" \
  --spider "$SPIDER" --spider-review "$RUN/spider-reviews.jsonl" --out "$TRAIN"
```

```bash
# BIRD or Spider evaluation
python -m preprocessing.prepare dev --bird "$DATA" --base "$BASE" \
  --projections "$JOB/projections.json" --out "$JOB/inputs"
```

Optional BIRD inputs include `--catalog` for a database-to-table JSON map and `--generation-notes` for column metadata in JSONL. Each note identifies `db_id`, `table`, `column` and `split` and can include `retrieval_desc`, `gen_disambig_note` or `domain_formula`.

| Output | Next step |
| --- | --- |
| `context.jsonl` and `values/` | Question contexts and local value indexes |
| `train_list.jsonl`, `train_ddl.jsonl` and training prompts | [Training](../training/README.md) |
| `list.jsonl`, `ddl.jsonl`, `a.jsonl` and `b.jsonl` on dev | [Inference](../selection/README.md) |
