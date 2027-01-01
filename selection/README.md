# Inference

Use the [workspace settings](../README.md#usage) and [dev prompts](../preprocessing/README.md#prepare-prompts) for the current split. Set `FORMAT=bird` for BIRD and `FORMAT=spider` for any Spider split.

## Generate candidates

Serve the following models on the chat endpoint at `API`. Set each variable to its served model name. With vLLM, enable LoRA adapters up to rank 64.

| Model ID | Local model or adapter | Prompt |
| --- | --- | --- |
| `LIST_ID` | `$RUN/list/best_adapter` | `list.jsonl` |
| `DDL_ID` | `$RUN/ddl/best_adapter` | `ddl.jsonl` |
| `BASE_ID` | `$BASE` without an adapter | `a.jsonl` and `b.jsonl` |

Each command uses the default six draws per question at temperature 0.7.

```bash
INPUTS="$JOB/inputs"
DRAWS="$JOB/draws"
python -m generation.sample --api-base "$API" --input "$INPUTS/list.jsonl" --model "$LIST_ID" --out "$DRAWS/list.jsonl"
python -m generation.sample --api-base "$API" --input "$INPUTS/ddl.jsonl" --model "$DDL_ID" --out "$DRAWS/ddl.jsonl"
python -m generation.sample --api-base "$API" --input "$INPUTS/a.jsonl" --model "$BASE_ID" --out "$DRAWS/a.jsonl"
python -m generation.sample --api-base "$API" --input "$INPUTS/b.jsonl" --model "$BASE_ID" --out "$DRAWS/b.jsonl"
```

## Build verifier inputs

```bash
PAIRS="$JOB/pairs"
python -m selection.make_pairs dev --bird "$DATA" --base "$BASE" \
  --inputs "$INPUTS" --draws "$DRAWS" --out "$PAIRS"
```

| Optional flag | Use |
| --- | --- |
| `--route` | Enable consensus routing. The default verifies every competitive shortlist. |
| `--random-cache DIR` | Reuse random query results across runs on a static database. Keep this private directory outside the repository. |

## Score and select

Use the [trained verifier](../training/README.md#train-the-verifier) in an environment with vLLM, or add `--backend transformers` to the scoring command.

```bash
VERIFIER="$RUN/verifier/best_adapter"
RESULTS="$JOB/results"
python -m selection.score --base "$BASE" --adapter "$VERIFIER" \
  --pairs "$PAIRS/pairs.jsonl" --out "$JOB/scores.jsonl"

python -m selection.select --pairs "$PAIRS" --scores "$JOB/scores.jsonl" \
  --calibration "$VERIFIER/calibration.json" --format "$FORMAT" --out "$RESULTS"
```

## Outputs

| Location | Files |
| --- | --- |
| `$PAIRS` | `clusters.jsonl`, `pairs.jsonl`, `execution.json` and `execution.jsonl` |
| `$RESULTS` | `predictions.jsonl`, `run.json` and either `predict_dev.json` or `pred.sql` |

Use `$RESULTS/predictions.jsonl` for [local evaluation](../evaluation/README.md).
