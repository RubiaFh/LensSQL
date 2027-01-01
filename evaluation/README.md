# Evaluation

Use `DATA` and `JOB` from [preprocessing](../preprocessing/README.md) and `RESULTS` from [inference](../selection/README.md). Choose the command for your dataset.

## BIRD

```bash
python -m evaluation.evaluate_bird --bird "$DATA" \
  --predictions "$RESULTS/predictions.jsonl" --out "$JOB/eval"
```

For the [official BIRD evaluator](https://bird-bench.github.io/), use `$RESULTS/predict_dev.json`.

## Spider

Set `SPIDER_EVALUATOR` to a local checkout of [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval/tree/e97acc546ecbee8fa27fa8dbf025ef61493a876c). Set `GOLD` to the split's reference file with one `SQL<TAB>db_id` line per question in the original order.

```bash
python -m evaluation.evaluate_spider --dataset "$DATA" --gold "$GOLD" \
  --evaluator "$SPIDER_EVALUATOR" --predictions "$RESULTS/predictions.jsonl" \
  --out "$JOB/eval"
```

Use a separate workspace for Spider-dev, Spider-Test, Spider-Syn and Spider-Realistic.

## Outputs

`$JOB/eval/verdicts.jsonl` contains per-question results. `$JOB/eval/report.json` contains execution accuracy. The BIRD evaluator also writes `execution.jsonl`.
