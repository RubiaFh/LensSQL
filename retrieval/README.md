# Graph retrieval and schema projection

Use `DATA`, `JOB` and `SPLIT` from [schema preparation](../preprocessing/README.md). Set `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD` in the environment. Set `GRAPH` to an empty Neo4j application database with vector index support.

## Build the graph

```bash
META="$JOB/meta"
python -m graph.build_graph --schemas "$META/schemas.json" \
  --bge "$BGE" --database "$GRAPH"
```

## Rewrite questions and retrieve columns

Serve the unadapted backbone under `BASE_ID`. Set `API` to the server root without `/v1`.

```bash
python -m preprocessing.rewrite "$SPLIT" --bird "$DATA" --schemas "$META/schemas.json" \
  --database "$GRAPH" --bge "$BGE" --api-base "$API" --model "$BASE_ID" \
  --out "$JOB/rewrites.json"

python -m retrieval.retrieve "$SPLIT" --bird "$DATA" --schemas "$META/schemas.json" \
  --database "$GRAPH" --bge "$BGE" --reranker "$RERANKER" \
  --rewrites "$JOB/rewrites.json" --out "$JOB/candidates.json"
```

## Rank columns

Choose one command. Training writes the fitted classifier to `$RANKER`. Inference reads it.

```bash
# BIRD training
python -m retrieval.rank train --bird "$DATA" --schemas "$META/schemas.json" \
  --candidates "$JOB/candidates.json" --labels "$META/labels.json" \
  --bge "$BGE" --model "$RANKER" --out "$JOB/projections.json"
```

```bash
# BIRD or Spider evaluation
python -m retrieval.rank dev --bird "$DATA" --schemas "$META/schemas.json" \
  --candidates "$JOB/candidates.json" --bge "$BGE" \
  --model "$RANKER" --out "$JOB/projections.json"
```

Pass `$JOB/projections.json` to [prompt preparation](../preprocessing/README.md#prepare-prompts).
