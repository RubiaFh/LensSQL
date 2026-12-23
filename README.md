# LensSQL

**Efficient Single-Backbone Text-to-SQL via Multi-View Generation and Diff-Grounded Selection**

## Release scope

This repository provides source code for training and BIRD-dev evaluation. The DDL generator also uses a subset of Spider training examples. Spider inference and evaluation are outside this release.

Download the datasets and base models separately. All schema graphs, column projections, training schedules, adapters, and validation scores are produced locally. The release does not include model checkpoints, the original curated training set, or cached predictions.

## Environment

The reference GPU setup used Linux, an NVIDIA RTX 5090, PyTorch 2.10.0 with CUDA 12.8, Transformers 4.57.6, PEFT 0.18.1, and vLLM 0.19.0. Use Python 3.11 for the setup below.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For model serving, use a separate environment with [vLLM 0.19.0](https://docs.vllm.ai/en/v0.19.0/getting_started/installation/gpu/) and a wheel compatible with your CUDA driver. The clients default to `http://127.0.0.1:8000`. Serve the untuned backbone for question rewriting and base sampling. For adapter sampling, load the List and DDL checkpoints with [vLLM's LoRA support](https://docs.vllm.ai/en/v0.19.0/features/lora/) and set the maximum LoRA rank to at least 64.

Use a [Neo4j](https://neo4j.com/docs/cypher-manual/current/indexes/semantic-indexes/vector-indexes/) server with vector indexes and `vector.similarity.cosine`. The Python driver in `requirements.txt` connects to that server. Prepare separate empty databases or instances for BIRD train and dev. Set `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` in your environment.

## Data and models

| Resource | Local input |
| --- | --- |
| [BIRD](https://bird-bench.github.io/) | Train and dev questions, schema files, SQLite databases, and database descriptions |
| [Spider](https://yale-lily.github.io/spider) | `train_spider.json`, `tables.json`, and `database/` for DDL training |
| [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | Shared language model and tokenizer |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | Schema and question embeddings |
| [BGE-Reranker-v2-M3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Cross-encoder reranking |

Point `--bird` to the directory containing `train/` and `dev/`. Each split should contain `<split>.json`, `<split>_tables.json`, and `<split>_databases/`. Keep the original question order. LensSQL uses one-based row numbers for BIRD train and the supplied question IDs for BIRD dev. Keep `Coder` in the local name of the backbone directory so the training scripts can validate it.

## Workflow

Run modules from the repository root with `python -m`. These commands prepare the BIRD-dev schema and show the graph builder options.

```bash
python -m preprocessing.schema dev --bird ./data/bird --out ./work/dev
python -m graph.build_graph --help
```

| Stage | Entry points |
| --- | --- |
| Build schema graphs | `preprocessing.schema`, `graph.build_graph` |
| Rewrite questions and retrieve schema candidates | `preprocessing.rewrite`, `retrieval.retrieve` |
| Train the column ranker and export projections | `retrieval.rank` |
| Prepare generation inputs | `preprocessing.prepare` |
| Sample queries and construct the List schedule | `generation.sample`, `training.build_schedule` |
| Train the List and DDL adapters | `training.train_list`, `training.train_ddl` |
| Prepare out-of-fold verifier pairs | `training.folds`, `generation.sample`, `selection.make_pairs`, `training.approve_pairs` |
| Train the two verifiers | `training.train_verifier` |
| Select and evaluate BIRD-dev predictions | `generation.sample`, `selection.make_pairs`, `selection.score`, `selection.select_bird`, `evaluation.evaluate_bird` |

**Training.** Fit the column ranker on BIRD train. Build the List schedule using one greedy and three sampled outputs per training question from the untuned backbone. For each generator fold, train on the retained questions and sample the held-out questions. Reserve training databases for verifier validation and review the proposed training pairs in `review.jsonl`. Set `approved` to `true` only for accepted pairs and pass the reviewed file to `training.approve_pairs`. Train Q and C separately and retain each verifier's `validation_logits.jsonl`.

**BIRD-dev.** Apply the trained ranker to the dev split. Sample six queries for each of `list`, `ddl`, `a`, and `b`. Score the routed pairs with Q and C and supply both validation logit files to `selection.select_bird`. The selector writes `predictions.jsonl` and `predict_dev.json`. Use `predictions.jsonl` with `evaluation.evaluate_bird` to generate `report.json` and `verdicts.jsonl`.

## License

The source code is released under the [MIT License](LICENSE).
