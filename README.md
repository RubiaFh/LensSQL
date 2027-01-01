# LensSQL

**LensSQL: Multi-View Generation and Consensus-Guided Selection for Text-to-SQL on a Single Backbone**

Jingyu Zhang, Xu Zhang, and Lailong Luo

LensSQL generates SQL through List, DDL and Base, then ranks candidate answers with a pairwise verifier and execution consensus.

![LensSQL architecture](assets/architecture.png)

## Installation

Run the commands from the repository root in Bash. Use Python 3.11 and a Linux environment with CUDA for training and scoring.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For vLLM, install [requirements-vllm.txt](requirements-vllm.txt) in a separate inference environment. The generation client and question rewriter use an OpenAI-compatible chat endpoint.

## Data and models

Download the resources you need and keep data, checkpoints and outputs outside the repository.

| Resource | Local setting |
| --- | --- |
| [BIRD](https://bird-bench.github.io/) | `BIRD` points to the directory containing `train/` and `dev/`. |
| [Spider](https://yale-lily.github.io/spider) | `SPIDER` points to the training files used by DDL. Prepare each evaluation split separately. |
| [Spider-Syn](https://github.com/ygan/Spider-Syn) and [Spider-Realistic](https://zenodo.org/records/5205322) | Use the [Spider import command](preprocessing/README.md#spider-evaluation). |
| [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | `BASE` is the local model directory. `BASE_ID` is its name on the chat server. |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) and [BGE-Reranker-v2-M3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `BGE` and `RERANKER` point to the local model directories. |

## Usage

Set the paths above, then choose a workspace. The guides use `RUN` for shared artifacts and `JOB` for one split.

```bash
RUN="$HOME/lenssql-run"
BASE_ID=Qwen/Qwen2.5-Coder-7B-Instruct
API=http://127.0.0.1:8000
RANKER="$RUN/columns.joblib"
TRAIN="$RUN/train/inputs"
mkdir -p "$RUN"
```

| Step | Guide | Output |
| --- | --- | --- |
| 1 | [Prepare schemas](preprocessing/README.md) | Schema metadata and training labels |
| 2 | [Build the graph and retrieve columns](retrieval/README.md) | Column ranker and schema projections |
| 3 | [Prepare prompts](preprocessing/README.md#prepare-prompts) | Path inputs and question contexts |
| 4 | [Train the adapters](training/README.md) | List, DDL and verifier checkpoints |
| 5 | [Generate and select SQL](selection/README.md) | Predictions and benchmark exports |
| 6 | [Evaluate](evaluation/README.md) | Per-question verdicts and execution accuracy |

For training, complete steps 1–4 on BIRD-train. For inference, repeat steps 1–3 on the evaluation split using the fitted ranker, then run steps 5–6 with the trained adapters.

## Tests

```bash
python -B -m unittest discover -s tests -v
```

## Citation

```bibtex
@misc{lenssql,
  author = {Jingyu Zhang and Xu Zhang and Lailong Luo},
  title  = {{LensSQL}: Multi-View Generation and Consensus-Guided Selection for {Text-to-SQL} on a Single Backbone},
  note   = {Source code},
  url    = {https://github.com/RubiaFh/LensSQL}
}
```

## License

[MIT](LICENSE). Third-party datasets, model weights and evaluation tools retain their respective terms.
