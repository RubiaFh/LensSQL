from pathlib import Path

from lenssql.data import read
from preprocessing.rewrite_prompt import PROMPT_VERSION_V2

from .runtime import fingerprint, parser, run


def main():
    ap = parser("Retrieve BIRD table and column candidates from a populated Neo4j graph")
    ap.add_argument("--rewrites", type=Path, required=True)
    ap.add_argument("--reranker", type=Path, required=True)
    args = ap.parse_args()
    data = read(args.rewrites)
    by_id = {(r["db_id"], r["question_id"]): r for r in data}
    if len(by_id) != len(data):
        raise ValueError("Duplicate rewrite")

    def retrieve(engine, row):
        r = by_id[row["db_id"], row["question_id"]]
        if r["prompt_version"] != PROMPT_VERSION_V2 or r["fingerprint"] != fingerprint(row):
            raise ValueError("Stale rewrite")
        row["rewrite"] = r["rewrite"]
        result = engine.retrieve_schema_subgraph(row)
        if not result["schema_map"]:
            raise ValueError(f"No schema candidates for {row['db_id']}::{row['question_id']}")
        return {"table_column_map": result}

    run(args, retrieve)


if __name__ == "__main__":
    main()
