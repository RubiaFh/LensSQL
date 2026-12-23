import argparse
import hashlib
import json
import os
import time
from contextlib import closing
from itertools import groupby
from pathlib import Path

from lenssql.data import emit, read, records
from preprocessing.rewrite_prompt import PROMPT_VERSION_V2
from preprocessing.schema import questions

from .graph_retriever import GraphRAGRetriever
from .settings import configure


def parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("split", choices=["train", "dev"])
    ap.add_argument("--bird", type=Path, required=True)
    ap.add_argument("--schemas", type=Path, required=True)
    ap.add_argument("--database", required=True)
    ap.add_argument("--bge", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def fingerprint(row):
    vals = [row[k] for k in ("db_id", "question_id", "question", "evidence")]
    return hashlib.sha256(
        json.dumps([PROMPT_VERSION_V2, vals], ensure_ascii=False).encode()
    ).hexdigest()


def run(args, process):
    from graph.encoders import LocalBGE, Reranker

    configure()
    items = list(questions(args.bird / args.split, args.split))
    tables = read(args.schemas)
    if {r["db_id"] for r in items} - set(tables):
        raise ValueError("Database schema mismatch")
    key = lambda item: (item["db_id"], item["question_id"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    progress = args.out.with_suffix(args.out.suffix + ".partial.jsonl")
    done = {}
    valid = {key(row): fingerprint(row) for row in items}
    if progress.exists():
        for row in records(progress):
            if row["fingerprint"] != valid.get(key(row)) or key(row) in done:
                raise ValueError("Stale progress file")
            done[key(row)] = row
    encoder = LocalBGE(args.bge)
    reranker = Reranker(args.reranker) if hasattr(args, "reranker") else None
    todo = [r for r in items if key(r) not in done]
    start = time.monotonic()
    count = 0
    with progress.open("a", encoding="utf8") as sink:
        for db, group in groupby(sorted(todo, key=key), key=lambda r: r["db_id"]):
            with closing(
                GraphRAGRetriever(
                    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                    os.getenv("NEO4J_USER", "neo4j"),
                    os.environ["NEO4J_PASSWORD"],
                    encoder,
                    reranker,
                    schema_data=tables[db],
                    neo4j_database=args.database,
                )
            ) as engine:
                with engine.driver.session(database=args.database) as session:
                    size = session.run(
                        "MATCH (t:Table {db_id:$db}) RETURN count(t) AS n", db=db
                    ).single()["n"]
                    if size != len(tables[db]):
                        raise ValueError(f"Check Neo4j schema for {db}")
                for row in group:
                    result = dict(
                        row,
                        prompt_version=PROMPT_VERSION_V2,
                        fingerprint=fingerprint(row),
                        **process(engine, dict(row)),
                    )
                    emit(sink, result)
                    sink.flush()
                    done[key(row)] = result
                    count += 1
                    if count % 20 == 0 or count == len(todo):
                        print(
                            f"{count}/{len(todo)} ETA {(time.monotonic() - start) * (len(todo) - count) / count:.1f}s",
                            flush=True,
                        )
            encoder.memo.clear()
    args.out.write_text(json.dumps([done[key(r)] for r in items], ensure_ascii=False), encoding="utf8")
    progress.unlink()
