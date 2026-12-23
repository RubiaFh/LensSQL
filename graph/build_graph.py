from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

from neo4j import GraphDatabase

from lenssql.data import read


def norm(value) -> str:
    return str(value or "").strip().lower()


def chunks(rows: List[dict], size: int):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def embedding_text_for_column(table: dict, column: dict) -> str:
    table_name = str(table.get("table_name") or table.get("original_table_name") or "")
    column_name = str(column.get("col") or column.get("original_column_name") or "")
    description = str(column.get("description") or "").strip()
    value_description = str(column.get("value_description") or "").strip()
    text = f"Table: {table_name}, Column: {column_name}, Description: {description}".strip()
    if value_description:
        text += f", Value_Description: {value_description}"
    return text


def embedding_text_for_table(table: dict) -> str:

    table_name = str(table.get("table_name") or table.get("original_table_name") or "")
    description = str(table.get("table_description") or "").strip()
    return f"{table_name} {description}".strip()


def resolve_table(tables: List[dict], name: str) -> Optional[dict]:
    wanted = norm(name)
    for table in tables:
        if wanted in {norm(table.get("table_name")), norm(table.get("original_table_name"))}:
            return table
    return None


def resolve_column(table: dict, name: str) -> Optional[dict]:
    wanted = norm(name)
    for column in table.get("columns") or []:
        if wanted in {norm(column.get("col")), norm(column.get("original_column_name"))}:
            return column
    return None


def create_schema_indexes(session, dim: int):
    statements = [
        "CREATE CONSTRAINT phase1_table_key IF NOT EXISTS FOR (t:Table) REQUIRE (t.db_id, t.name) IS UNIQUE",
        "CREATE CONSTRAINT phase1_column_key IF NOT EXISTS FOR (c:Column) REQUIRE (c.db_id, c.table_name, c.original_name) IS UNIQUE",
        "CREATE INDEX phase1_table_db IF NOT EXISTS FOR (t:Table) ON (t.db_id)",
        "CREATE INDEX phase1_column_db IF NOT EXISTS FOR (c:Column) ON (c.db_id)",
        f"CREATE VECTOR INDEX table_embedding IF NOT EXISTS FOR (t:Table) ON (t.embedding) "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}",
        f"CREATE VECTOR INDEX column_embedding IF NOT EXISTS FOR (c:Column) ON (c.embedding) "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}",
    ]
    for statement in statements:
        session.run(statement).consume()


def rows_for(schemas, encoder):
    cached = {}
    table_rows, column_rows, fk_rows = [], [], []
    embed_jobs: List[Tuple[Tuple, str]] = []
    for db_id, tables in schemas.items():
        for table in tables:
            table_name = str(table.get("table_name") or table.get("original_table_name") or "")
            table_key = ("table", db_id, table_name)
            if table_key not in cached:
                embed_jobs.append((table_key, embedding_text_for_table(table)))

            original_table = str(table.get("original_table_name") or table_name)
            primary_keys = {norm(x) for x in (table.get("primary_keys") or [])}
            column_names = [
                str(c.get("col") or c.get("original_column_name") or "")
                for c in table.get("columns") or []
            ]
            table_rows.append(
                {
                    "db_id": db_id,
                    "name": table_name,
                    "original_name": original_table,
                    "description": str(table.get("table_description") or ""),
                    "columns": column_names,
                    "primary_keys": list(table.get("primary_keys") or []),
                    "foreign_keys_json": json.dumps(
                        table.get("foreign_keys") or [], ensure_ascii=False
                    ),
                    "embedding_key": table_key,
                }
            )

            for column in table.get("columns") or []:
                column_name = str(column.get("col") or column.get("original_column_name") or "")
                original_column = str(column.get("original_column_name") or column_name)
                embedding_key = ("column", db_id, table_name, original_column)
                embed_jobs.append((embedding_key, embedding_text_for_column(table, column)))
                column_rows.append(
                    {
                        "db_id": db_id,
                        "table_name": table_name,
                        "table_original_name": original_table,
                        "name": column_name,
                        "original_name": original_column,
                        "data_type": str(column.get("type") or ""),
                        "description": str(column.get("description") or ""),
                        "value_description": str(column.get("value_description") or ""),
                        "examples": [str(x) for x in column.get("examples", []) if x is not None],
                        "sample_values": [],
                        "is_primary_key": norm(original_column) in primary_keys
                        or norm(column_name) in primary_keys,
                        "embedding_key": embedding_key,
                    }
                )

        for table in tables:
            source_table = table
            for fk in table.get("foreign_keys") or []:
                target_table = resolve_table(tables, str(fk.get("referenced_table") or ""))
                source_column = resolve_column(source_table, str(fk.get("column") or ""))
                target_column = resolve_column(
                    target_table or {}, str(fk.get("referenced_column") or "")
                )
                if not target_table or not source_column or not target_column:
                    raise ValueError(f"Unresolved FK in {db_id}: {fk}")
                fk_rows.append(
                    {
                        "db_id": db_id,
                        "source_table": str(
                            source_table.get("table_name") or source_table.get("original_table_name")
                        ),
                        "source_column": str(
                            source_column.get("original_column_name") or source_column.get("col")
                        ),
                        "target_table": str(
                            target_table.get("table_name") or target_table.get("original_table_name")
                        ),
                        "target_column": str(
                            target_column.get("original_column_name") or target_column.get("col")
                        ),
                    }
                )

    start = time.monotonic()
    for offset in range(0, len(embed_jobs), 96):
        batch = embed_jobs[offset : offset + 96]
        vectors = encoder.encode_many([text for key, text in batch], batch_size=32)
        for key, text in batch:
            cached[key] = vectors[text].tolist()
        done = offset + len(batch)
        print(
            f"Embeddings {done}/{len(embed_jobs)} ETA {(time.monotonic() - start) * (len(embed_jobs) - done) / done:.1f}s",
            flush=True,
        )
    dimensions = {len(vector) for vector in cached.values() if isinstance(vector, list)}
    if len(dimensions) != 1:
        raise RuntimeError(f"Embedding dimensions are inconsistent: {sorted(dimensions)}")
    dim = next(iter(dimensions))
    for row in table_rows:
        row["embedding"] = cached[row.pop("embedding_key")]
    for row in column_rows:
        row["embedding"] = cached[row.pop("embedding_key")]

    return table_rows, column_rows, fk_rows, dim


def install(session, rows, model_id):
    table_rows, column_rows, fk_rows, dim = rows
    if session.run("MATCH (n) RETURN 1 AS populated LIMIT 1").single() is not None:
        raise ValueError("Choose an empty Neo4j database for each split")
    create_schema_indexes(session, dim)

    def write(tx):
        session = tx
        for done, batch in enumerate(chunks(table_rows, 100), 1):
            session.run(
                """
                UNWIND $rows AS row
                CREATE (t:Table {
                    db_id: row.db_id, name: row.name, original_name: row.original_name,
                    description: row.description, columns: row.columns,
                    primary_keys: row.primary_keys, foreign_keys_json: row.foreign_keys_json,
                    embedding: row.embedding, embedding_model: $embedding_model,
                    embedding_version: $embedding_version,
                    embedding_fingerprint: $embedding_fingerprint
                })
            """,
                rows=batch,
                embedding_model=model_id,
                embedding_version="bge-m3-original",
                embedding_fingerprint=model_id,
            ).consume()
            print(f"[write tables] {min(done * 100, len(table_rows))}/{len(table_rows)}", flush=True)

        for done, batch in enumerate(chunks(column_rows, 100), 1):
            session.run(
                """
                UNWIND $rows AS row
                MATCH (t:Table {db_id: row.db_id, name: row.table_name})
                CREATE (c:Column {
                    db_id: row.db_id, table_name: row.table_name,
                    table_original_name: row.table_original_name,
                    name: row.name, original_name: row.original_name,
                    data_type: row.data_type, description: row.description,
                    value_description: row.value_description, examples: row.examples,
                    sample_values: row.sample_values,
                    is_primary_key: row.is_primary_key, is_foreign_key: false,
                    embedding: row.embedding, embedding_model: $embedding_model,
                    embedding_version: $embedding_version,
                    embedding_fingerprint: $embedding_fingerprint
                })
                CREATE (t)-[:CONTAINS_COLUMN]->(c)
            """,
                rows=batch,
                embedding_model=model_id,
                embedding_version="bge-m3-original",
                embedding_fingerprint=model_id,
            ).consume()
            print(f"[write columns] {min(done * 100, len(column_rows))}/{len(column_rows)}", flush=True)

        for done, batch in enumerate(chunks(fk_rows, 100), 1):
            session.run(
                """
                UNWIND $rows AS row
                MATCH (st:Table {db_id: row.db_id, name: row.source_table})
                MATCH (st)-[:CONTAINS_COLUMN]->(sc:Column {db_id: row.db_id, original_name: row.source_column})
                MATCH (tt:Table {db_id: row.db_id, name: row.target_table})
                MATCH (tt)-[:CONTAINS_COLUMN]->(tc:Column {db_id: row.db_id, original_name: row.target_column})
                SET sc.is_foreign_key = true
                MERGE (sc)-[:FK_TO]->(tc)
                MERGE (st)-[:REFERENCES]->(tt)
                MERGE (sc)-[:REFERENCES_TABLE]->(tt)
            """,
                rows=batch,
            ).consume()
            print(f"[write fks] {min(done * 100, len(fk_rows))}/{len(fk_rows)}", flush=True)

        actual = (
            session.run("""
            MATCH (n)
            WITH count(n) AS nodes
            MATCH (t:Table)
            WITH nodes, count(t) AS tables
            MATCH (c:Column)
            WITH nodes, tables, count(c) AS columns
            MATCH (:Table)-[r:CONTAINS_COLUMN]->(:Column)
            RETURN nodes, tables, columns, count(r) AS contains_relationships
        """)
            .single()
            .data()
        )

        actual["key_edges"] = session.run(
            "MATCH (:Column)-[r:FK_TO]->(:Column) RETURN count(r) AS n"
        ).single()["n"]
        expected_edges = len({tuple(sorted(row.items())) for row in fk_rows})
        if (
            actual["tables"],
            actual["columns"],
            actual["contains_relationships"],
            actual["key_edges"],
        ) != (len(table_rows), len(column_rows), len(column_rows), expected_edges):
            raise RuntimeError(f"Graph counts failed verification: {actual}")
        return actual

    stats = session.execute_write(write)
    session.run("CALL db.awaitIndexes(600)").consume()
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Build the BIRD schema graph in an empty Neo4j database"
    )
    parser.add_argument("--schemas", type=Path, required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--bge", type=Path, required=True)
    args = parser.parse_args()
    from .encoders import LocalBGE

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    if args.database.lower() == "system":
        parser.error("An empty application database is required")
    with (
        GraphDatabase.driver(uri, auth=auth) as driver,
        driver.session(database=args.database) as session,
    ):
        if session.run("MATCH (n) RETURN 1 AS populated LIMIT 1").single() is not None:
            raise ValueError("Database already populated")
        rows = rows_for(read(args.schemas), LocalBGE(args.bge))
        print(install(session, rows, args.bge.name))


if __name__ == "__main__":
    main()
