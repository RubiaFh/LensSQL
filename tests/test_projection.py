"""Small offline checks of the schema and column-ranking interfaces."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from graph.build_graph import rows_for
from preprocessing.schema import convert, make_labels
from retrieval.corpus import build_withrewrite_corpus
from retrieval.projection import cell_values, project, materialize, _index
from retrieval.rank import fit


class ToyEncoder:
    """Deterministic test vectors with the same shape contract as the local embedder."""

    def encode_many(self, texts, batch_size=32):
        return {s: np.array([1, int("sku" in s), int("color" in s)], dtype=np.float32)
                for s in texts}


class ProjectionTests(unittest.TestCase):
    def test_materialization_includes_expanded_columns_without_targets(self):
        catalog = [dict(original_table_name="items", primary_keys=["id"], columns=[
            dict(col="id", type="integer", description="catalog key"),
            dict(col="note", type="text", value_description="unit", examples=["pcs"])])]
        direct = dict(original_table_name="items", primary_keys=["id"], columns=[
            dict(col="id", type="integer", description="retrieved key", target_SQL="private")])
        sample = dict(db_id="toy", SQL="private", table_column_map=dict(schema_map=[direct]))
        result = materialize(sample, _index(catalog),
                             [(("items", "note"), 0.8), (("items", "id"), 0.2)])
        table, = result["schema_map"]
        note, key = table["columns"]
        self.assertEqual([note["col"], key["col"]], ["note", "id"])
        self.assertEqual(note["value_description"], "unit")
        self.assertEqual(note["examples"], ["pcs"])
        self.assertEqual(key["description"], "retrieved key")
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("_dcrp_v2_rank", direct["columns"][0])
        self.assertEqual(table["primary_keys"], ["id"])

    def test_schema_to_projection(self):
        with tempfile.TemporaryDirectory() as temp, threadpool_limits(limits=1):
            root = Path(temp)
            dbs = root / "train_databases"
            examples, schemas, catalog, candidates = [], {}, {}, []
            for i in range(1, 6):
                db = f"inventory{i}"
                folder = dbs / db
                folder.mkdir(parents=True)
                with closing(sqlite3.connect(folder / f"{db}.sqlite")) as conn:
                    conn.executescript(
                        "CREATE TABLE parts(sku INTEGER PRIMARY KEY, color TEXT);"
                        "INSERT INTO parts VALUES (7, 'blue');"
                    )
                cols = [[-1, "*"], [0, "sku"], [0, "color"]]
                schema = dict(db_id=db, table_names=["parts"], table_names_original=["parts"],
                              column_names=cols, column_names_original=cols,
                              column_types=["text", "number", "text"], primary_keys=[1], foreign_keys=[])
                schemas[db] = schema
                catalog[db] = convert(dbs, schema)
                row = dict(db_id=db, question_id=i, question="List the sku values.", evidence="")
                examples.append(dict(row, SQL="SELECT sku FROM parts"))
                candidates.append(dict(row, table_column_map={"schema_map": catalog[db]}))
            (root / "train.json").write_text(json.dumps(examples), encoding="utf8")
            for key, value in (("schemas", catalog), ("candidates", candidates), ("labels", make_labels(root))):
                (root / key).write_text(json.dumps(value), encoding="utf8")
            tables, columns, keys, dimensions = rows_for(catalog, ToyEncoder())
            self.assertEqual((len(tables), len(columns), len(keys), dimensions), (5, 10, 0, 3))
            corpus = build_withrewrite_corpus(
                tag="train", base_path=root / "candidates", gold_path=root / "labels",
                schemas_path=root / "schemas", values=cell_values(dbs, catalog), bge=ToyEncoder(), tmp=root,
            )
            scores, fitted = fit(corpus)
            self.assertTrue(np.isfinite(scores).all())
            self.assertEqual(set(fitted["train_dbs"]), set(schemas))
            projections = project(corpus, scores, schemas, candidates, train=True, catalog=catalog)
            self.assertEqual(len(projections), 5)
            for row in projections:
                self.assertEqual(set(row["selected"]), {1, 2})
                t, = row["table_column_map"]["schema_map"]
                self.assertEqual({c["original_column_name"] for c in t["columns"]}, {"sku", "color"})


if __name__ == "__main__":
    unittest.main()
