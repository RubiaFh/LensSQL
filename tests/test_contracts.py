"""Regression tests with invented inputs only."""

import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lenssql import pairs
from lenssql.data import Catalog
from lenssql.display import sanitize_sql_display
from lenssql.verify import format_execution_block
from lenssql.execution import _fset_hash
from lenssql.versions import TRAIN_GENERATORS, SPIDER_GENERATORS, versions
from preprocessing.catalogs import generation_notes, column_profile, select_spider
from selection.score import restricted_logits, score_vllm
from training.build_schedule import rebuild
from training.folds import assign
from training.merged_base import merge


class SourceContracts(unittest.TestCase):
    def test_projected_relationships_and_enum_boundary(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "demo").mkdir()
            with closing(sqlite3.connect(root / "demo/demo.sqlite")) as conn:
                conn.executescript("CREATE TABLE b(id INTEGER PRIMARY KEY);"
                                   "CREATE TABLE a(x INTEGER, b_id INTEGER REFERENCES b(id));")
                conn.executemany("INSERT INTO a VALUES(?,?)", [(i, i % 12) for i in range(13)])
                conn.commit()
            schema = dict(db_id="demo", table_names_original=["a", "b"],
                          column_names_original=[[-1, "*"], [0, "x"], [0, "b_id"], [1, "id"]],
                          column_types=["text", "integer", "integer", "integer"],
                          foreign_keys=[[2, 3]], primary_keys=[3])
            c = Catalog(root, schema)
            for train in [True, False]:
                self.assertEqual(c.project([1, 3], train)["schema_map"][0]["foreign_keys"], [])
            self.assertEqual(len(c.project([1, 3], False, dataset="spider")["schema_map"][0]["foreign_keys"]), 1)
            info = column_profile(root, schema)["columns"]
            self.assertFalse(info["a\tx"]["is_enum"])
            self.assertTrue(info["a\tb_id"]["is_enum"])
            notes = root / "notes"
            notes.write_text(json.dumps(dict(db_id="demo", table="A", column="X",
                                             retrieval_desc="Value", split="train")))
            self.assertEqual(generation_notes(notes, "dev"), {})
            self.assertEqual(generation_notes(notes, "train")["demo", "a", "x"]["retrieval_desc"], "Value")

    def test_filter_before_sampling(self):
        raw = [dict(db_id=k, question_id=i, question="q", query="SELECT 2") for i, k in
               enumerate(["formula_1", "soccer_1", "sakila_1", "clean", "clean", "reject"])]
        review = [dict(sample_id=f"spider::{r['db_id']}::{r['question_id']}",
                       approved=r["db_id"] != "reject") for r in raw]
        result = select_spider(raw, review)
        self.assertEqual({r["question_id"] for r in result}, {3, 4})
        self.assertEqual(result, select_spider(raw[::-1], review[::-1]))
        with self.assertRaises(ValueError):
            select_spider(raw, review + [review[0]])

    def test_list_replacements_and_folds(self):
        buckets = {"one": "F", "two": "E", "gone": "F", "new": "F"}
        self.assertEqual(rebuild(["new", "one", "two"], buckets, ["one", "gone", "two"]),
                         ["one", "new", "two"])
        with self.assertRaises(ValueError):
            rebuild(["new", "one", "two"], buckets, ["one", "two"])
        self.assertEqual(assign("red::1"), "B")
        self.assertEqual(assign("yellow::2"), "A")
        self.assertEqual(versions("train", "bird"), TRAIN_GENERATORS)
        self.assertEqual(versions("dev", "spider"), SPIDER_GENERATORS)

    def test_independent_candidates_and_negative_cap(self):
        with closing(sqlite3.connect(":memory:")) as conn:
            data = pairs.execute(conn, {"v1": ["SELECT 1", "SELECT 1 AS longer", "SELECT 2", "SELECT 2"],
                                        "a": ["SELECT 3", "SELECT 3", "SELECT DISTINCT 4", "SELECT DISTINCT 4"]})
            historical = merge(conn, "SELECT 1", ["SELECT 1", "SELECT 2", "SELECT 5", "SELECT 5",
                                                   "SELECT 6", "SELECT 6", "SELECT 6"])
        fresh = pairs.fresh_clusters(data, _fset_hash([(1,)]))
        self.assertEqual(next(c["rep_sql"] for c in fresh if c["is_correct"]), "SELECT 1 AS longer")
        # A second and third rival qualify only with the requisite votes/shape.
        fresh.sort(key=lambda c: "DISTINCT" in c["rep_sql"])
        options, ids = pairs.propose(fresh, historical)
        self.assertEqual(len(ids), 4)
        self.assertEqual(len({str(options[j]["preview"]) for _, j in ids}), 4)
        self.assertEqual(options[-1]["src"], "merged24_v4rectx")
        self.assertEqual(len(pairs.propose(fresh)[1]), 3)

    def test_first_draw_tie_depends_on_dataset(self):
        with closing(sqlite3.connect(":memory:")) as conn:
            data = pairs.execute(conn, {"list": [], "ddl": [], "a": ["SELECT 1 AS a"], "b": ["SELECT 1 AS b"]})
        self.assertEqual(pairs.shortlist(data, "bird")[0]["rep_sql"], "SELECT 1 AS b")
        self.assertEqual(pairs.shortlist(data, "spider")[0]["rep_sql"], "SELECT 1 AS a")

    def test_display_only(self):
        query = "SELECT T1.x FROM t AS T1;"
        view = format_execution_block("A", dict(rep_sql=query, nrows=0, cols=["T1.x"]))
        self.assertIn('SQL: SELECT t.x FROM t\n', view)
        self.assertIn('columns=["x"]', view)
        self.assertNotIn("T1", view)
        literal = "'T1  t''s WHERE target\\nORDER BY'".replace("\\n", "\n")
        quoted = 'SELECT T1."two  words" FROM t AS T1 WHERE T1.x=' + literal
        self.assertEqual(sanitize_sql_display(quoted),
                         'SELECT t."two  words" FROM t WHERE t.x=' + literal)

    def test_reduced_schema_then_omit(self):
        class TinyTokenizer:
            def encode(self, s, **kwargs):
                length = 45 if "extra" in s else 8
                return SimpleNamespace(ids=[1] * length)

            def decode(self, ids, **kwargs):
                return "decoded"

        encoder = pairs.Encoder.__new__(pairs.Encoder)
        encoder.schema = {}
        encoder.db = "toy"
        encoder.conn = encoder.probe = None
        encoder.tok = TinyTokenizer()
        ctx = {"sample_id": "toy::1", "raw": "", "matches": []}
        cache = dict(context=("[Question]\nWhich?", "extra", "", ""), stats={}, execution={})
        opt = dict(rep_sql="SELECT 1")
        with patch.object(pairs, "MAX_INPUT", 10), \
                patch.object(pairs.v, "pair_evidence", return_value=("", {}, {})), \
                patch.object(pairs.v, "aggregate_evidence", return_value=[]), \
                patch.object(pairs.v, "focused_columns", return_value="extra") as focus, \
                patch.object(pairs.v, "verifier_messages", side_effect=lambda c, *_: c), \
                patch.object(pairs.v, "render_qwen_prompt_prefix", side_effect=lambda c: c):
            cache["context"] = ("schema\n[Question]\nWhich?", "extra", "", "")
            self.assertEqual(encoder.encode(ctx, opt, opt, cache), [1]*8)
            focus.assert_called_once()

    def test_vllm_interface_with_stub(self):
        args = SimpleNamespace(base=Path("base"), adapter=Path("adapter"), batch_size=2,
                               token_id_a=32, token_id_b=33)
        def model(**cfg):
            self.assertEqual(cfg["logprobs_mode"], "processed_logits")
            def generate(inputs, sampling, **kwargs):
                self.assertEqual(sampling.allowed_token_ids, [32, 33])
                self.assertEqual(sampling.max_tokens, 1)
                logits = {32: SimpleNamespace(logprob=2.25), 33: SimpleNamespace(logprob=-1.25)}
                return [SimpleNamespace(prompt_token_ids=row["prompt_token_ids"],
                                        outputs=[SimpleNamespace(logprobs=[logits])]) for row in inputs]
            return SimpleNamespace(generate=generate)
        fake = {"vllm": SimpleNamespace(LLM=model, SamplingParams=SimpleNamespace),
                "vllm.lora": SimpleNamespace(),
                "vllm.lora.request": SimpleNamespace(LoRARequest=lambda *args: "adapter")}
        row = dict(sample_id="s", pair_id="p", input_ids=[1,2], i=0, j=1, orient=0, input_hash="fingerprint")
        with patch.dict(sys.modules, fake), patch.dict("os.environ", {}):
            results = score_vllm(args, [row], {"adapter_id":"toy"})
        self.assertEqual(results[0]["diff"], 3.5)
        with self.assertRaises(ValueError):
            restricted_logits(SimpleNamespace(prompt_token_ids=[], outputs=[]), [1], 32, 33)


if __name__ == "__main__":
    unittest.main()
