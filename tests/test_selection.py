"""CPU checks only. No private inputs, weights or benchmark predictions are required."""
import json
import math
from contextlib import closing
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lenssql.data import records
from lenssql.execution import _exec_exact, _fset_hash
from lenssql.pairs import execute, shortlist
from lenssql.ranking import calibration, choose, needs_verification, export_calibration, WEIGHT, DELTA
from lenssql.versions import GENERATORS, POLICY_VERSION, VERIFIER, SPIDER_GENERATORS, TRAIN_GENERATORS

ROOT = Path(__file__).resolve().parents[1]


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def cli(module, *args, expect_error=False):
    cmd = [sys.executable, "-B", "-m", module, *map(str, args)]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf8", errors="replace")
    if (result.returncode != 0) != expect_error:
        raise AssertionError(f"{module} returned {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stderr


def option(vote, zero=False, null=False):
    return dict(votes=vote, all_zero=zero, all_null=null)


class SelectionTests(unittest.TestCase):
    def test_fusion_margins(self):
        # A synthetic three-way example, with no benchmark scores or rows.
        opts = [option(8), option(4), option(2)]
        diffs = {(0, 1): -3, (1, 0): 1, (0, 2): 0, (2, 0): 0,
                 (1, 2): 4, (2, 1): -4}
        winner, scores = choose(opts, diffs, 2)
        self.assertEqual(winner, 1)
        self.assertAlmostEqual(sum(scores), 0)
        expected = 3 + WEIGHT * math.log((4 + DELTA)**2 / ((8 + DELTA) * (2 + DELTA)))
        self.assertAlmostEqual(scores[1], expected)

    def test_routing_boundary(self):
        opts = [option(12), option(6)]
        diffs = {(0, 1): -10, (1, 0): 10}
        self.assertTrue(needs_verification(opts))
        self.assertEqual(choose(opts, diffs, 1)[0], 1)
        self.assertFalse(needs_verification(opts, 12))
        self.assertEqual(choose(opts, diffs, 1, tau=12)[0], 0)
        self.assertEqual(choose(opts, diffs, 1, tau=12.5)[0], 1)
        self.assertEqual(choose([], {}, 1)[0], None)
        self.assertEqual(choose([option(1)], {}, 1)[0], 0)

    def test_length_skip_and_ties(self):
        opts = [option(6), option(1)]
        self.assertGreater(choose(opts, {}, 1)[1][0], 0)
        with self.assertRaises(ValueError):
            choose(opts, {(1, 0): 9}, 1)
        self.assertEqual(choose([option(4), option(4)], {}, 1)[0], 0)

    def test_rows_distinct_from_preview_and_errors(self):
        with closing(sqlite3.connect(":memory:")) as conn:
            data = execute(conn, {"list": ["SELECT 1 WHERE 0"]*6, "ddl": ["SELECT 0"]*6,
                                  "a": ["SELECT NULL"]*6, "b": ["SELECT wrong"]*6})
            self.assertEqual(data["b"][0]["st"], "exec_err")
            self.assertEqual(_exec_exact(conn, "", 1)[0], "empty")
        opts = shortlist(data)
        self.assertEqual([r["votes"] for r in opts], [6, 6, 3])
        self.assertEqual(len(opts), 3)
        self.assertEqual(opts[choose(opts, {}, 1)[0]]["nrows"], 0)
        self.assertNotEqual(_fset_hash([(1,)]), _fset_hash([(1.0,)]))
        self.assertEqual(_fset_hash([(1,), (2,)]), _fset_hash([(2,), (1,), (1,)]))
        self.assertEqual(choose([option(3, True), option(2, null=True)], {}, 1)[0], 0)
        self.assertEqual(choose([option(3, True), option(2)], {}, 1)[0], 1)

    def test_execution_and_verifier_display_use_separate_conventions(self):
        from lenssql.verify import DBProbeSession, pair_evidence, _get_sql_stats
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "toy").mkdir()
            with closing(sqlite3.connect(root / "toy" / "toy.sqlite")) as c:
                c.executescript("CREATE TABLE t(x TEXT); INSERT INTO t VALUES ('a  b'), ('a b');")
            schema = dict(table_names_original=["t"], column_names_original=[[0, "x"]])
            with closing(DBProbeSession(root, {"toy": schema})) as probe:
                def compare(x, y):
                    return pair_evidence(probe, "toy", schema, {"rep_sql": x}, {"rep_sql": y})
                a = "SELECT T1.x FROM t T1 JOIN t T2 ON T1.x=T2.x WHERE T1.x='a  b'"
                b = "SELECT x FROM t WHERE x='a b'"
                facts, left, right = compare(a, b)
                # The candidate execution runs the original SQL, including literal spaces.
                self.assertEqual(_exec_exact(probe._conn("toy"), a, 1)[3], [["a  b"]])
                self.assertEqual(left["rep_sql"], a)
                # Probe execution and candidate execution must agree on literal values.
                self.assertEqual(left["preview"], [["a  b"]])
                self.assertEqual(right["preview"], [["a b"]])
                self.assertIn("overlap=0/1", facts)
                self.assertIn("A == B", compare("SELECT 1", "SELECT 1.0")[0])
                self.assertNotEqual(_fset_hash([(1,)]), _fset_hash([(1.0,)]))
                query = "SELECT COUNT(x) FROM t WHERE x='a  b' OR x='a b'"
                stats = _get_sql_stats(probe._conn("toy"), query, {})
                self.assertEqual(stats["filt_n"], 2)
                check = "SELECT COUNT(*) FROM t WHERE x = 'a  b' AND 'FROM   WHERE' <> 'FROM WHERE'"
                self.assertEqual(_get_sql_stats(probe._conn("toy"), check, {})["filt_n"], 1)
                self.assertEqual(_get_sql_stats(probe._conn("toy"),
                    "SELECT SUM(x = '*') / COUNT(x) FROM t", {})["col"], "x")

    def test_training_decisions_cannot_change_dev(self):
        from preprocessing.curation import apply_reviews, original
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp) / "train"
            database = t / "train_databases" / "toy"
            database.mkdir(parents=True)
            sqlite3.connect(database / "toy.sqlite").close()
            rows = [dict(question=f"Q{i}", SQL=f"SELECT {i}", db_id="toy") for i in range(3)]
            save(t / "train.json", rows)
            items = [dict(sample_id=f"toy::{i}", db_id="toy", target_SQL=row["SQL"], question_id=i)
                     for i, row in enumerate(rows, 1)]
            reviews = [dict(original(row, i), decision=decision, reason="fixture")
                       for i, (row, decision) in enumerate(zip(rows, ("keep","drop","correct")), 1)]
            reviews[2]["replacement_sql"] = "SELECT 42"
            lines(t / "decisions", reviews)
            kept = apply_reviews(items, t, t / "decisions")
            self.assertEqual([item["target_SQL"] for item in kept], ["SELECT 0", "SELECT 42"])
            self.assertEqual(json.loads((t / "train.json").read_text()), rows)
            self.assertIn("Only BIRD", cli("preprocessing.prepare", "dev", "--bird", tmp,
                          "--base", tmp, "--out", t / "out", "--projections", t / "unused",
                          "--reviews", t / "decisions", expect_error=True))
            reviews[2]["sql"] = "edited"
            lines(t / "decisions", reviews)
            with self.assertRaises(ValueError):
                apply_reviews(items, t, t / "decisions")

    def test_training_uses_base_and_held_out_uses_all_paths(self):
        from lenssql.pairs import training_pairs
        with closing(sqlite3.connect(":memory:")) as conn:
            data = execute(conn, {"list": ["SELECT 1"]*6, "ddl": ["SELECT 2"]*6,
                                  "a": ["SELECT 3"]*6, "v1": ["SELECT 4"]*6})
        gold = _fset_hash([(1,)])
        self.assertEqual(training_pairs(data, gold, False), ([], []))
        self.assertTrue(training_pairs(data, gold, True)[1])
        self.assertTrue(training_pairs(data, _fset_hash([(3,)]), False)[1])

    def test_overlength_discards_both_directions(self):
        from lenssql.pairs import Encoder
        encoder = Encoder.__new__(Encoder)
        encoder.db = "toy"
        encoder.encode = lambda ctx, a, b, cache: None if a["votes"] == 1 else [1, 2]
        opts = [option(4), option(1)]
        for train in [False, True]:
            for opt in opts:
                opt["rep_sql"] = "SELECT 1"
            self.assertEqual(list(encoder.directions({"sample_id":"toy::0"}, opts,
                                                      [(0, 1)], {}, train)), [])

    def test_local_training_interfaces(self):
        """Trace synthetic supervision through fold splitting and pair review."""
        from tokenizers import Tokenizer, models, pre_tokenizers

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, spider, inputs = root / "train", root / "spider", root / "inputs"
            tok = Tokenizer(models.WordLevel({"[UNK]": 0, "k": 1}, unk_token="[UNK]"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(root / "tokenizer.json"))
            schemas, examples, selected = [], [], []
            for i, db in enumerate(("red", "yellow", "blue"), 1):
                folder = (train / "train_databases" if i < 3 else spider / "database") / db
                folder.mkdir(parents=True)
                with closing(sqlite3.connect(folder / (db + ".sqlite"))) as conn:
                    conn.executescript("CREATE TABLE t(k INTEGER PRIMARY KEY); INSERT INTO t VALUES (7);")
                schemas.append(dict(db_id=db, table_names=["t"], table_names_original=["t"],
                                    column_names=[[-1,"*"],[0,"k"]], column_names_original=[[-1,"*"],[0,"k"]],
                                    column_types=["text", "number"], primary_keys=[1], foreign_keys=[]))
                examples.append(dict(db_id=db, question="List keys.", SQL="SELECT k FROM t", evidence=""))
                selected.append(dict(db_id=db, question_id=i, selected=[1]))
            save(train / "train_tables.json", schemas[:2])
            save(train / "train.json", examples[:2])
            save(spider / "tables.json", schemas[2:])
            save(spider / "train_spider.json", [dict(examples[2], query=examples[2]["SQL"])])
            save(root / "projection", selected[:2])
            cli("preprocessing.schema", "train", "--bird", root, "--out", root / "meta")
            self.assertEqual(len(json.loads((root / "meta/labels.json").read_text())), 2)
            cli("preprocessing.curation", "--bird", root, "--out", root / "review")
            decisions = [dict(r, decision="keep") for r in records(root / "review")]
            lines(root / "review", decisions)
            lines(root / "approved-spider", [dict(sample_id="spider::blue::0", approved=True)])
            cli("preprocessing.prepare", "train", "--spider-review", root / "approved-spider", "--bird", root, "--base", root, "--spider", spider,
                "--out", inputs, "--reviews", root / "review", "--projections", root / "projection")
            self.assertEqual(len(list(records(inputs / "train_list.jsonl"))), 2)
            self.assertEqual(len(list(records(inputs / "train_ddl.jsonl"))), 3)
            for name, n in (("greedy", 1), ("sampled", 3)):
                lines(root / name, [dict(row, samples=[dict(content="SELECT 7")] * n)
                                    for row in records(inputs / "list.jsonl")])
            cli("training.build_schedule", "--inputs", inputs, "--bird", root, "--exposures", 4,
                "--greedy", root / "greedy", "--sampled", root / "sampled")
            cli("training.folds", "--train", inputs)
            for fold in ("A", "B"):
                folder = inputs / fold
                held = {r["sample_id"] for r in records(folder / "context.jsonl")}
                trained = {r["sample_id"] for r in records(folder / "train_ddl.jsonl")}
                self.assertFalse(held & trained)
                dst = root / "draws" / fold
                dst.mkdir(parents=True)
                for name in TRAIN_GENERATORS:
                    sql = "SELECT 7" if name in ("list", "a") else "SELECT 42"
                    lines(dst / (name + ".jsonl"), [dict(row, samples=[dict(content=sql)] * 6)
                                                  for row in records(folder / (name + ".jsonl"))])
            pairs = root / "pairs"
            cli("selection.make_pairs", "train", "--base", root, "--bird", root, "--inputs", inputs,
                "--draws", root / "draws", "--validation-dbs", "red", "--out", pairs)
            review = pairs / "review.jsonl"
            lines(review, [dict(r, approved=True) for r in records(review)])
            cli("training.approve_pairs", "--pairs", pairs, "--review", review)
            for name, db in (("train", "yellow"), ("validation", "red")):
                rows = list(records(pairs / (name + ".jsonl")))
                self.assertEqual([r["label"] for r in rows], [0, 1])
                self.assertEqual({r["db_id"] for r in rows}, {db})
                self.assertTrue(all("votes_a" in r and "votes_b" in r for r in rows))
                self.assertNotIn("votes_a", tok.decode(rows[0]["input_ids"]))

    def test_single_verifier_pipeline(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            schema = dict(db_id="toy", table_names=["items"], table_names_original=["items"],
                          column_names=[[-1, "*"], [0, "id"]], column_names_original=[[-1, "*"], [0, "id"]],
                          column_types=["text", "number"], primary_keys=[1], foreign_keys=[])
            dbdir = p / "database" / "toy"
            dbdir.mkdir(parents=True)
            dbfile = dbdir / "toy.sqlite"
            c = sqlite3.connect(dbfile)
            c.executescript("CREATE TABLE items (id INTEGER PRIMARY KEY); INSERT INTO items VALUES (1);")
            c.close()
            q = dict(question="Which IDs are larger than two?", db_id="toy", query="SELECT id FROM items WHERE id>2")
            save(p / "questions.json", [q])
            save(p / "tables.json", [schema])
            save(p / "projections.json", [dict(db_id="toy", question_id=0, selected=[1])])
            cli("preprocessing.spider", "--questions", p / "questions.json", "--tables", p / "tables.json",
                "--database", dbdir.parent, "--out", p / "data")
            dev = p / "data" / "dev"
            self.assertNotIn(q["query"], (dev / "dev.json").read_text())
            tok = Tokenizer(models.WordLevel({"[UNK]": 0, "items": 1, "id": 2}, unk_token="[UNK]"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(p / "tokenizer.json"))
            cli("preprocessing.schema", "dev", "--bird", p / "data", "--out", p / "metadata")
            cli("preprocessing.prepare", "dev", "--base", p, "--bird", p / "data",
                "--projections", p / "projections.json", "--out", p / "inputs")
            sid = "toy::0"
            for k, version in SPIDER_GENERATORS.items():
                sql = "SELECT id FROM items" if k in ("list", "ddl") else q["query"]
                lines(p / (k + ".jsonl"), [dict(sample_id=sid, prompt_version=version,
                      samples=[{"content": "<sql>" + sql + "</sql>"}]*6)])
            build = ["selection.make_pairs", "dev", "--bird", p / "data", "--base", p,
                     "--inputs", p / "inputs", "--draws", p]
            cli(*build, "--out", p / "pairs")
            cli(*build, "--out", p / "routed", "--route")
            at = "2020-02-29T01:23:45Z"
            cli(*build, "--out", p / "fixed", "--as-of", at, "--random-cache", p / "snapshots")
            self.assertEqual(json.loads((p / "fixed/execution.json").read_text())["as_of"], at)
            self.assertTrue((p / "fixed/execution.jsonl").is_file())
            self.assertEqual(list(records(p / "routed/pairs.jsonl")), [])
            cli("selection.score", "--base", p, "--adapter", p,
                "--pairs", p / "routed/pairs.jsonl", "--out", p / "routed/scores.jsonl")
            pairs = list(records(p / "pairs/pairs.jsonl"))
            self.assertEqual(len(pairs), 2)
            adapter = p / "adapter"
            adapter.mkdir()
            save(adapter / "adapter_config.json", {})
            (adapter / "adapter_model.safetensors").write_bytes(b"synthetic test bytes")
            lines(p / "val", [dict(base_pair_id="v", orient=i, diff=(-1)**i, prompt_version=VERIFIER)
                              for i in range(2)])
            stamp = export_calibration(adapter, p / "val")
            scale = adapter / "calibration.json"
            self.assertEqual(calibration(scale)["sigma"], 1)
            score_rows = [dict(sample_id=sid, i=r["i"], j=r["j"], diff=10 if r["i"] else -10,
                               prompt_version=VERIFIER, policy_version=POLICY_VERSION,
                               adapter_id=stamp["adapter_id"], input_hash=r["input_hash"]) for r in pairs]
            lines(p / "scores", score_rows)
            select = ["selection.select", "--pairs", p / "pairs"]
            logits = ["--scores", p / "scores", "--calibration", scale]
            cli(*select, *logits, "--out", p / "full", "--format", "spider")
            cli("selection.select", "--pairs", p / "routed", "--scores", p / "routed/scores.jsonl",
                "--calibration", scale, "--out", p / "skipped")
            for run, choice in (("full", 1), ("skipped", 0)):
                row = next(records(p / run / "predictions.jsonl"))
                self.assertEqual(row["selected_index"], choice)
            save(dev / "dev.json", [dict(q, SQL=q["query"], question_id=0)])
            cli("evaluation.evaluate_bird", "--bird", p / "data", "--predictions",
                p / "full/predictions.jsonl", "--out", p / "bird_eval")
            self.assertEqual(json.loads((p / "bird_eval/report.json").read_text())["correct"], 1)
            evaluator = os.environ.get("SPIDER_EVALUATOR")
            if evaluator:
                (p / "gold.sql").write_text(q["query"] + "\ttoy\n")
                cli("evaluation.evaluate_spider", "--dataset", p / "data", "--evaluator", evaluator,
                    "--gold", p / "gold.sql", "--predictions", p / "full/predictions.jsonl",
                    "--out", p / "spider_eval")
                self.assertEqual(json.loads((p / "spider_eval/report.json").read_text())["correct"], 1)
            # Rebuild scores only for the synthetic fixture. Input time is part of the cache key.
            fixed = list(records(p / "fixed/pairs.jsonl"))
            self.assertEqual(len(fixed), len(pairs))
            self.assertEqual(fixed[0]["input_ids"], pairs[0]["input_ids"])
            self.assertNotEqual(fixed[0]["input_hash"], pairs[0]["input_hash"])
            new_select = ["selection.select", "--pairs", p / "fixed"]
            cli(*new_select, *logits, "--out", p / "mismatch", expect_error=True)
            lines(p / "scores", [dict(s, input_hash=r["input_hash"])
                                 for s, r in zip(score_rows, fixed, strict=True)])
            cli(*new_select, *logits, "--out", p / "fixed_results")
            saved = next(records(p / "fixed_results/predictions.jsonl"))
            self.assertEqual(saved["as_of"], at)
            check = ["evaluation.evaluate_bird", "--bird", p / "data", "--predictions",
                     p / "fixed_results/predictions.jsonl", "--out", p / "fixed_eval"]
            cli(*check, expect_error=True)
            cli(*check, "--as-of", at)
            report = json.loads((p / "fixed_eval/report.json").read_text())
            self.assertEqual((report["correct"], report["as_of"]), (1, at))
            for bad in [score_rows[:1], score_rows*2, [dict(score_rows[0], input_hash="bad"), score_rows[1]],
                        [dict(score_rows[0], adapter_id="wrong"), score_rows[1]]]:
                lines(p / "scores", bad)
                msg = cli(*select, *logits, "--out", p / "bad", expect_error=True)
                self.assertIn("ValueError", msg)


if __name__ == "__main__":
    unittest.main()
