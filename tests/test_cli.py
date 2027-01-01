"""CPU regression coverage for the CLI completion path and SQL identity."""

import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from lenssql import ranking
from lenssql.data import bird_items, records
from lenssql.execution import _exec_exact, _fset_hash
from lenssql.versions import INDEPENDENT, MERGED_VERSION, POLICY_VERSION, VERIFIER
from selection import score
from training import merged_base


class CliTests(unittest.TestCase):
    def test_score_nonempty_both_backends(self):
        row = dict(sample_id="toy::0", i=0, j=1, orient=0, pair_id="p/0",
                   result_hashes=["x", "y"], input_ids=[51, 12, 44],
                   policy_version=POLICY_VERSION, prompt_version=VERIFIER)
        row["input_hash"] = ranking.fingerprint(row)

        def model(args, rows, stamp):
            return [score.score_record(r, 2.0, 1.5, stamp, args.backend) for r in rows]

        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            pairs = folder / "pairs.jsonl"
            pairs.write_text(json.dumps(row) + "\n", encoding="utf8")
            (folder / "adapter_config.json").write_text("{}", encoding="utf8")
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            stamp = dict(adapter_id=ranking.adapter_id(folder), prompt_version=VERIFIER,
                         policy_version=POLICY_VERSION, sigma=1.0)
            (folder / "calibration.json").write_text(json.dumps(stamp), encoding="utf8")
            for name in ("vllm", "transformers"):
                out = folder / name / "result.jsonl"
                argv = ["selection.score", "--pairs", str(pairs), "--out", str(out),
                        "--base", str(folder), "--adapter", str(folder)]
                if name != "vllm":
                    argv += ["--backend", name]
                with self.subTest(backend=name), patch.object(sys, "argv", argv), \
                        patch.object(score, "score_" + name, side_effect=model) as called:
                    score.main()
                    called.assert_called_once()
                    item, = list(records(out))
                    self.assertEqual(item["diff"], 0.5)
                    self.assertEqual(item["input_hash"], row["input_hash"])
                    self.assertEqual(item["backend"], name)

    def test_training_quarantine_from_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "toy").mkdir()
            with closing(sqlite3.connect(root / "toy/toy.sqlite")) as conn:
                conn.execute("CREATE TABLE t(x INTEGER)")
            ids = ["toy::1", "toy::2"]

            def write(name, rows):
                (root / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

            for name, n in (("direct", 16), ("reason", 8)):
                write(name, [dict(sample_id=sid, prompt_version=INDEPENDENT[name],
                                  samples=[dict(k=i, sql=f"SELECT {i%2}") for i in range(n)])
                             for sid in ids])
            write("contexts", [dict(sample_id=sid, db_id="toy", source="train", target_SQL="SELECT 1")
                               for sid in ids])
            (root / "exclude").write_text(json.dumps(ids[:1]), encoding="utf8")
            args = ["training.merged_base", "--direct", str(root / "direct"),
                    "--reasoning", str(root / "reason"), "--contexts", str(root / "contexts"),
                    "--databases", str(root), "--out", str(root / "out"),
                    "--quarantine", str(root / "exclude")]
            with patch.object(sys, "argv", args):
                merged_base.main()
            kept, = list(records(root / "out"))
            self.assertEqual(kept["sample_id"], "toy::2")
            self.assertEqual(kept["version"], MERGED_VERSION)
            self.assertEqual(len(kept["clusters"]), 2)

    def test_mixed_integer_and_float(self):
        rows = [(1,), (2.0,), (1.0,), (1,), (None,)]
        self.assertEqual(_fset_hash(rows), _fset_hash(list(reversed(rows)) + rows))
        self.assertNotEqual(_fset_hash(rows), _fset_hash([(1,), (2.0,), (None,)]))
        with closing(sqlite3.connect(":memory:")) as conn:
            sql = "SELECT 1 UNION ALL SELECT 2.0"
            status, digest, count, _ = _exec_exact(conn, sql, 1)
            self.assertEqual((status, digest, count), ("ok", _fset_hash([(1,), (2.0,)]), 2))
            self.assertEqual(_exec_exact(conn, "SELECT missing", 1)[0], "exec_err")
            with patch("lenssql.execution._fset_hash", side_effect=TypeError("encoding failed")):
                with self.assertRaisesRegex(TypeError, "encoding failed"):
                    _exec_exact(conn, sql, 1)

    def test_inconsistent_projection_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema = dict(db_id="toy", table_names_original=["t"],
                          column_names_original=[[-1, "*"], [0, "x"], [0, "y"]])
            (root / "dev_tables.json").write_text(json.dumps([schema]), encoding="utf8")
            (root / "dev.json").write_text(json.dumps([dict(db_id="toy", question_id=0, question="Q")]),
                                            encoding="utf8")
            row = dict(db_id="toy", question_id=0, selected=[1],
                       table_column_map=dict(schema_map=[dict(table_name="t", columns=[dict(col="y")])]))
            path = root / "projection.json"
            path.write_text(json.dumps([row]), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "disagree"):
                list(bird_items(root, "dev", path))


if __name__ == "__main__":
    unittest.main()
