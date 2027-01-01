"""Small SQLite fixtures for replay, cache scope and fallback diagnostics."""
import argparse
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from lenssql.execution import connect
from lenssql.pairs import Encoder, execute
from lenssql.ranking import check_input, fingerprint
from lenssql.runtime import Execution, query, random_sql, utc_time
from lenssql.verify import _exec_one, _get_sql_stats
from lenssql.versions import POLICY_VERSION, VERIFIER

AT = "2020-02-29T01:23:45Z"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "toy" / "toy.sqlite"
        self.db.parent.mkdir()
        with closing(sqlite3.connect(self.db)) as c:
            c.executescript("CREATE TABLE t(x TEXT); INSERT INTO t VALUES ('1999-10-01'),('2000-01-01');")
        self.schema = dict(db_id="toy", table_names_original=["t"], column_names_original=[[0, "x"]])
        self.events = io.StringIO()

    def logged(self):
        return [json.loads(s) for s in self.events.getvalue().splitlines()]

    def test_clock_time_arguments_only(self):
        with closing(connect(self.db, runtime=Execution(self.db, as_of=AT))) as c:
            row = c.execute("""
                SELECT CURRENT_DATE, CURRENT_TIME, CURRENT_TIMESTAMP, date('now', '+1 day'),
                       time(), datetime('NOW'), strftime('%Y'), strftime('%Y',CURRENT_TIMESTAMP),
                       strftime('now', '2001-02-03'), 'CURRENT_DATE', date('1999-10-01'),
                       julianday('now') = julianday('2020-02-29 01:23:45'), date(NULL)
            """).fetchone()
            self.assertEqual(row, ("2020-02-29", "01:23:45", "2020-02-29 01:23:45", "2020-03-01",
                                   "01:23:45", "2020-02-29 01:23:45", "2020", "2020", "now",
                                   "CURRENT_DATE", "1999-10-01", 1, None))
            with self.assertRaises(sqlite3.DatabaseError):
                c.execute("UPDATE t SET x='no'")
        with closing(connect(self.db)) as c:
            self.assertIsNone(c.clock_helper)
        for bad in ("2021-02-29T00:00:00Z", "now", "2020-02-29 01:23:45"):
            with self.assertRaises(argparse.ArgumentTypeError):
                utc_time(bad)

    def test_generation_probes_and_aggregates_use_same_time(self):
        with closing(Encoder(self.root, self.schema, None, as_of=AT)) as enc:
            enc.runtime.begin("toy::1")
            sql = "SELECT x FROM t WHERE strftime('%Y') - strftime('%Y',x) >= 21"
            rows = execute(enc.conn, {"list": [sql]})
            self.assertEqual(rows["list"][0]["prev"], [["1999-10-01"]])
            self.assertEqual(enc.probe.exec_query("toy", sql)["preview"], [["1999-10-01"]])
            self.assertEqual(_get_sql_stats(enc.conn, sql, {})["filt_n"], 1)

    def test_random_result_reused_once_per_question(self):
        self.assertFalse(random_sql("SELECT 'RANDOM()' /* randomblob(2) */"))
        sql = "SELECT x, randomblob(3) FROM t ORDER BY RANDOM()"
        with closing(Encoder(self.root, self.schema, None, events=self.events)) as enc:
            enc.runtime.begin("toy::1")
            calls = []
            enc.conn.set_trace_callback(calls.append)
            enc.probe._conn("toy").set_trace_callback(calls.append)
            draws = execute(enc.conn, {"list": [sql, sql], "ddl": [sql]})
            probe = enc.probe.exec_query("toy", sql)
            self.assertEqual(probe["preview"], draws["list"][0]["prev"])
            self.assertEqual(len(probe["fset"]), 2)
            self.assertEqual(calls, [sql])
            enc.runtime.begin("toy::2")
            execute(enc.conn, {"a": [sql]})
            self.assertEqual(calls, [sql, sql])
        self.assertEqual([x["event"] for x in self.logged()],
                         ["first_result", "reuse_first_result", "first_result"])

    def test_snapshot_scope_and_integrity(self):
        folder = self.root / "private"
        def run(t=AT, sid="toy::1"):
            rt = Execution(self.db, as_of=t, events=self.events, random_cache=folder)
            rt.begin(sid)
            with closing(connect(self.db, runtime=rt)) as c:
                return query(c, "SELECT randomblob(8), x FROM t", "candidate", 5, "skip", sample=True)
        first = run()
        self.assertEqual(run(), first)
        self.assertEqual(self.logged()[-1]["event"], "snapshot_read")
        path, = folder.glob("*.json")
        path.write_text(path.read_text().replace('"checksum": "', '"checksum": "bad'), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            run()
        run(None)
        run(sid="toy::2")
        with closing(sqlite3.connect(self.db)) as c:
            c.execute("INSERT INTO t VALUES ('2002-01-01')")
            c.commit()
        self.assertEqual(len(run()[1]), 3)
        self.assertEqual(len(list(folder.glob("*.json"))), 4)

    def test_timeout_error_and_volatile_statistic(self):
        sql = "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM r WHERE x<100000) SELECT SUM(x) FROM r"
        with closing(Encoder(self.root, self.schema, None, events=self.events)) as enc:
            enc.runtime.begin("toy::7")
            self.assertIsNone(_exec_one(enc.conn, sql, timeout_s=0))
            self.assertFalse(enc.probe.exec_query("toy", sql, timeout=0)["ok"])
            self.assertIsNone(_exec_one(enc.conn, "SELECT unknown_field FROM t"))
            self.assertIsNone(_exec_one(enc.conn, "SELECT COUNT(*) FROM t WHERE random() > 0"))
            self.assertEqual(_exec_one(enc.conn, "SELECT COUNT(*) FROM t"), (2,))
        rows = self.logged()
        self.assertEqual([x["event"] for x in rows], ["timeout", "timeout", "sql_error", "volatile_probe"])
        self.assertEqual([x["fallback"] for x in rows[:2]], ["omit_statistic", "cluster_preview"])
        self.assertTrue(all(x["sample_id"] == "toy::7" for x in rows))
        self.assertNotIn("unknown_field", self.events.getvalue())

    def test_changed_clock_rejects_stale_input(self):
        pair = dict(sample_id="toy::1", i=0, j=1, pair_id="1/0", result_hashes=["a", "b"],
                    input_ids=[1], policy_version=POLICY_VERSION, prompt_version=VERIFIER, as_of=AT)
        pair["input_hash"] = fingerprint(pair)
        check_input(pair)
        with self.assertRaises(ValueError):
            check_input(dict(pair, as_of=None))
