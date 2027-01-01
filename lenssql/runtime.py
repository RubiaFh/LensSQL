"""SQLite execution settings shared by candidate construction and verification."""
import argparse
import base64
import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from .display import protect_sql

UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def utc_time(value):
    try:
        stamp = datetime.strptime(value, UTC_FORMAT)
        if stamp.strftime(UTC_FORMAT) != value:
            raise ValueError
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("Expected a UTC timestamp such as 2026-12-22T04:45:00Z")
    return value


def clock_option(parser):
    parser.add_argument("--as-of", type=utc_time, metavar="UTC",
                        help="Explicit SQLite clock for replay. Omit to use real time.")


class Connection(sqlite3.Connection):
    """The private helper connection evaluates SQLite's own date arithmetic."""
    clock_helper = None
    runtime = None

    def close(self):
        try:
            super().close()
        finally:
            if self.clock_helper is not None:
                self.clock_helper.close()
                self.clock_helper = None


def install_clock(conn, as_of):
    if as_of is None:
        return
    instant = utc_time(as_of).replace("T", " ")[:-1]
    helper = conn.clock_helper = sqlite3.connect(":memory:")

    def date_func(name):
        # Only the time-value argument can stand for the clock. Keep formats,
        # modifiers, quoted SQL and output column names exactly as submitted.
        @lru_cache(maxsize=1024)
        def invoke(*args):
            values = list(args)
            index = int(name == "strftime")
            if len(values) == index:
                values.append(instant)
            elif len(values) > index and isinstance(values[index], str):
                token = values[index].lower()
                if token == "now":
                    values[index] = instant
                elif token in ("subsec", "subsecond"):
                    values.insert(index, instant)
            markers = ",".join("?" for _ in values)
            return helper.execute(f"SELECT {name}({markers})", values).fetchone()[0]
        return invoke

    names = ["date", "time", "datetime", "julianday", "strftime"]
    if sqlite3.sqlite_version_info >= (3, 38, 0):
        names.append("unixepoch")
    for name in names:
        conn.create_function(name, -1, date_func(name))
    if sqlite3.sqlite_version_info >= (3, 43, 0):
        def timediff(a, b):
            values = [instant if str(x).lower() == "now" else x for x in (a, b)]
            return helper.execute("SELECT timediff(?, ?)", values).fetchone()[0]
        conn.create_function("timediff", 2, timediff)
    conn.create_function("current_timestamp", 0, lambda: instant)
    conn.create_function("current_date", 0, lambda: instant[:10])
    conn.create_function("current_time", 0, lambda: instant[11:])


def random_sql(sql):
    return "random" in sql.lower() and bool(re.search(r"\brandom(?:blob)?\s*\(", protect_sql(sql)[0], re.I))


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def _cell(value):
    return {"blob": base64.b64encode(value).decode("ascii")} if isinstance(value, bytes) else value


def _restore(value):
    return base64.b64decode(value["blob"], validate=True) if isinstance(value, dict) else value


class Execution:
    """One database per instance. Never share sampled rows across questions."""
    def __init__(self, database, *, as_of=None, events=None, random_cache=None):
        self.database = Path(database)
        self.as_of = utc_time(as_of) if as_of is not None else None
        self.events = events
        self.random_cache = random_cache
        self.db_hash = None
        self.sample_id = None
        self.samples = {}

    def begin(self, sample_id):
        self.samples.clear()
        self.sample_id = sample_id

    def log(self, stage, sql, event, **fields):
        if self.events is not None:
            row = dict(sample_id=self.sample_id, as_of=self.as_of, stage=stage,
                       sql_sha256=digest(sql), event=event, **fields)
            print(json.dumps(row, ensure_ascii=False), file=self.events, flush=True)

    def _snapshot(self, sql):
        if self.random_cache is None:
            return None, None
        if not self.sample_id:
            raise ValueError("A random-result snapshot requires a sample ID")
        if self.db_hash is None:
            if Path(str(self.database) + "-wal").exists():
                raise ValueError("Use a static database snapshot without a WAL for random replay")
            with self.database.open("rb") as stream:
                self.db_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        key = dict(format=1, db_sha256=self.db_hash, as_of=self.as_of,
                   sample_id=self.sample_id, sql_sha256=digest(sql))
        return self.random_cache / (digest(json.dumps(key, sort_keys=True)) + ".json"), key

    def sample(self, sql, stage, fetch):
        if sql in self.samples:
            self.log(stage, sql, "reuse_first_result")
            return self.samples[sql]
        path, key = self._snapshot(sql)
        if path is not None and path.exists():
            obj = json.loads(path.read_bytes())
            if obj["key"] != key or digest(obj["payload"]) != obj["checksum"]:
                raise ValueError("Invalid random-result snapshot")
            cols, raw = json.loads(obj["payload"])
            result = cols, [tuple(map(_restore, row)) for row in raw]
            self.log(stage, sql, "snapshot_read")
        else:
            result = fetch()
            if result is None:
                return None
            if path is not None:
                cols, rows = result
                payload = json.dumps([cols, [list(map(_cell, row)) for row in rows]])
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf8") as stream:
                    json.dump(dict(key=key, payload=payload, checksum=digest(payload)), stream)
            self.log(stage, sql, "first_result", persisted=path is not None)
        self.samples[sql] = result
        return result


def query(conn, sql, stage, timeout, fallback, *, steps=20000, first=False, sample=False):
    """Return (column names, rows) or None. No SQL or cell values enter the event log."""
    runtime = getattr(conn, "runtime", None)

    def fetch():
        start = time.monotonic()
        timed_out = False

        def expired():
            nonlocal timed_out
            timed_out = time.monotonic() - start >= timeout
            return int(timed_out)

        conn.set_progress_handler(expired, steps)
        try:
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description or ()]
            rows = cur.fetchmany(1) if first else cur.fetchall()
            return cols, rows
        except (sqlite3.Error, ValueError, OverflowError, UnicodeError) as exc:
            if runtime is not None:
                runtime.log(stage, sql, "timeout" if timed_out else "sql_error",
                            timeout_s=timeout, elapsed_s=round(time.monotonic() - start, 6),
                            error=getattr(exc, "sqlite_errorname", type(exc).__name__), fallback=fallback)
            return None
        finally:
            conn.set_progress_handler(None, 0)

    if sample and runtime is not None and random_sql(sql):
        return runtime.sample(sql, stage, fetch)
    return fetch()
