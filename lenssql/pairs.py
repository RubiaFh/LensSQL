from pathlib import Path

from . import verify as v
from .data import Catalog, records
from .execution import (
    _exec_exact,
    build_3way_clusters_fixed,
    connect,
    extract_cdx_sql,
    resolve_db,
    weighted_clusters,
)
from .prompts import build_additional_schema_blocks, format_matched_values_block
from .versions import GENERATORS, VERIFIERS

PATHS = {"list": "fsql", "ddl": "cdx", "a": "base_cot", "b": "base_cot"}


def load_draws(folder, contexts):
    result = {r["sample_id"]: {} for r in contexts}
    for k, version in GENERATORS.items():
        for row in records(Path(folder) / (k + ".jsonl")):
            sid = row["sample_id"]
            if sid not in result or k in result[sid] or len(row["samples"]) != 6:
                raise ValueError(f"Missing, duplicate or unexpected samples: {k}/{sid}")
            if row.get("prompt_version") != version:
                raise ValueError(f"Wrong version: {k}/{sid}")
            result[sid][k] = [extract_cdx_sql(r["content"])[0] for r in row["samples"]]
        if not all(k in d for d in result.values()):
            raise ValueError(f"Incomplete sample file for {k}")
    return result


def execute(conn, draws):
    cache = {}
    result = {}
    for arm, queries in draws.items():
        result[arm] = []
        for sql in queries:
            if sql not in cache:
                st, h, n, prev = _exec_exact(conn, sql, 5.0)
                cache[sql] = dict(st=st, hash=h, nrows=n, prev=prev, sql=sql)
            result[arm].append(cache[sql])
    return result


def cluster(executed, views):
    arms = {"fsql": [], "cdx": [], "base_cot": []}
    for k in views:
        arms[PATHS[k]].extend(executed[k])
    return build_3way_clusters_fixed({"arms": arms})


def shortlist(executed):
    return [c for c in weighted_clusters(cluster(executed, PATHS), 0.5) if c["nrows"] > 0][:4]


def needs_verification(options):
    return len(options) > 1 and options[0]["votes"] < 12.0


class Encoder:
    def __init__(self, root, schema, tok):
        self.db = schema["db_id"]
        self.schema = schema
        self.tok = tok
        self.sidx = v._build_schema_index(schema)
        self.catalog = Catalog(root, schema)
        self.probe = v.DBProbeSession(root, {self.db: schema})
        self.conn = connect(resolve_db(root, self.db))

    def close(self):
        self.probe.close()
        self.conn.close()

    def encode(self, ctx, a, b, kind, cache):
        db = self.db
        m = ctx["matches"]
        vb = format_matched_values_block(m)
        if kind == "q":
            clean = v.extract_clean_context(ctx["raw"])
            ac, af = build_additional_schema_blocks(self.schema, clean)
            ids = v.encode_v4a_pair(
                self.tok, self.probe, db, self.schema, clean, ac, af, vb, a, b, cache["execution"]
            )
        else:
            ids, _ = v.encode_pasd_pair(
                self.tok,
                self.probe,
                db,
                ctx["question"],
                ctx["evidence"],
                self.schema,
                self.sidx,
                self.catalog.by_table,
                self.catalog.by_column,
                m,
                vb,
                a,
                b,
                cache["execution"],
            )
        if ids is None:
            return None
        text, _ = v.sanitize_prompt_text(self.tok.decode(ids))
        marker = "[Quick Diff & DB Facts]\n"
        facts = v.compute_v6_rich_sqlite_lines(self.conn, a["rep_sql"], b["rep_sql"], cache["stats"])
        if facts and marker in text:
            text = text.replace(marker, marker + "\n".join(facts) + "\n", 1)
        return self.tok.encode(text).ids

    def directions(self, ctx, options, pairs, kind, cache, training=False):
        sid = ctx["sample_id"]
        for index, (i, j) in enumerate(pairs):
            base = f"{sid}/{kind}/{index}"
            directions = []
            for orient, (x, y) in enumerate([(i, j), (j, i)]):
                a, b = options[x], options[y]
                ids = self.encode(ctx, a, b, kind, cache)
                if ids is None:
                    continue
                record = dict(
                    sample_id=sid,
                    db_id=self.db,
                    i=x,
                    j=y,
                    base_pair_id=base,
                    pair_id=base + f"/{orient}",
                    orient=orient,
                    votes_a=a["votes"],
                    votes_b=b["votes"],
                    prompt_version=VERIFIERS[kind],
                    input_ids=ids,
                )
                if training:
                    record.update(
                        label=orient,
                        distinct_a="DISTINCT" in a["rep_sql"].upper(),
                        distinct_b="DISTINCT" in b["rep_sql"].upper(),
                    )
                directions.append(record)
            if len(directions) == 2 or not training:
                yield from directions


def training_pairs(executed, gold, kind, validation):
    if validation:
        pools = [shortlist(executed)]
    elif kind == "q":
        pools = [cluster(executed, ("a", "b"))]
    else:
        pools = [cluster(executed, PATHS)] + [cluster(executed, [k]) for k in PATHS]
    seen = set()
    options = []
    pairs = []
    for pool in pools:
        pos = next((c for c in pool if c["hash"] == gold and c["nrows"]), None)
        if not pos:
            continue
        negs = [c for c in pool if c["hash"] != gold and c["nrows"]]
        for i, neg in enumerate(negs[:3]):
            if neg["hash"] in seen:
                continue
            differs = ("DISTINCT" in pos["rep_sql"].upper()) != (
                "DISTINCT" in neg["rep_sql"].upper()
            ) or len(pos["preview"][0]) != len(neg["preview"][0])
            if i == 1 and neg["votes"] < 2 and not differs:
                continue
            if i == 2 and (neg["votes"] < 2 or not differs):
                continue
            seen.add(neg["hash"])
            pairs.append((len(options), len(options) + 1))
            options.extend((pos, neg))
            if len(pairs) == 4:
                return options, pairs
    return options, pairs
