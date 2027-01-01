import json
from collections import defaultdict
from pathlib import Path

from . import verify as v
from .data import records
from .runtime import Execution
from .execution import (
    _exec_exact,
    cluster_results,
    connect,
    extract_sql,
    resolve_db,
    weighted_clusters,
)
from .prompts import build_additional_schema_blocks, format_matched_values_block, insert_before_hint_or_question
from .versions import versions, VERIFIER, MAX_INPUT, SHORTLIST_SIZE

PATHS = {"list": "list", "ddl": "ddl", "a": "base", "b": "base", "v1": "base"}
# The first draw breaks representative ties and supplies the initial cluster preview.
INFERENCE_ORDER = {"bird": ("list", "ddl", "b", "a"), "spider": ("list", "ddl", "a", "b")}


def load_draws(folder, contexts, split="dev", dataset="bird"):
    stamps = versions(split, dataset)
    if any(row.get("dataset") != dataset or row.get("versions") != stamps for row in contexts):
        raise ValueError("Input dataset or version mismatch. Regenerate contexts and samples together.")
    result = {r["sample_id"]: {} for r in contexts}
    for k, version in stamps.items():
        for row in records(Path(folder) / (k + ".jsonl")):
            sid = row["sample_id"]
            if sid not in result or k in result[sid] or len(row["samples"]) != 6:
                raise ValueError(f"Missing, duplicate or unexpected samples: {k}/{sid}")
            if row.get("prompt_version") != version:
                raise ValueError(f"Wrong version: {k}/{sid}")
            result[sid][k] = [extract_sql(r["content"])[0] for r in row["samples"]]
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
    arms = {"list": [], "ddl": [], "base": []}
    for k in views:
        arms[PATHS[k]].extend(executed[k])
    return cluster_results({"arms": arms})


def shortlist(executed, dataset="bird"):
    return weighted_clusters(cluster(executed, INFERENCE_ORDER[dataset]), 0.5)[:SHORTLIST_SIZE]


class Encoder:
    def __init__(self, root, schema, tok, *, as_of=None, events=None, random_cache=None):
        self.db = schema["db_id"]
        self.schema = schema
        self.tok = tok
        path = resolve_db(root, self.db)
        self.runtime = Execution(path, as_of=as_of, events=events, random_cache=random_cache)
        self.probe = v.DBProbeSession(root, {self.db: schema}, runtime=self.runtime)
        self.conn = connect(path, runtime=self.runtime)

    def close(self):
        self.probe.close()
        self.conn.close()

    def encode(self, ctx, a, b, cache):
        if "context" not in cache:
            clean = v.extract_clean_context(ctx["raw"])
            columns, keys = build_additional_schema_blocks(self.schema, clean)
            values = format_matched_values_block(ctx["matches"])
            cache["context"] = clean, columns, keys, values
        clean, columns, keys, values = cache["context"]
        facts, left, right = v.pair_evidence(
            self.probe, self.db, self.schema, a, b, exec_cache=cache["execution"]
        )

        def render(block):
            full = insert_before_hint_or_question(clean, [block, keys, values])
            messages = v.verifier_messages(full, left, right, facts)
            return v.render_qwen_prompt_prefix(messages)

        sql_a, sql_b = a["rep_sql"], b["rep_sql"]
        def encode_block(block):
            return self.tok.encode(render(block), add_special_tokens=False).ids

        prefix = encode_block(columns)
        if columns and len(prefix) > MAX_INPUT:
            prefix = encode_block(v.focused_columns(self.schema, clean, sql_a, sql_b))
            if len(prefix) > MAX_INPUT:
                prefix = encode_block("")
        if len(prefix) > MAX_INPUT:
            return None
        # The training tokenizer decodes the original chat prefix with special
        # tokens skipped. Keep the resulting role labels for scoring as well.
        text = self.tok.decode(prefix, skip_special_tokens=True)
        # Use the representatives for database evidence in both training and inference.
        extra = v.aggregate_evidence(self.conn, sql_a, sql_b, cache["stats"])
        marker = "[Quick Diff & DB Facts]\n"
        if extra and marker in text:
            enriched = text.replace(marker, marker + "\n".join(extra) + "\n", 1)
            if ctx.get("source") != "train" or len(self.tok.encode(enriched).ids) <= MAX_INPUT:
                text = enriched
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return ids if len(ids) <= MAX_INPUT else None

    def directions(self, ctx, options, pairs, cache, training=False):
        sid = ctx["sample_id"]
        for index, (i, j) in enumerate(pairs):
            base = f"{sid}/pair/{index}"
            if training:
                tag = "v6s1v" if options[i].get("src") == "val9_v4" else "v6s1"
                base = f"{tag}_{sid}_{index}"
            directions = []
            for orient, (x, y) in enumerate([(i, j), (j, i)]):
                a, b = options[x], options[y]
                ids = self.encode(ctx, a, b, cache)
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
                    prompt_version=VERIFIER,
                    input_ids=ids,
                )
                if training:
                    record.update(
                        label=orient, src=options[i].get("src"),
                        votes_a=a["votes"], votes_b=b["votes"],
                        distinct_a="DISTINCT" in a["rep_sql"].upper(),
                        distinct_b="DISTINCT" in b["rep_sql"].upper(),
                    )
                directions.append(record)
            if len(directions) == 2:
                yield from directions


def _cand(c: dict) -> dict:
    h = c.get("hash", c.get("res_hash"))
    if not h:
        h = f"r{c.get('rank', '')}_{c.get('nrows', 0)}_{str(c.get('preview', [])[:2])}"
    return {
        "rep_sql": c["rep_sql"],
        "hash": str(h),
        "nrows": int(c.get("nrows", 0)),
        "votes": float(c.get("votes", 1)),
        "preview": c.get("preview") or c.get("prev") or [],
        "cols": c.get("cols") or [],
        "is_correct": bool(c.get("is_correct", c.get("ok", False))),
    }


def _neg_sig(c: dict) -> str:
    return f"{c.get('nrows')}|{json.dumps((c.get('preview') or [])[:3], ensure_ascii=False)}"



def _differs_distinct_or_cols(pos_c: dict, neg_c: dict) -> bool:
    p_dist = "DISTINCT" in pos_c["rep_sql"].upper()
    n_dist = "DISTINCT" in neg_c["rep_sql"].upper()
    p_cols = len(pos_c.get("cols") or [])
    n_cols = len(neg_c.get("cols") or [])
    return (p_dist != n_dist) or (p_cols != n_cols)


def _select_hard_negs(pos_c: dict, negs: list[dict]) -> list[dict]:
    selected = [negs[0]]
    if len(negs) >= 2 and (negs[1]["votes"] >= 2 or _differs_distinct_or_cols(pos_c, negs[1])):
        selected.append(negs[1])
    if len(negs) >= 3 and negs[2]["votes"] >= 2 and _differs_distinct_or_cols(pos_c, negs[2]):
        selected.append(negs[2])
    return selected


def fresh_clusters(executed, gold):
    """Group fresh untuned draws by execution. Training uses the median SQL length."""
    groups = defaultdict(list)
    for arm in ("v1", "a"):
        for draw in executed[arm]:
            if draw["st"] == "ok" and draw["nrows"] > 0:
                groups[draw["hash"]].append(draw)
    result = []
    for h, rows in sorted(groups.items(), key=lambda entry: (-len(entry[1]), entry[0])):
        first = rows[0]
        sqls = sorted((r["sql"] for r in rows), key=len)
        result.append(dict(hash=h, rep_sql=sqls[len(rows)//2], votes=len(rows), nrows=first["nrows"],
                           cols=first.get("cols") or [], preview=first.get("prev") or [], is_correct=h == gold))
    return result


def validation_clusters(clusters):
    result = []
    for raw in clusters:
        if not raw["nrows"]:
            continue
        w = raw["arm_votes"]
        votes = w.get("list", w.get("fsql", 0)) + w.get("ddl", w.get("cdx", 0))
        votes += 0.5 * w.get("base", w.get("base_cot", 0))
        result.append(dict(raw, votes=votes))
    return sorted(result, key=lambda c: (-c["votes"], c["rank"]))[:SHORTLIST_SIZE]


def propose(fresh, merged=(), *, validation=False):
    """Fresh proposals precede the separately sampled, recontextualized Base pool."""
    options, pairs, seen = [], [], set()
    sources = [("val9_v4", fresh)] if validation else [
        ("fresh_v4_base12", fresh), ("merged24_v4rectx", merged)
    ]
    for src, pool in sources:
        candidates = [_cand(c) for c in pool if c["nrows"] > 0]
        pos = next((c for c in candidates if c["is_correct"]), None)
        negs = [c for c in candidates if not c["is_correct"]]
        if not pos or not negs:
            continue
        for neg in _select_hard_negs(pos, negs):
            if pos["hash"] == neg["hash"] or pos["rep_sql"].strip() == neg["rep_sql"].strip():
                continue
            sig = _neg_sig(neg)
            if not validation and sig in seen:
                continue
            seen.add(sig)
            pairs.append((len(options), len(options) + 1))
            options.extend((dict(pos, src=src), dict(neg, src=src)))
            if len(pairs) == 4:
                return options, pairs
    return options, pairs


def training_pairs(executed, gold, validation, merged=()):
    if validation:
        raw = cluster(executed, ("list", "ddl", "v1", "a"))
        return propose([dict(c, is_correct=c["hash"] == gold) for c in validation_clusters(raw)],
                       validation=True)
    return propose(fresh_clusters(executed, gold), merged)
