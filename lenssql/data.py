import csv
import json
import re
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from . import prompts as p
from . import values as v
from .execution import resolve_db


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def records(path):
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def emit(f, record):
    f.write(json.dumps(record, ensure_ascii=False) + "\n")


def checked_db(name):
    if not re.fullmatch(r"[A-Za-z0-9_. -]+", name) or name in (".", ".."):
        raise ValueError(f"Invalid database name: {name!r}")
    return name


def bird_items(root, split, projections):
    if split not in {"train", "dev"}:
        raise ValueError(split)
    raw = read(root / f"{split}.json")
    schemas = {s["db_id"]: s for s in read(root / f"{split}_tables.json")}
    index = {str(r["question_id"] if split == "dev" else i + 1): r for i, r in enumerate(raw)}
    columns = {}
    for db, schema in schemas.items():
        columns[db] = {
            (schema["table_names_original"][t].casefold(), name.casefold()): i
            for i, (t, name) in enumerate(schema["column_names_original"])
            if t >= 0
        }
    seen = set()
    for record in read(projections):
        qid = int(record["question_id"])
        row = index[str(qid)]
        db = checked_db(row["db_id"])
        if (
            record["db_id"] != db
            or record.get("question", row["question"]).strip() != row["question"].strip()
            or qid in seen
        ):
            raise ValueError(f"Check {split} projection for question {qid}")
        seen.add(qid)
        mapped = None
        if "table_column_map" in record:
            mapped = [
                columns[db][(p.name(t).casefold(), p.column(c).casefold())]
                for t in record["table_column_map"]["schema_map"]
                for c in t["columns"]
            ]
        selected = record.get("selected", mapped)
        if mapped is not None and (len(mapped) != len(set(mapped)) or set(mapped) != set(selected)):
            raise ValueError(f"Projection indices disagree with schema_map for {db}::{qid}")
        if (
            not selected
            or len(selected) != len(set(selected))
            or not set(selected).issubset(columns[db].values())
        ):
            raise ValueError(f"Invalid column indices for {db}::{qid}")
        item = dict(
            sample_id=f"{db}::{qid}",
            db_id=db,
            question_id=qid,
            question=row["question"],
            evidence=row.get("evidence") or "",
            selected=selected,
            projection=record.get("table_column_map"),
        )
        if split == "train":
            item["target_SQL"] = row["SQL"].strip()
        yield item


def quote_ident(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def inspect_schema(path, schema, *, spider=False):
    physical, edges, examples = {}, set(), {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as c:
        c.execute("PRAGMA query_only=ON")
        if spider:
            c.text_factory = lambda b: b.decode("utf8", errors="ignore")
        for table in schema["table_names_original"]:
            physical[table] = {
                r[1]: r[2] for r in c.execute("SELECT * FROM pragma_table_info(?)", (table,))
            }
            edges_by_id = defaultdict(list)
            for r in c.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,)):
                edges_by_id[r[0]].append(r)
            for group in edges_by_id.values():
                _, _, ref, left, right, *_ = group[0]
                if len(group) == 1 and right:
                    edges.add(tuple(x.casefold() for x in (table, left, ref, right)))
            # Spider schemas can list sqlite_sequence. Keep the schema entry but
            # read value examples only from user tables.
            if spider and table.casefold().startswith("sqlite_"):
                continue
            for column in physical[table]:
                qt, qc = quote_ident(table), quote_ident(column)
                stop = time.monotonic() + 2
                c.set_progress_handler(lambda: time.monotonic() >= stop, 10000)
                try:
                    if spider:
                        vals = c.execute(f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT 4")
                        examples[table.lower() + "\t" + column.lower()] = [str(x)[:120] for x, in vals]
                        continue
                    vals, seen = [], set()
                    rows = c.execute(f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT 8")
                    for (val,) in rows:
                        if not str(val).strip() or str(val).strip() in seen:
                            continue
                        seen.add(str(val).strip())
                        vals.append(val if isinstance(val, (int, float)) else str(val).strip()[:48])
                        if len(vals) == 4:
                            break
                    examples[table.lower() + "\t" + column.lower()] = vals
                except sqlite3.OperationalError as err:
                    if "interrupted" not in str(err):
                        raise
                finally:
                    c.set_progress_handler(None, 0)
    return (physical, edges), examples


def descriptions(path):
    entries = {}
    for f in (path.parent / "database_description").glob("*.csv"):
        with f.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            for row in csv.DictReader(stream):
                row = {str(k).strip().lower(): str(val or "").strip() for k, val in row.items()}
                cn = row.get("original_column_name", "").lower()
                entries[f.stem.lower(), cn] = row
    return entries


class Catalog:
    def __init__(self, db_root, schema, *, dataset="bird"):
        self.schema = schema
        db = self.db = checked_db(schema["db_id"])
        path = resolve_db(db_root, db)
        self.physical, self.examples = (
            inspect_schema(path, schema, spider=True) if dataset == "spider" else inspect_schema(path, schema)
        )
        descriptions_by_column = descriptions(path)
        names, cols = schema["table_names_original"], schema["column_names_original"]
        pks = {
            i
            for group in schema["primary_keys"]
            for i in (group if isinstance(group, list) else [group])
        }
        tables = self.tables = []
        self.lookup = {}
        self.by_table, self.by_column = {}, {}
        for tn in names:
            t = dict(
                db_id=db,
                table_name=tn,
                original_table_name=tn,
                columns=[],
                primary_keys=[],
                foreign_keys=[],
            )
            tables.append(t)
            self.by_table[(db, tn.lower())] = t
        for i, (ti, cn) in enumerate(cols):
            if ti < 0 or cn == "*":
                continue
            tn = names[ti]
            meta = descriptions_by_column.get((tn.lower(), cn.lower()), {})
            ex = self.examples.get(tn.lower() + "\t" + cn.lower(), [])
            c = dict(
                col=cn,
                original_column_name=cn,
                type=schema["column_types"][i],
                description=meta.get("column_description", ""),
                value_description=meta.get("value_description", ""),
                examples=ex,
            )
            self.by_column[(db, tn.lower(), cn.lower())] = c
            self.lookup[i] = ti, c
            tables[ti]["columns"].append(c)
            if i in pks:
                tables[ti]["primary_keys"].append(cn)
        for i, j in schema["foreign_keys"]:
            ti, cn = cols[i]
            tj, rn = cols[j]
            tables[ti]["foreign_keys"].append(
                dict(column=cn, referenced_table=names[tj], referenced_column=rn)
            )

    def project(self, selected, train, *, dataset="bird", projection=None, reference=None):
        grouped = defaultdict(list)
        for i in selected:
            ti, c = self.lookup[i]
            grouped[ti].append(c)
        rows = [dict(self.tables[i], columns=sorted(cs, key=p.column)) for i, cs in grouped.items()]
        subset = {"schema_map": sorted(rows, key=p.name)}
        if dataset == "spider":
            if train:
                raise ValueError("Expected BIRD training inputs")
            if projection is not None:
                from copy import deepcopy
                subset = deepcopy(projection)
                for table in subset["schema_map"]:
                    for col in table["columns"]:
                        key = p.name(table).lower() + "\t" + p.column(col).lower()
                        if not col.get("examples"):
                            col["examples"] = self.examples.get(key, [])[:4]
            return subset
        if dataset != "bird":
            raise ValueError(dataset)
        if projection is not None or reference:
            subset = enrich_bird(self, projection or subset, reference)
        return p.enforce_candidate_boundary(subset)


def load_reference(path):
    """Read only the static schema fields, never question targets."""
    if path is None:
        return {}
    result = {}
    data = read(path)
    if isinstance(data, dict):
        data = [{"db_id": db, "schema_map": rows} for db, rows in data.items()]
    for row in data:
        db = row["db_id"]
        for t in row.get("table_column_map", row).get("schema_map", []):
            key = (db, p.name(t).lower())
            result.setdefault(key, dict(t, primary_keys=t.get("primary_keys") or [],
                                        foreign_keys=t.get("foreign_keys") or []))
            for col in t["columns"]:
                ck = (*key, p.column(col).lower())
                if ck not in result or (not result[ck].get("examples") and col.get("examples")):
                    result[ck] = col
    return result


def enrich_bird(catalog, projection, reference):
    from copy import deepcopy
    rows = []
    for table in projection["schema_map"]:
        key = (catalog.db, p.name(table).lower())
        t = dict(table)
        ref = (reference or {}).get(key, catalog.by_table.get(key))
        if ref:
            for field in ("table_name", "original_table_name", "primary_keys", "foreign_keys"):
                if field in ref:
                    t[field] = deepcopy(ref[field])
        cols = []
        for col in table["columns"]:
            ck = (*key, p.column(col).lower())
            rc = (reference or {}).get(ck, catalog.by_column.get(ck, {}))
            item = dict(col)
            if rc.get("examples") or not item.get("examples"):
                item["examples"] = deepcopy(rc.get("examples") or [])
            for field in ("description", "value_description"):
                if not item.get(field) and rc.get(field):
                    item[field] = rc[field]
            cols.append(item)
        t["columns"] = sorted(cols, key=p.column)
        rows.append(t)
    return {"schema_map": sorted(rows, key=p.name)}


def contexts(item, catalog, index, enums, train, *, dataset="bird", reference=None, independent=None):
    db, q, ev = item["db_id"], item["question"], item["evidence"]
    case = dict(
        db_id=db, question=q, evidence=ev, table_column_map=catalog.project(item["selected"], train, dataset=dataset,
            projection=item.get("projection"), reference=reference)
    )
    messages = p.render(case, db, catalog.physical, catalog.tables)[0]
    raw = messages[1]["content"]
    candidates = {(t.lower(), c.lower()) for t, c in v.parse_candidate_cols_from_prompt(raw)}
    mv1 = v.link_question(index, q, ev, candidates, top_k=10)
    mv2 = v.link_question_v2(index, enums, q, ev, candidates, top_k=12)
    if independent is not None:
        independent.extend(mv1)
    list_text = p.insert_before_hint_or_question(raw, [p.format_matched_values_block(mv1)])
    short = p.clean_fsql_user_for_road3(raw)
    cols, fks = p.build_additional_schema_blocks(catalog.schema, short)
    base_systems = [("v1", p.BASE_V1), ("a", p.BASE_A)] if train else [("a", p.BASE_A), ("b", p.BASE_B)]
    views = {"list": [messages[0], dict(role="user", content=list_text)]}
    for k, system in base_systems:
        values = mv1 if dataset == "spider" or k == "v1" else mv2
        base = p.insert_before_hint_or_question(short, [cols, fks, p.format_matched_values_block(values)])
        views[k] = [dict(role="system", content=system), dict(role="user", content=base)]
    return case, raw, mv2, views


def ddl_messages(item, tables, extra, fks, matched, tok, target=None, *, dataset="bird"):
    if dataset == "spider":
        content = p.build_dual_ddl_user_prompt(
            item["db_id"], item["question"], item.get("evidence") or "", tables, extra, fks, matched
        )
        return p.build_cdx_messages(content)
    levels = [
        (2, True, False),
        (0, True, False),
        (0, False, False),
        (0, False, True),
        (-1, False, True),
    ]
    for cap, desc, only in levels:
        content = p.build_dual_ddl_user_prompt(
            item["db_id"],
            item["question"],
            item.get("evidence", ""),
            tables,
            extra if cap >= 0 else None,
            fks if cap >= 0 else None,
            matched,
            add_example_cap=max(cap, 0),
            add_include_desc=desc,
            add_candidate_tables_only=only,
        )
        messages = p.build_cdx_messages(content)
        length = len(encode(tok, messages, "ddl", target, enforce_limit=False)[0])
        if length <= (4096 if target else 6144) or cap == -1:
            if length > 6144:
                raise ValueError(f"DDL prompt too long for {item['sample_id']}")
            return messages


def encode(tok, messages, arm, target=None, enforce_limit=True):
    prefix = "".join(
        "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages
    )
    prefix += "<|im_start|>assistant\n"
    ids = tok.encode(prefix, add_special_tokens=False).ids
    if target is None:
        return ids, 0
    answer = (
        json.dumps({"sql": target.strip()}, ensure_ascii=False)
        if arm == "list"
        else p.format_cdx_completion(target)
    )
    full = tok.encode(prefix + answer + "<|im_end|>\n", add_special_tokens=False).ids
    if full[: len(ids)] != ids or (enforce_limit and len(full) > 6144):
        raise ValueError("Training boundary or length mismatch")
    return full, len(full) - len(ids)
