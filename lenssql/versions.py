GENERATORS = {
    "list": "route_a_fsql_bm3_mv1_json_20261215_v1",
    "ddl": "road2_cdx_ddl_v1_20261203",
    "a": "road3_base_cot_v2a_nodistinct_bind_mv2_20261216",
    "b": "road3_base_cot_v2b_explicit_tcol_nodistinct_mv2_20261216",
}
# Version the text and serialization contracts, independently of manuscript revisions.
VERIFIER = "lenssql-verifier-quoted-v2"
POLICY_VERSION = "lenssql-consensus-v4"
MAX_INPUT = 6144
SHORTLIST_SIZE = 4
ROUTING_THRESHOLD = 12


TRAIN_GENERATORS = {k: GENERATORS[k] for k in ("list", "ddl", "a")}
TRAIN_GENERATORS["v1"] = "base-cot-v1-mv1"
SPIDER_GENERATORS = {k: version + "-spider" for k, version in GENERATORS.items()}
INDEPENDENT = {
    "direct": "phase1_column_focus_sql_json_20261125_v1",
    "reason": "base-short-reasoning-mv1-v1",
}
PROMPTS = frozenset([*GENERATORS.values(), *TRAIN_GENERATORS.values(),
                     *SPIDER_GENERATORS.values(), *INDEPENDENT.values()])
SCHEDULE_VERSION = "list-slot-replacement-v1"
FOLD_VERSION = "oof20261220"
MERGED_VERSION = "unadapted-base-24-v1"


def versions(split, dataset):
    if dataset not in {"bird", "spider"} or split not in {"train", "dev"}:
        raise ValueError("Unknown dataset or split")
    if split == "train":
        if dataset != "bird":
            raise ValueError("The generator training split is BIRD")
        return TRAIN_GENERATORS
    return SPIDER_GENERATORS if dataset == "spider" else GENERATORS
