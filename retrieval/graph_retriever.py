from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


_DIAG_WRITE_LOCK = threading.Lock()

_DIAG_DIR_CACHE: Optional[str] = None


@dataclass
class NodeItem:
    id: str
    name: str
    labels: List[str]
    table_name: Optional[str] = None
    original_name: Optional[str] = None
    table_original_name: Optional[str] = None
    score: float = 0.0
    description: str = ""
    value_description: str = ""
    examples: List[Any] = field(default_factory=list)
    source_types: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None

    @property
    def is_table(self):
        return "Table" in self.labels

    @property
    def is_column(self):
        return "Column" in self.labels


class GraphRAGRetriever:
    def __init__(
        self,
        neo4j_uri,
        neo4j_user,
        neo4j_password,
        embedder,
        reranker,
        schema_data: Optional[list] = None,
        neo4j_database: Optional[str] = None,
    ):

        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.neo4j_database = neo4j_database or os.environ["NEO4J_DATABASE"]

        self.embedder = embedder
        self.reranker = reranker
        self.schema = schema_data
        self.schema_lookup = {}
        self.db_id = ""
        if isinstance(self.schema, list):
            for table in self.schema:
                t_name = table.get("table_name")
                t_orig = table.get("original_table_name")
                if not self.db_id:
                    self.db_id = str(table.get("db_id") or "")
                if t_name:
                    self.schema_lookup[t_name] = table
                if t_orig:
                    self.schema_lookup[t_orig] = table

        self.use_db_id_filter = True

        self._lower_key_index: Dict[str, dict] = {}
        for _k, _v in self.schema_lookup.items():
            if isinstance(_k, str) and _k:
                self._lower_key_index[_k.lower()] = _v

        self._schema_column_universe_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None
        self._required_hints_cache: Optional[Dict[str, List[str]]] = None
        self._fk_graph_cache: Optional[Dict[str, List[str]]] = None

        self._domain_hints_cache: Dict[str, Any] = {}

        self.emb_threads = max(1, int(os.getenv("PPR_EMB_THREADS", "8")))
        self.tog_threads = int(os.getenv("TOG_MAX_THREADS", "4"))
        self.tog_expand_cols_per_table = max(1, int(os.getenv("TOG_EXPAND_COLS_PER_TABLE", "10")))
        self.tog_table_only = os.getenv("TOG_TABLE_ONLY", "1") == "1"
        self.tog_expand_small_table_threshold = max(
            1, int(os.getenv("TOG_EXPAND_SMALL_TABLE_THRESHOLD", "12"))
        )
        self.large_db_table_threshold = max(1, int(os.getenv("LARGE_DB_TABLE_THRESHOLD", "20")))
        self.tog_default_path_hops = max(1, int(os.getenv("TOG_PATH_HOPS", "4")))
        self.tog_max_tables_default = max(1, int(os.getenv("TOG_MAX_TABLES", "12")))
        self.tog_min_seed_score = max(0.0, float(os.getenv("TOG_MIN_SEED_SCORE", "0.0")))
        self.ppr_topk_tables_default = max(1, int(os.getenv("PPR_TOPK_TABLES", "10")))
        self.ppr_topk_columns_default = max(1, int(os.getenv("PPR_TOPK_COLUMNS", "50")))
        self.ppr_hops = max(0, int(os.getenv("PPR_HOPS", "1")))
        self.ppr_neighbor_cap = max(32, int(os.getenv("PPR_NEIGHBOR_CAP", "400")))
        self.ppr_dynamic_topk_enabled = os.getenv("PPR_DYNAMIC_TOPK_ENABLED", "1") == "1"
        self.ppr_table_min_conf = max(0.0, float(os.getenv("PPR_TABLE_MIN_CONF", "0.15")))
        self.ppr_column_min_conf = max(0.0, float(os.getenv("PPR_COLUMN_MIN_CONF", "0.05")))
        self.ppr_table_drop_ratio = max(0.0, min(1.0, float(os.getenv("PPR_TABLE_DROP_RATIO", "0.30"))))
        self.ppr_column_drop_ratio = max(
            0.0, min(1.0, float(os.getenv("PPR_COLUMN_DROP_RATIO", "0.25")))
        )
        self.ppr_table_min_keep = max(1, int(os.getenv("PPR_TABLE_MIN_KEEP", "4")))
        self.ppr_column_min_keep = max(1, int(os.getenv("PPR_COLUMN_MIN_KEEP", "12")))
        self.rerank_enabled = os.getenv("RERANK_ENABLED", "1") == "1"
        self.rerank_stage1_topn = max(1, int(os.getenv("RERANK_STAGE1_TOPN", "120")))
        self.rerank_stage2_topn = max(1, int(os.getenv("RERANK_STAGE2_TOPN", "80")))
        self.rerank_min_score = float(os.getenv("RERANK_MIN_SCORE", "0.15"))
        self.rerank_weight = float(os.getenv("RERANK_WEIGHT", "0.45"))
        self.rerank_large_db_strict = os.getenv("RERANK_LARGE_DB_STRICT", "1") == "1"
        self.rerank_large_db_max_cols_per_table = max(
            1, int(os.getenv("RERANK_LARGE_DB_MAX_COLS_PER_TABLE", "6"))
        )
        self.rerank_stage1_filter = os.getenv("RERANK_STAGE1_FILTER", "0") == "1"
        self.rerank_stage2_quantile = min(
            0.95, max(0.05, float(os.getenv("RERANK_STAGE2_QUANTILE", "0.55")))
        )
        self.rerank_stage2_min_keep_per_table = max(
            1, int(os.getenv("RERANK_STAGE2_MIN_KEEP_PER_TABLE", "2"))
        )
        self.rerank_stage2_max_keep_per_table = max(
            1, int(os.getenv("RERANK_STAGE2_MAX_KEEP_PER_TABLE", "8"))
        )

        self.rewrite_enabled = os.getenv("QUERY_REWRITE_ENABLED", "1") == "1"
        self.tog_enabled = os.getenv("TOG_ENABLED", "0") == "1"
        self.rewrite_critic_enabled = os.getenv("REWRITE_CRITIC_ENABLED", "0") == "1"
        self.recall_boost = os.getenv("RETRIEVAL_RECALL_BOOST", "1") == "1"
        self.ppr_score_threshold_kw = float(os.getenv("PPR_SCORE_THRESHOLD_KW", "0"))
        self.ppr_score_threshold_query = float(os.getenv("PPR_SCORE_THRESHOLD_QUERY", "0"))
        self.ppr_seed_k = int(os.getenv("PPR_SEED_K_EACH", "5"))
        self.evidence_seed_score_boost = float(os.getenv("EVIDENCE_SEED_SCORE_BOOST", "0.85"))
        self.ppr_alpha = float(os.getenv("PPR_ALPHA", "0.15"))
        self.evidence_seed_max_tables = max(1, int(os.getenv("EVIDENCE_SEED_MAX_TABLES", "4")))
        self.evidence_seed_max_cols = max(1, int(os.getenv("EVIDENCE_SEED_MAX_COLS_PER_TABLE", "4")))
        self.strict_value_hit_max_tables = max(1, int(os.getenv("STRICT_VALUE_HIT_MAX_TABLES", "3")))
        self.strict_value_hit_max_cols = max(1, int(os.getenv("STRICT_VALUE_HIT_MAX_COLS", "3")))
        self.required_inject_max_nodes = max(0, int(os.getenv("REQUIRED_INJECT_MAX_NODES", "12")))
        self.recall_fallback_cols_per_table = max(
            4, int(os.getenv("RECALL_FALLBACK_COLS_PER_TABLE", "8"))
        )
        self.evidence_literal_rewrite_threshold = float(
            os.getenv("EVIDENCE_LITERAL_REWRITE_THRESHOLD", "5.5")
        )
        self.evidence_literal_trace_threshold = float(
            os.getenv("EVIDENCE_LITERAL_TRACE_THRESHOLD", "4.0")
        )
        self.tog_expand_full_columns_min_anchor_score = float(
            os.getenv("TOG_EXPAND_FULL_COLUMNS_MIN_ANCHOR_SCORE", "0.60")
        )
        self.expand_semantic_weight = max(
            0.0, min(1.0, float(os.getenv("EXPAND_SEMANTIC_WEIGHT", "0.70")))
        )
        self.expand_overlap_weight = max(
            0.0, min(1.0, float(os.getenv("EXPAND_OVERLAP_WEIGHT", "0.15")))
        )
        self.expand_structural_weight = max(
            0.0, min(1.0, float(os.getenv("EXPAND_STRUCTURAL_WEIGHT", "0.15")))
        )
        self.expand_prompt_col_ratio = max(
            0.2, min(1.0, float(os.getenv("EXPAND_PROMPT_COL_RATIO", "0.80")))
        )
        self.expand_prompt_min_cols_per_table = max(
            1, int(os.getenv("EXPAND_PROMPT_MIN_COLS_PER_TABLE", "2"))
        )
        self.expand_prompt_max_cols_per_table = max(
            1, int(os.getenv("EXPAND_PROMPT_MAX_COLS_PER_TABLE", "10"))
        )
        self.expand_prompt_global_col_cap = max(
            20, int(os.getenv("EXPAND_PROMPT_GLOBAL_COL_CAP", "9999"))
        )
        self.expand_prompt_global_token_budget = max(
            500, int(os.getenv("EXPAND_PROMPT_GLOBAL_TOKEN_BUDGET", "8500"))
        )
        self.expand_prompt_col_desc_char_cap = max(
            32, int(os.getenv("EXPAND_PROMPT_COL_DESC_CHAR_CAP", "100"))
        )

        self.semantic_consistency_max_add = max(0, int(os.getenv("SEMANTIC_CONSISTENCY_MAX_ADD", "2")))
        self.semantic_consistency_min_score = float(os.getenv("SEMANTIC_CONSISTENCY_MIN_SCORE", "6.5"))
        self.sparse_repair_only_if_missing_hard = (
            os.getenv("SPARSE_REPAIR_ONLY_IF_MISSING_HARD", "1") == "1"
        )
        self.required_inject_non_strict_min_align = float(
            os.getenv("REQUIRED_INJECT_NON_STRICT_MIN_ALIGN", "4.5")
        )
        self.tog_expand_min_col_score = float(os.getenv("TOG_EXPAND_MIN_COL_SCORE", "1.2"))

        self.final_score_weight_rerank = max(0.0, float(os.getenv("FINAL_SCORE_WEIGHT_RERANK", "0.45")))
        self.final_score_weight_evidence = max(
            0.0, float(os.getenv("FINAL_SCORE_WEIGHT_EVIDENCE", "0.30"))
        )
        self.final_score_weight_structure = max(
            0.0, float(os.getenv("FINAL_SCORE_WEIGHT_STRUCTURE", "0.15"))
        )
        self.final_score_weight_prior = max(0.0, float(os.getenv("FINAL_SCORE_WEIGHT_PRIOR", "0.10")))

        self.rerank_global_col_cap_phase1 = max(8, int(os.getenv("RERANK_GLOBAL_COL_CAP_PHASE1", "72")))
        self.rerank_global_col_cap_phase2 = max(8, int(os.getenv("RERANK_GLOBAL_COL_CAP_PHASE2", "36")))
        self.post_prune_per_table_soft_cap = max(
            1, int(os.getenv("POST_PRUNE_PER_TABLE_SOFT_CAP", "3"))
        )
        self.post_prune_global_soft_cap = max(8, int(os.getenv("POST_PRUNE_GLOBAL_SOFT_CAP", "28")))
        self.phase1_column_align_weight = max(
            0.0, min(1.0, float(os.getenv("PHASE1_COLUMN_ALIGN_WEIGHT", "0.35")))
        )
        self.phase1_column_min_align = float(os.getenv("PHASE1_COLUMN_MIN_ALIGN", "0.80"))
        self.phase1_per_table_column_cap = max(0, int(os.getenv("PHASE1_PER_TABLE_COLUMN_CAP", "0")))
        self.semantic_schema_match_enabled = os.getenv("SEMANTIC_SCHEMA_MATCH_ENABLED", "1") == "1"
        self.semantic_table_match_min_score = float(os.getenv("SEMANTIC_TABLE_MATCH_MIN_SCORE", "0.56"))
        self.semantic_table_match_min_margin = float(
            os.getenv("SEMANTIC_TABLE_MATCH_MIN_MARGIN", "0.04")
        )
        self.semantic_column_match_min_score = float(
            os.getenv("SEMANTIC_COLUMN_MATCH_MIN_SCORE", "0.58")
        )
        self.semantic_column_match_min_margin = float(
            os.getenv("SEMANTIC_COLUMN_MATCH_MIN_MARGIN", "0.03")
        )
        self.rewrite_hard_gate_enabled = os.getenv("REWRITE_HARD_GATE_ENABLED", "0") == "1"
        self.rewrite_soft_fallback_enabled = os.getenv("REWRITE_SOFT_FALLBACK_ENABLED", "1") == "1"
        self.rewrite_cache_enabled = os.getenv("REWRITE_CACHE_ENABLED", "0") == "1"
        self.rewrite_cache_path = str(os.getenv("REWRITE_CACHE_PATH", "") or "").strip()
        self.rewrite_cache_only = os.getenv("REWRITE_CACHE_ONLY", "0") == "1"
        self.rewrite_cache_fallback_to_llm = os.getenv("REWRITE_CACHE_FALLBACK_TO_LLM", "1") == "1"
        self.rewrite_schema_topk = max(1, int(os.getenv("REWRITE_SCHEMA_TOPK", "5")))
        self.rewrite_schema_min_score = max(
            0.0, min(1.0, float(os.getenv("REWRITE_SCHEMA_MIN_SCORE", "0.65")))
        )
        self.rewrite_schema_mention_boost_enabled = (
            os.getenv("REWRITE_SCHEMA_MENTION_BOOST_ENABLED", "1") == "1"
        )
        self.rewrite_schema_mention_boost_evidence = max(
            0.0, min(1.0, float(os.getenv("REWRITE_SCHEMA_MENTION_BOOST_EVIDENCE", "0.30")))
        )
        self.rewrite_schema_mention_boost_question = max(
            0.0, min(1.0, float(os.getenv("REWRITE_SCHEMA_MENTION_BOOST_QUESTION", "0.15")))
        )
        self.rewrite_schema_mention_score_cap = max(
            0.0, min(1.0, float(os.getenv("REWRITE_SCHEMA_MENTION_SCORE_CAP", "1.0")))
        )
        self.rewrite_column_topk = max(1, int(os.getenv("REWRITE_COLUMN_TOPK", "25")))
        self.rewrite_column_min_score = max(
            0.0, min(1.0, float(os.getenv("REWRITE_COLUMN_MIN_SCORE", "0.6")))
        )
        self.rewrite_column_max_for_llm = max(1, int(os.getenv("REWRITE_COLUMN_MAX_FOR_LLM", "10")))
        self.phase1_only = True
        self.phase2_only = os.getenv("PHASE2_ONLY", "0") == "1"
        self.phase2_table_filtering_enabled = os.getenv("PHASE2_TABLE_FILTERING", "0") == "1"
        self.phase1_split_stop = str(os.getenv("PHASE1_SPLIT_STOP", "none") or "none").strip().lower()
        self.phase1a_output_mode = (
            str(os.getenv("PHASE1A_OUTPUT_MODE", "topk_with_parent") or "topk_with_parent")
            .strip()
            .lower()
        )
        if self.phase1_split_stop not in {"none", "phase1a"}:
            self.phase1_split_stop = "none"
        if self.phase1a_output_mode not in {"raw", "topk", "topk_with_parent"}:
            self.phase1a_output_mode = "topk_with_parent"

        self._query_embedding_cache: Optional[List[float]] = None
        self._query_context_cache: Optional[Dict[str, Any]] = None
        self._query_context_cache_key: Optional[Tuple[Any, ...]] = None
        self._required_hints_cache_key: Optional[Tuple[Any, ...]] = None
        self._stage_trace: List[Dict[str, Any]] = []
        self._stage_trace_last_cols: Set[str] = set()
        self._stage_trace_name_counter: Dict[str, int] = {}
        self._adaptive_budget_cache: Optional[Dict[str, Any]] = None
        self._name_embedding_cache: Dict[str, List[float]] = {}
        self._semantic_table_cache: Dict[Tuple[str, str], str] = {}
        self._semantic_column_cache: Dict[Tuple[str, str, str], str] = {}
        self._rewrite_cache_loaded: bool = False
        self._rewrite_cache_by_id: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._rewrite_cache_by_text: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._phase2_v2_col_stats: Optional[Dict[str, Any]] = None

        self._norm_table_lookup: Dict[str, str] = {}
        if isinstance(self.schema, list):
            for _table in self.schema:
                if not isinstance(_table, dict):
                    continue
                t1 = str(_table.get("table_name") or "").strip()
                t2 = str(_table.get("original_table_name") or "").strip()
                canonical = t1 or t2
                if not canonical:
                    continue
                for v in [t1, t2, canonical]:
                    if isinstance(v, str) and v.strip():
                        self._norm_table_lookup[self._normalize_name_key(v)] = canonical

    def _build_rewrite_from_cache(
        self,
        query: Dict[str, Any],
        cached_rewrite: Dict[str, Any],
        normalized_time_constraints: Optional[Dict[str, Any]] = None,
        normalized_time_hint_text: str = "",
    ) -> Dict[str, Any]:
        out = self._normalize_rewrite_output(cached_rewrite, query)
        out["normalized_time_constraints"] = (
            out.get("normalized_time_constraints")
            if isinstance(out.get("normalized_time_constraints"), dict)
            else (normalized_time_constraints or {})
        )
        out["normalized_time_hint_text"] = str(
            out.get("normalized_time_hint_text") or normalized_time_hint_text
        )
        out["soft_fallback_applied"] = bool(out.get("soft_fallback_applied", False))
        out["fallback_trigger_source"] = str(out.get("fallback_trigger_source") or "none")
        return out

    def close(self):
        self.driver.close()

    def retrieve_schema_subgraph(self, query: Dict) -> Dict[str, Any]:

        final_nodes, reasoning_context = self._neuro_symbolic_retrieve(query)

        include_scores = os.getenv("PHASE_EXPORT_SCORES", "0") == "1"
        final_map = self._build_map_from_nodes(final_nodes, include_scores=include_scores)
        out: Dict[str, Any] = {
            "schema_map": final_map,
            "reasoning_context": reasoning_context,
            "phase1_config_version": os.getenv("PHASE1_CONFIG_VERSION", "unversioned"),
            "embedding_version": os.getenv("PHASE1_EMBEDDING_VERSION", "unversioned"),
            "embedding_fingerprint": os.getenv("PHASE1_EMBEDDING_FINGERPRINT", "unversioned"),
        }
        if os.getenv("PHASE_EXPORT_BUNDLE", "0") == "1":
            out["phase1_bundle"] = self._build_phase_feature_bundle(final_nodes)
        return out

    def _build_phase_feature_bundle(self, nodes: Dict[str, NodeItem]) -> Dict[str, Any]:

        tables: List[Dict[str, Any]] = []
        columns: List[Dict[str, Any]] = []
        for n in nodes.values():
            payload = {
                "id": str(n.id or ""),
                "name": str(n.name or ""),
                "original_name": str(n.original_name or ""),
                "score": float(n.score or 0.0),
                "source_types": list(n.source_types) if isinstance(n.source_types, list) else [],
                "description": str(n.description or ""),
                "value_description": str(n.value_description or ""),
                "examples": list(n.examples) if isinstance(n.examples, list) else [],
            }
            if n.is_table:
                tables.append(
                    {
                        **payload,
                        "table_name": str(n.name or ""),
                        "table_original_name": str(n.original_name or ""),
                    }
                )
            elif n.is_column:
                columns.append(
                    {
                        **payload,
                        "table_name": str(n.table_name or ""),
                        "table_original_name": str(n.table_original_name or ""),
                        "column_name": str(n.name or ""),
                        "column_original_name": str(n.original_name or ""),
                    }
                )
        return {
            "version": 1,
            "config_version": os.getenv("PHASE1_CONFIG_VERSION", "unversioned"),
            "embedding_version": os.getenv("PHASE1_EMBEDDING_VERSION", "unversioned"),
            "embedding_fingerprint": os.getenv("PHASE1_EMBEDDING_FINGERPRINT", "unversioned"),
            "tables": tables,
            "columns": columns,
        }

    def _neuro_symbolic_retrieve(self, query: Dict) -> Tuple[Dict[str, NodeItem], Dict[str, Any]]:

        reasoning_context = {
            "original_question": query.get("question", ""),
            "original_evidence": query.get("evidence", ""),
            "rewrite_result": None,
            "pruning_decision": None,
            "recovery_applied": False,
        }

        self._schema_column_universe_cache = None
        self._required_hints_cache = None
        self._fk_graph_cache = None
        self._query_embedding_cache = None
        self._query_context_cache = None
        self._query_context_cache_key = None
        self._required_hints_cache_key = None
        self._stage_trace = []
        self._stage_trace_last_cols = set()
        self._stage_trace_name_counter = {}
        self._adaptive_budget_cache = None

        normalized_time_constraints = self._normalize_time_constraints(query)
        normalized_time_hint_text = self._build_time_hint_text(normalized_time_constraints)
        rewrite_source = "disabled"
        rewrite_cache_hit = False
        cached = query["rewrite"]
        rewrite_query = self._build_rewrite_from_cache(
            query, cached, normalized_time_constraints, normalized_time_hint_text
        )
        query["retrieved_top25_columns"] = list(cached.get("retrieved_top25_columns", []))
        rewrite_query["retrieved_top25_columns"] = query["retrieved_top25_columns"]
        rewrite_source = "input"
        rewrite_cache_hit = True
        rewrite_query["evidence"] = query.get("evidence", "")
        rewrite_query["question"] = query.get("question", "")
        rewrite_query["original_question"] = query.get("question", "")
        rewrite_query["original_evidence"] = query.get("evidence", "")

        rewrite_query["db_id"] = query.get("db_id", "")
        rewrite_query["question_id"] = query.get("question_id", "")

        if "retrieved_top25_columns" in query:
            rewrite_query["retrieved_top25_columns"] = query["retrieved_top25_columns"]
        rewrite_query["normalized_time_constraints"] = rewrite_query.get(
            "normalized_time_constraints", normalized_time_constraints
        )
        rewrite_query["normalized_time_hint_text"] = rewrite_query.get(
            "normalized_time_hint_text", normalized_time_hint_text
        )
        rewritten_question = rewrite_query.get("rewritten_question", query.get("question", ""))
        keywords = self._dedupe_preserve_order(
            [k.strip().lower() for k in rewrite_query.get("keywords", []) if isinstance(k, str)]
        )
        required_hints = self._extract_required_schema_hints(rewrite_query)
        hint_keywords: List[str] = []
        for t_name, cols in required_hints.items():
            hint_keywords.append(t_name)
            for c_name in cols:
                hint_keywords.append(c_name)
                hint_keywords.append(f"{t_name}.{c_name}")
        keywords = self._dedupe_preserve_order(keywords + [k.lower() for k in hint_keywords])
        rewrite_query["keywords"] = keywords
        reasoning_trace = rewrite_query.get("reasoning_trace", [])

        reasoning_context["rewrite_result"] = {
            "rewritten_question": rewritten_question,
            "keywords": keywords,
            "complexity_label": rewrite_query.get("complexity_label", "medium"),
            "complexity_score": float(rewrite_query.get("complexity_score", 0.5) or 0.5),
            "complexity_confidence": float(rewrite_query.get("complexity_confidence", 0.5) or 0.5),
            "complexity_rationale": str(rewrite_query.get("complexity_rationale", "")),
            "soft_fallback_applied": bool(rewrite_query.get("soft_fallback_applied", False)),
            "rewrite_disabled": not self.rewrite_enabled,
            "rewrite_source": rewrite_source,
            "rewrite_cache_hit": rewrite_cache_hit,
        }

        logger.info(
            f"Rewritten Query: {rewritten_question} \n Keywords: {keywords} \n reasoning_trace: {reasoning_trace}"
        )

        candidate_nodes = self._embeddings_retrieve(rewrite_query)
        logger.info(f"Phase 1: Retrieved {len(candidate_nodes)} candidate nodes.")

        if not candidate_nodes:
            return {}, reasoning_context

        if self.phase1_only:
            reasoning_context["phase1_only"] = True
            reasoning_context["phase1_split_stop"] = self.phase1_split_stop
            reasoning_context["phase1a_output_mode"] = self.phase1a_output_mode
            reasoning_context["pruning_decision"] = {
                "expanded_count": len(candidate_nodes),
                "final_count": len(candidate_nodes),
                "llm_decision": {
                    "mode": "phase1_only",
                    "is_sufficient": True,
                    "missing_info": "",
                },
                "recovery_info": None,
                "dynamic_pruning": None,
                "fusion_top_nodes": [],
            }
            reasoning_context["stage_trace"] = list(self._stage_trace)
            return candidate_nodes, reasoning_context
        raise ValueError("Graph retrieval only")

    def _embeddings_retrieve(self, query: Dict[str, Any]) -> Dict[str, NodeItem]:

        keywords = query.get("keywords", [])
        rewritten_question = query.get("rewritten_question")

        kw_confidence_map: Dict[str, float] = {}
        HIGH_CONF_THRESH = float(os.getenv("EMB_HIGH_CONF_THRESH", "0.50"))
        HIGH_CONF_SEED_K_BOOST = int(os.getenv("EMB_HIGH_CONF_SEED_K_BOOST", "3"))
        HIGH_CONF_THRESH_DROP = float(os.getenv("EMB_HIGH_CONF_THRESH_DROP", "0.05"))
        for b in query.get("literal_bindings", []):
            if not isinstance(b, dict):
                continue
            cc = b.get("candidate_column", "")
            conf = float(b.get("confidence", 0.0) or 0.0)
            if isinstance(cc, str) and cc and conf > 0:
                kw_confidence_map[cc.lower()] = conf
                if "." in cc:
                    col_part = cc.rsplit(".", 1)[-1].lower()
                    if col_part not in kw_confidence_map:
                        kw_confidence_map[col_part] = conf

        target_items = keywords + [rewritten_question]
        embeddings_map = self._parallel_get_embeddings(target_items)

        if isinstance(rewritten_question, str) and rewritten_question in embeddings_map:
            self._query_embedding_cache = embeddings_map.get(rewritten_question)
        else:
            self._query_embedding_cache = None

        if not embeddings_map:
            return {}

        seed_nodes_map: Dict[str, NodeItem] = {}

        threshold_kw = self.ppr_score_threshold_kw
        threshold_query = self.ppr_score_threshold_query
        seed_k = self.ppr_seed_k

        with self.driver.session(database=self.neo4j_database) as session:
            for text, emb in embeddings_map.items():
                is_query = text == rewritten_question
                if is_query:
                    threshold = threshold_query
                    cur_seed_k = seed_k
                else:
                    text_lower = text.lower()
                    kw_conf = kw_confidence_map.get(text_lower, 0.0)
                    if kw_conf >= HIGH_CONF_THRESH:
                        threshold = max(0.0, threshold_kw - HIGH_CONF_THRESH_DROP)
                        cur_seed_k = seed_k + HIGH_CONF_SEED_K_BOOST
                    else:
                        threshold = threshold_kw
                        cur_seed_k = seed_k

                if self.db_id and self.use_db_id_filter:
                    res = session.run(
                        """
                        MATCH (t:Table {db_id: $db_id})-[:CONTAINS_COLUMN]->(n:Column {db_id: $db_id})
                        WHERE n.embedding IS NOT NULL
                        WITH t, n, vector.similarity.cosine(n.embedding, $emb) AS score
                        WHERE score >= $thresh
                        RETURN elementId(n) as id,
                               n.name as name,
                               n.original_name as original_name,
                               labels(n) as labels,
                               n.table_name as table_name,
                               t.original_name as table_original_name,
                               n.description as description,
                               properties(n)['value_description'] as value_description,
                               properties(n)['examples'] as examples,
                               properties(n)['sample_values'] as sample_values,
                               score
                        ORDER BY score DESC
                        LIMIT $k
                    """,
                        k=cur_seed_k,
                        emb=emb,
                        thresh=threshold,
                        db_id=self.db_id,
                    )
                else:
                    res = session.run(
                        """
                        CALL db.index.vector.queryNodes('column_embedding', $k, $emb)
                        YIELD node AS n, score
                        WHERE score >= $thresh
                        MATCH (t:Table {name: n.table_name})
                        RETURN elementId(n) as id,
                               n.name as name,
                               n.original_name as original_name,
                               labels(n) as labels,
                               n.table_name as table_name,
                               t.original_name as table_original_name,
                               n.description as description,
                               properties(n)['value_description'] as value_description,
                               properties(n)['examples'] as examples,
                               properties(n)['sample_values'] as sample_values,
                               score
                    """,
                        k=cur_seed_k,
                        emb=emb,
                        thresh=threshold,
                    )
                self._parse_neo4j_result_to_nodes(res, seed_nodes_map)

                if self.db_id and self.use_db_id_filter:
                    res = session.run(
                        """
                        MATCH (n:Table {db_id: $db_id})
                        WHERE n.embedding IS NOT NULL
                        WITH n, vector.similarity.cosine(n.embedding, $emb) AS score
                        WHERE score >= $thresh
                        RETURN elementId(n) as id,
                               n.name as name,
                               n.original_name as original_name,
                               labels(n) as labels,
                               null as table_name,
                               null as table_original_name,
                               n.description as description,
                               properties(n)['value_description'] as value_description,
                               properties(n)['examples'] as examples,
                               properties(n)['sample_values'] as sample_values,
                               score
                        ORDER BY score DESC
                        LIMIT $k
                    """,
                        k=cur_seed_k,
                        emb=emb,
                        thresh=threshold,
                        db_id=self.db_id,
                    )
                else:
                    res = session.run(
                        """
                        CALL db.index.vector.queryNodes('table_embedding', $k, $emb)
                        YIELD node AS n, score
                        WHERE score >= $thresh
                        RETURN elementId(n) as id,
                               n.name as name,
                               n.original_name as original_name,
                               labels(n) as labels,
                               null as table_name,
                               null as table_original_name,
                               n.description as description,
                               properties(n)['value_description'] as value_description,
                               properties(n)['examples'] as examples,
                               properties(n)['sample_values'] as sample_values,
                               score
                    """,
                        k=cur_seed_k,
                        emb=emb,
                        thresh=threshold,
                    )
                self._parse_neo4j_result_to_nodes(res, seed_nodes_map)

        if not seed_nodes_map:
            return {}

        table_first_seed_enabled = os.getenv("TABLE_FIRST_SEED_ENABLED", "0") == "1"
        if table_first_seed_enabled:
            _tf_q_lower = str(query.get("question") or query.get("original_question") or "").lower()
            _tf_e_lower = str(query.get("evidence") or "").lower()
            _tf_kw_list = [str(k).lower() for k in (query.get("keywords") or []) if isinstance(k, str)]
            _tf_source_texts = f"{' '.join(_tf_kw_list)} {_tf_q_lower} {_tf_e_lower}".lower()
            _tf_source_tokens: Set[str] = set()
            for _tf_w in re.split(r"[^a-z0-9_]+", _tf_source_texts):
                if len(_tf_w) >= 2:
                    _tf_source_tokens.add(_tf_w)

            _tf_max_tables = max(1, int(os.getenv("TABLE_FIRST_SEED_MAX_TABLES", "2")))
            _tf_matched_tables: List[str] = []
            if isinstance(self.schema, list):
                for _tf_table in self.schema:
                    if len(_tf_matched_tables) >= _tf_max_tables:
                        break
                    if not isinstance(_tf_table, dict):
                        continue
                    _tf_t_name = str(_tf_table.get("table_name") or "").strip()
                    _tf_t_orig = str(_tf_table.get("original_table_name") or "").strip()
                    if not _tf_t_name:
                        continue

                    _tf_name_hit = False
                    for _tf_name_variant in [_tf_t_name, _tf_t_orig]:
                        if not _tf_name_variant:
                            continue
                        _tf_variant_lower = _tf_name_variant.lower().replace("_", " ")
                        _tf_name_tokens = [
                            t for t in re.split(r"[\s_]+", _tf_variant_lower) if len(t) >= 2
                        ]

                        _tf_overlap_count = sum(1 for t in _tf_name_tokens if t in _tf_source_tokens)
                        if _tf_overlap_count > 0 and _tf_overlap_count >= max(
                            1, len(_tf_name_tokens) // 2
                        ):
                            _tf_name_hit = True
                            break

                        if _tf_variant_lower in _tf_source_texts:
                            _tf_name_hit = True
                            break
                    if _tf_name_hit:
                        _tf_t_canonical = self._canonical_table_name(_tf_t_name) or _tf_t_name
                        _tf_has_seed_col = any(
                            n.is_column
                            and (self._canonical_table_name(n.table_name or "") or n.table_name)
                            == _tf_t_canonical
                            for n in seed_nodes_map.values()
                        )
                        if not _tf_has_seed_col:
                            _tf_matched_tables.append(_tf_t_canonical)

            if _tf_matched_tables:
                _tf_inject_schema: Dict[str, List[str]] = {}
                for _tf_t in _tf_matched_tables:
                    _tf_t_obj = self.schema_lookup.get(_tf_t) or self._lower_key_index.get(
                        _tf_t.lower()
                    )
                    if not isinstance(_tf_t_obj, dict):
                        continue
                    _tf_all_cols = []
                    for _tf_col in _tf_t_obj.get("columns", []):
                        if not isinstance(_tf_col, dict):
                            continue
                        _tf_c_name = str(
                            _tf_col.get("original_column_name") or _tf_col.get("col") or ""
                        ).strip()
                        if _tf_c_name:
                            _tf_all_cols.append(_tf_c_name)
                    if _tf_all_cols:
                        _tf_inject_schema[_tf_t] = _tf_all_cols

                if _tf_inject_schema:
                    _tf_seed_score = max(0.01, float(os.getenv("TABLE_FIRST_SEED_SCORE", "0.30")))
                    _tf_fetched = self._fetch_nodes_by_names(_tf_inject_schema)
                    for _tf_nid, _tf_node in _tf_fetched.items():
                        if _tf_node.is_column and _tf_nid not in seed_nodes_map:
                            _tf_node.score = max(float(_tf_node.score or 0.0), _tf_seed_score)
                            if "table_first_seed" not in _tf_node.source_types:
                                _tf_node.source_types.append("table_first_seed")
                            seed_nodes_map[_tf_nid] = _tf_node

        evidence_seed_nodes = self._build_evidence_seed_nodes(query)
        evidence_seed_boost = self.evidence_seed_score_boost
        for nid, node in evidence_seed_nodes.items():
            node.score = max(float(node.score or 0.0), evidence_seed_boost)
            if "evidence_seed" not in node.source_types:
                node.source_types.append("evidence_seed")
            if nid in seed_nodes_map:
                if node.score > seed_nodes_map[nid].score:
                    seed_nodes_map[nid].score = node.score
                seed_nodes_map[nid].source_types = self._merge_source_types(
                    seed_nodes_map[nid].source_types,
                    node.source_types,
                )
            else:
                seed_nodes_map[nid] = node

        seed_cross_val_enabled = os.getenv("SEED_CROSS_VAL_ENABLED", "0") == "1"
        if seed_cross_val_enabled:
            seed_cross_val_min_overlap = float(os.getenv("SEED_CROSS_VAL_MIN_OVERLAP", "0.30"))
            keyword_texts = " ".join(kw.lower() for kw in keywords)
            rewritten_lower = (rewritten_question or "").lower()
            evidence_text = str(query.get("evidence") or "").lower()
            seed_cross_val_source_texts = set()
            for w in (keyword_texts + " " + rewritten_lower + " " + evidence_text).split():
                if len(w) >= 2:
                    seed_cross_val_source_texts.add(w)
            drop_nids = []
            for nid, node in seed_nodes_map.items():
                if not node.is_column:
                    continue
                col_name = str(node.original_name or node.name or "").lower()
                if not col_name:
                    continue
                has_overlap = False

                col_tokens = [t for t in re.split(r"[_\s]", col_name) if len(t) >= 2]
                for ct in col_tokens:
                    if ct in seed_cross_val_source_texts:
                        has_overlap = True
                        break

                if not has_overlap and col_name in evidence_text:
                    has_overlap = True

                if not has_overlap and "evidence_seed" in node.source_types:
                    has_overlap = True
                if not has_overlap:
                    drop_nids.append(nid)
            for nid in drop_nids:
                node = seed_nodes_map[nid]
                orig_score = float(node.score or 0.0)
                node.score = orig_score * seed_cross_val_min_overlap
                if "cross_val_downgraded" not in node.source_types:
                    node.source_types.append("cross_val_downgraded")

        if os.getenv("SEED_SOURCE_DIAG", "0") == "1":
            pass

        ppr_nodes_map = self._expand_ppr_neighborhood(seed_nodes_map)

        G = nx.Graph()
        G.add_nodes_from(ppr_nodes_map.keys())

        ppr_node_ids = list(ppr_nodes_map.keys())

        _ppr_fk_weight = float(os.getenv("PPR_FK_EDGE_WEIGHT", "1.0"))
        with self.driver.session(database=self.neo4j_database) as session:
            if _ppr_fk_weight < 1.0:
                res = session.run(
                    """
                    MATCH (n)-[r]-(m)
                    WHERE elementId(n) IN $ids AND elementId(m) IN $ids AND elementId(n) < elementId(m)
                    RETURN elementId(n) as src, elementId(m) as dst,
                           type(r) as rel_type
                """,
                    ids=ppr_node_ids,
                )
                _fk_rel_types = {"REFERENCES", "FK_TO", "REFERENCES_TABLE"}
                weighted_edges = []
                for r in res:
                    w = _ppr_fk_weight if r["rel_type"] in _fk_rel_types else 1.0
                    weighted_edges.append((r["src"], r["dst"], w))
                G.add_weighted_edges_from(weighted_edges, weight="weight")
            else:
                res = session.run(
                    """
                    MATCH (n)-[r]-(m)
                    WHERE elementId(n) IN $ids AND elementId(m) IN $ids AND elementId(n) < elementId(m)
                    RETURN elementId(n) as src, elementId(m) as dst
                """,
                    ids=ppr_node_ids,
                )
                edges = [(r["src"], r["dst"]) for r in res]
                G.add_edges_from(edges)

        max_score = max((n.score for n in seed_nodes_map.values()), default=1.0)
        personalization = {nid: 0.0 for nid in ppr_nodes_map.keys()}
        for nid, node in seed_nodes_map.items():
            if nid in personalization:
                personalization[nid] = float(node.score or 0.0) / max_score
        ppr_scores = nx.pagerank(
            G,
            alpha=self.ppr_alpha,
            personalization=personalization,
            weight="weight" if _ppr_fk_weight < 1.0 else None,
        )

        topk_tables, topk_columns = self._get_dynamic_ppr_topk()

        final_candidates: Dict[str, NodeItem] = {}
        selected_column_tables: Set[str] = set()
        _tm_tokens: Set[str] = set()

        table_ranked: List[Tuple[str, float]] = []
        column_ranked: List[Tuple[str, float]] = []
        for nid, score in sorted(ppr_scores.items(), key=lambda x: x[1], reverse=True):
            node = ppr_nodes_map.get(nid)
            if not node:
                continue
            if node.is_table:
                table_ranked.append((nid, float(score or 0.0)))
            elif node.is_column:
                column_ranked.append((nid, float(score or 0.0)))

        adaptive_budget = self._compute_query_adaptive_budget(
            query,
            table_ranked=table_ranked,
            column_ranked=column_ranked,
        )
        query_signal = float(adaptive_budget.get("demand", 0.5) or 0.5)
        if bool(adaptive_budget.get("soft_fallback_applied", False)):
            query_signal = max(0.0, query_signal - 0.20)

        if self.ppr_dynamic_topk_enabled:
            align_weight = self.phase1_column_align_weight
            align_weight = max(0.0, min(1.0, align_weight))
            ppr_weight = 1.0 - align_weight
            required_pairs = self._required_pairs(query, include_soft=True)
            strict_pairs = self._strict_required_pairs(query)
            join_pair_set: Set[Tuple[str, str]] = set()
            for nid0, _s0 in column_ranked:
                node0 = ppr_nodes_map.get(nid0)
                if not node0 or not node0.table_name:
                    continue
                t0 = self._canonical_table_name(node0.table_name) or node0.table_name
                for jk in self._get_join_key_columns(t0):
                    if isinstance(jk, str) and jk:
                        join_pair_set.add((str(t0).lower(), jk.lower()))

            selected_table_ids = self._dynamic_select_by_confidence(
                ranked_items=table_ranked,
                cap=topk_tables,
                min_conf=self.ppr_table_min_conf,
                drop_ratio=self.ppr_table_drop_ratio,
                min_keep=self.ppr_table_min_keep,
                query_signal=query_signal,
            )

            _tbl_mention_inject = os.getenv("PHASE1_TABLE_MENTION_SELECT", "1") == "1"
            _tm_q_text = ""
            if _tbl_mention_inject:
                _tm_q_text = (
                    str(query.get("question") or query.get("original_question") or "")
                    + " "
                    + str(query.get("evidence") or "")
                    + " "
                    + " ".join(str(k) for k in (query.get("keywords") or []) if isinstance(k, str))
                ).lower()
                _tm_tokens = {t for t in re.split(r"[^a-z0-9_]+", _tm_q_text) if len(t) >= 3}
                if _tm_tokens:
                    _tm_selected = set(selected_table_ids)
                    for _tm_nid, _tm_node in ppr_nodes_map.items():
                        if not _tm_node.is_table:
                            continue
                        _tm_t_name = str(_tm_node.name or _tm_node.original_name or "").strip()
                        _tm_t_tokens = [
                            t for t in re.split(r"[_\s]+", _tm_t_name.lower()) if len(t) >= 2
                        ]
                        _tm_hit = False
                        for _tok in _tm_t_tokens:
                            if _tok in _tm_tokens:
                                _tm_hit = True
                                break
                            if _tok.endswith("s") and _tok[:-1] in _tm_tokens:
                                _tm_hit = True
                                break
                            if _tok + "s" in _tm_tokens:
                                _tm_hit = True
                                break
                        if _tm_hit:
                            _tm_selected.add(_tm_nid)
                    selected_table_ids = list(_tm_selected)

            blended_column_ranked: List[Tuple[str, float]] = []
            for nid0, ppr_s in column_ranked:
                node0 = ppr_nodes_map.get(nid0)
                if not node0:
                    continue
                table_name0 = self._canonical_table_name(node0.table_name or "") or (
                    node0.table_name or ""
                )
                col_name0 = str(node0.original_name or node0.name or "")
                pair0 = (str(table_name0).lower(), col_name0.lower())
                align_raw = self._score_evidence_column_alignment(query, table_name0, col_name0)
                align_norm = max(0.0, min(1.0, align_raw / 8.0))
                fused = ppr_weight * float(ppr_s or 0.0) + align_weight * align_norm

                is_protected = (
                    pair0 in strict_pairs or pair0 in required_pairs or pair0 in join_pair_set
                )
                if not is_protected:
                    _ppr_top = column_ranked[0][1] if column_ranked else 1.0
                    _exempt_ratio = max(0.0, float(os.getenv("PHASE1_ALIGN_PPR_EXEMPT_RATIO", "0.25")))
                    if (
                        align_raw < self.phase1_column_min_align
                        and float(ppr_s or 0.0) < _exempt_ratio * _ppr_top
                    ):
                        continue
                    if float(ppr_s or 0.0) < 0.005:
                        continue
                blended_column_ranked.append((nid0, fused))

            blended_column_ranked.sort(key=lambda x: x[1], reverse=True)

            narrow_max_cols = max(1, int(os.getenv("PHASE1_NARROW_TABLE_MAX_COLS", "5")))
            selected_table_canon: Set[str] = set()
            for _sid in selected_table_ids:
                _snode = ppr_nodes_map.get(_sid)
                if _snode:
                    selected_table_canon.add(
                        self._canonical_table_name(_snode.name or "") or _snode.name or ""
                    )

            _schema_width: Dict[str, int] = {}
            if isinstance(self.schema, list):
                for _t_obj in self.schema:
                    if not isinstance(_t_obj, dict):
                        continue
                    _t_canon = self._canonical_table_name(str(_t_obj.get("table_name") or "")) or str(
                        _t_obj.get("table_name") or ""
                    )
                    if _t_canon:
                        _cols = _t_obj.get("columns") or []
                        _schema_width[_t_canon] = len(_cols) if isinstance(_cols, list) else 0
            retained_for_selected: List[str] = []
            if narrow_max_cols > 0:
                _narrow_added: Dict[str, float] = {}
                for nid0, ppr_s in column_ranked:
                    node0 = ppr_nodes_map.get(nid0)
                    if not node0:
                        continue
                    table_name0 = self._canonical_table_name(node0.table_name or "") or (
                        node0.table_name or ""
                    )
                    if table_name0 not in selected_table_canon:
                        continue
                    if _schema_width.get(table_name0, 999) > narrow_max_cols:
                        continue
                    col_name0 = str(node0.original_name or node0.name or "")
                    align_raw = self._score_evidence_column_alignment(query, table_name0, col_name0)
                    align_norm = max(0.0, min(1.0, align_raw / 8.0))
                    fused = ppr_weight * float(ppr_s or 0.0) + align_weight * align_norm
                    _narrow_added[nid0] = fused

                for _nid, _fused in _narrow_added.items():
                    retained_for_selected.append(_nid)

            _retained_set = set(retained_for_selected)
            blended_column_ranked = [
                (nid, s) for nid, s in blended_column_ranked if nid not in _retained_set
            ]
            blended_column_ranked.sort(key=lambda x: x[1], reverse=True)

            dynamic_selected = self._dynamic_select_by_confidence(
                ranked_items=blended_column_ranked,
                cap=topk_columns,
                min_conf=self.ppr_column_min_conf,
                drop_ratio=self.ppr_column_drop_ratio,
                min_keep=self.ppr_column_min_keep,
                query_signal=query_signal,
            )
            selected_column_ids = list(retained_for_selected)
            for _nid in dynamic_selected:
                if _nid not in selected_column_ids and len(selected_column_ids) < topk_columns:
                    selected_column_ids.append(_nid)
        else:
            selected_table_ids = [nid for nid, _ in table_ranked[:topk_tables]]
            selected_column_ids = [nid for nid, _ in column_ranked[:topk_columns]]

        for nid in selected_table_ids:
            node = ppr_nodes_map.get(nid)
            if node:
                final_candidates[nid] = node

        for nid in selected_column_ids:
            node = ppr_nodes_map.get(nid)
            if not node:
                continue
            final_candidates[nid] = node

            if node.table_name:
                canonical_table = self._canonical_table_name(node.table_name) or node.table_name
                selected_column_tables.add(canonical_table)

        per_table_cap = self.phase1_per_table_column_cap
        if per_table_cap > 0:
            table_col_nids: Dict[str, List[str]] = {}
            strict_pairs_set = self._strict_required_pairs(query)
            required_pairs_set = self._required_pairs(query, include_soft=True)
            join_pair_set2: Set[Tuple[str, str]] = set()
            for n in final_candidates.values():
                if n.is_column and n.table_name:
                    t0 = self._canonical_table_name(n.table_name) or n.table_name
                    for jk in self._get_join_key_columns(t0):
                        if isinstance(jk, str) and jk:
                            join_pair_set2.add((str(t0).lower(), jk.lower()))
            protected_nids: Set[str] = set()
            for nid, node in final_candidates.items():
                if not node.is_column:
                    continue
                t_name = self._canonical_table_name(node.table_name or "") or (node.table_name or "")
                t_l = str(t_name).lower()
                c_l = str(node.original_name or node.name or "").lower()
                pair = (t_l, c_l)
                if pair in strict_pairs_set or pair in required_pairs_set or pair in join_pair_set2:
                    protected_nids.add(nid)
                table_col_nids.setdefault(t_l, []).append(nid)
            over_cap_nids_to_remove: Set[str] = set()
            for t_key, nids in table_col_nids.items():
                if len(nids) <= per_table_cap:
                    continue
                protected_in_table = [nid for nid in nids if nid in protected_nids]
                non_protected_in_table = [nid for nid in nids if nid not in protected_nids]
                non_protected_scored = [
                    (nid, float(final_candidates[nid].score or 0.0)) for nid in non_protected_in_table
                ]
                non_protected_scored.sort(key=lambda x: x[1], reverse=True)
                remaining_quota = max(0, per_table_cap - len(protected_in_table))
                for nid, _ in non_protected_scored[remaining_quota:]:
                    over_cap_nids_to_remove.add(nid)
            for nid in over_cap_nids_to_remove:
                final_candidates.pop(nid, None)

        evidence_inject_enabled = os.getenv("EVIDENCE_INJECT_ENABLED", "0") == "1"
        if evidence_inject_enabled:
            evidence_text = str(query.get("evidence") or "")
            explicit_bindings = self._parse_evidence_column_value_bindings(evidence_text)
            strict_hit_schema = self._extract_strict_value_hit_schema(query)
            inject_schema: Dict[str, List[str]] = {}
            for bound_col_expr, _bound_val in explicit_bindings:
                if "." in bound_col_expr:
                    t_part = bound_col_expr.split(".")[0].strip()
                    c_part = bound_col_expr.split(".", 1)[1].strip()
                    canonical_t = self._canonical_table_name(t_part) or t_part
                    inject_schema.setdefault(canonical_t, [])
                    if c_part not in inject_schema[canonical_t]:
                        inject_schema[canonical_t].append(c_part)
            for t_name, cols in strict_hit_schema.items():
                canonical_t = self._canonical_table_name(t_name) or t_name
                inject_schema.setdefault(canonical_t, [])
                for c in cols:
                    if c not in inject_schema[canonical_t]:
                        inject_schema[canonical_t].append(c)

            if os.getenv("PHASE1_BACKTICK_COL_INJECT", "1") == "1":
                _bt_cols_raw = re.findall(r"`([^`]+)`", evidence_text)
                _bt_inject_max = max(1, int(os.getenv("PHASE1_BACKTICK_COL_MAX", "4")))
                _bt_injected = 0
                if _bt_cols_raw and isinstance(self.schema, list):
                    for _bt_expr in _bt_cols_raw:
                        if _bt_injected >= _bt_inject_max:
                            break
                        _bt_norm = self._normalize_name_key(_bt_expr)
                        if not _bt_norm or len(_bt_norm) < 2:
                            continue

                        for _bt_table in self.schema:
                            if not isinstance(_bt_table, dict):
                                continue
                            _bt_t_name = str(_bt_table.get("table_name") or "").strip()
                            _bt_t_canon = self._canonical_table_name(_bt_t_name) or _bt_t_name
                            for _bt_col in _bt_table.get("columns") or []:
                                if not isinstance(_bt_col, dict):
                                    continue
                                _bt_c_name = str(
                                    _bt_col.get("original_column_name") or _bt_col.get("col") or ""
                                ).strip()
                                if not _bt_c_name:
                                    continue
                                _bt_c_norm = self._normalize_name_key(_bt_c_name)
                                if _bt_c_norm and _bt_c_norm == _bt_norm:
                                    _bt_existing = inject_schema.get(_bt_t_canon, [])
                                    if _bt_c_name not in _bt_existing:
                                        inject_schema.setdefault(_bt_t_canon, [])
                                        inject_schema[_bt_t_canon].append(_bt_c_name)
                                        _bt_injected += 1
                                    break

            if os.getenv("PHASE1_QUERY_COL_TOKEN_INJECT", "1") == "1":
                _qc_query_text = (
                    str(query.get("question") or query.get("original_question") or "")
                    + " "
                    + str(query.get("evidence") or "")
                    + " "
                    + " ".join(str(k) for k in (query.get("keywords") or []) if isinstance(k, str))
                ).lower()
                _qc_tokens = {t for t in re.split(r"[^a-z0-9_]+", _qc_query_text) if len(t) >= 3}
                _qc_inject_max = max(1, int(os.getenv("PHASE1_QUERY_COL_TOKEN_MAX", "4")))
                _qc_injected = 0
                if _qc_tokens and isinstance(self.schema, list):
                    for _qc_table in self.schema:
                        if not isinstance(_qc_table, dict):
                            continue
                        _qc_t_name = str(_qc_table.get("table_name") or "").strip()
                        _qc_t_orig = str(_qc_table.get("original_table_name") or "").strip()

                        _qc_t_canon = self._canonical_table_name(_qc_t_name) or _qc_t_name
                        _qc_t_hit = any(
                            _qc_tok in _qc_tokens
                            for _qc_tok in re.split(r"[_\s]+", (_qc_t_orig or _qc_t_name).lower())
                            if len(_qc_tok) >= 2
                        )
                        if not _qc_t_hit:
                            continue
                        for _qc_col in _qc_table.get("columns") or []:
                            if _qc_injected >= _qc_inject_max:
                                break
                            if not isinstance(_qc_col, dict):
                                continue
                            _qc_c_name = str(
                                _qc_col.get("original_column_name") or _qc_col.get("col") or ""
                            ).strip()
                            if not _qc_c_name:
                                continue
                            _qc_c_tokens = [
                                t for t in re.split(r"[_\s]+", _qc_c_name.lower()) if len(t) >= 3
                            ]
                            _qc_match = any(
                                (ct in _qc_tokens)
                                or any(ct.startswith(qt) or qt.startswith(ct) for qt in _qc_tokens)
                                for ct in _qc_c_tokens
                            )
                            if not _qc_match:
                                continue

                            _qc_canon_t = self._canonical_table_name(_qc_t_name) or _qc_t_name
                            _qc_existing = inject_schema.get(_qc_canon_t, [])
                            _qc_already = any(c == _qc_c_name for c in _qc_existing)
                            if not _qc_already:
                                inject_schema.setdefault(_qc_canon_t, [])
                                inject_schema[_qc_canon_t].append(_qc_c_name)
                                _qc_injected += 1
            if inject_schema:
                evidence_inject_max_cols = max(1, int(os.getenv("EVIDENCE_INJECT_MAX_COLS", "6")))
                trimmed_inject: Dict[str, List[str]] = {}
                total_cols = 0
                for t_name, cols in inject_schema.items():
                    remaining = max(0, evidence_inject_max_cols - total_cols)
                    if remaining <= 0:
                        break
                    trimmed_inject[t_name] = cols[:remaining]
                    total_cols += len(trimmed_inject[t_name])
                fetched_inject = self._fetch_nodes_by_names(trimmed_inject)
                existing_col_pairs: Set[Tuple[str, str]] = set()
                for n in final_candidates.values():
                    if n.is_column:
                        t_l = str(
                            self._canonical_table_name(n.table_name or "") or (n.table_name or "")
                        ).lower()
                        c_l = str(n.original_name or n.name or "").lower()
                        existing_col_pairs.add((t_l, c_l))
                for nid, node in fetched_inject.items():
                    if nid in final_candidates:
                        continue
                    if not node.is_column:
                        continue
                    t_l = str(
                        self._canonical_table_name(node.table_name or "") or (node.table_name or "")
                    ).lower()
                    c_l = str(node.original_name or node.name or "").lower()
                    pair = (t_l, c_l)
                    if pair not in existing_col_pairs:
                        node.score = max(float(node.score or 0.0), 0.6)
                        if "evidence_inject" not in node.source_types:
                            node.source_types.append("evidence_inject")
                        final_candidates[nid] = node
                        existing_col_pairs.add(pair)
                        if node.table_name:
                            canonical_table = (
                                self._canonical_table_name(node.table_name) or node.table_name
                            )
                            selected_column_tables.add(canonical_table)

        join_key_inject_enabled = os.getenv("JOIN_KEY_INJECT_ENABLED", "0") == "1"
        if join_key_inject_enabled and final_candidates:
            _jk_tables_seen: Set[str] = set()
            for _n in final_candidates.values():
                if _n.is_column and _n.table_name:
                    _jk_tables_seen.add(self._canonical_table_name(_n.table_name) or _n.table_name)

            _jk_min_tables = max(2, int(os.getenv("JOIN_KEY_INJECT_MIN_TABLES", "2")))
            if len(_jk_tables_seen) >= _jk_min_tables:
                _jk_q_lower = str(query.get("question") or query.get("original_question") or "").lower()
                _jk_e_lower = str(query.get("evidence") or "").lower()
                _jk_kw_list = [
                    str(k).lower() for k in (query.get("keywords") or []) if isinstance(k, str)
                ]
                _jk_combined = f"{' '.join(_jk_kw_list)} {_jk_q_lower} {_jk_e_lower}".lower()

                _jk_source_tokens: Set[str] = set()
                for _jk_w in re.split(r"[^a-z0-9_]+", _jk_combined):
                    if len(_jk_w) >= 2:
                        _jk_source_tokens.add(_jk_w)

                _jk_existing_pairs: Set[Tuple[str, str]] = set()
                for _n in final_candidates.values():
                    if _n.is_column and _n.table_name:
                        _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                        _c_l = _n.original_name if _n.original_name else _n.name
                        _jk_existing_pairs.add((_t_l, _c_l.lower()))

                _jk_table_max_score: Dict[str, float] = {}
                for _n in final_candidates.values():
                    if _n.is_column and _n.table_name:
                        _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                        _s = float(_n.score or 0.0)
                        _jk_table_max_score[_t_l] = max(_jk_table_max_score.get(_t_l, 0.0), _s)

                _jk_inject_map: Dict[str, List[str]] = {}
                for _jk_tbl in _jk_tables_seen:
                    _jk_cols = self._get_join_key_columns(_jk_tbl)
                    for _jk_col in _jk_cols:
                        if (_jk_tbl, _jk_col.lower()) not in _jk_existing_pairs:
                            _jk_col_base = re.sub(r"_?id$", "", _jk_col.lower())
                            if (
                                _jk_col.lower() in _jk_source_tokens
                                or _jk_col_base in _jk_source_tokens
                            ):
                                _jk_inject_map.setdefault(_jk_tbl, []).append(_jk_col)

                if _jk_inject_map:
                    _jk_inject_score = float(os.getenv("JOIN_KEY_INJECT_SCORE", "0.0"))
                    _jk_fetched = self._fetch_nodes_by_names(_jk_inject_map)
                    for _jk_nid, _jk_node in _jk_fetched.items():
                        if _jk_node.is_column and _jk_nid not in final_candidates:
                            _jk_t = (
                                self._canonical_table_name(_jk_node.table_name) or _jk_node.table_name
                            )

                            if _jk_inject_score > 0:
                                _jk_node.score = _jk_inject_score
                            else:
                                _jk_base = _jk_table_max_score.get(_jk_t, 0.5)
                                _jk_node.score = max(float(_jk_node.score or 0.0), _jk_base * 0.35)
                            if "join_key_inject" not in _jk_node.source_types:
                                _jk_node.source_types.append("join_key_inject")
                            final_candidates[_jk_nid] = _jk_node
                            if _jk_node.table_name:
                                _jk_ct = (
                                    self._canonical_table_name(_jk_node.table_name)
                                    or _jk_node.table_name
                                )
                                selected_column_tables.add(_jk_ct)

                _jk_conn_enabled = os.getenv("JOIN_KEY_INJECT_CONNECTED", "0") == "1"
                if _jk_conn_enabled:
                    _jk_conn_inject_map: Dict[str, List[str]] = {}
                    _jk_conn_max_per_pair = int(
                        os.getenv("JOIN_KEY_INJECT_CONNECTED_MAX_PER_PAIR", "3")
                    )
                    _jk_pair_fk_count: Dict[Tuple[str, str], int] = {}
                    for _jk_tbl in _jk_tables_seen:
                        _fk_infos = self._get_foreign_key_info(_jk_tbl)
                        for _fk_info in _fk_infos:
                            _fk_col = _fk_info.get("column", "")
                            _fk_ref_table = _fk_info.get("referenced_table", "")
                            _fk_ref_col = _fk_info.get("referenced_column", "")
                            if not _fk_col or not _fk_ref_table:
                                continue
                            _fk_ref_ct = self._canonical_table_name(_fk_ref_table) or _fk_ref_table

                            if _fk_ref_ct in _jk_tables_seen:
                                _pair_key = (_jk_tbl, _fk_ref_ct)
                                _pair_cnt = _jk_pair_fk_count.get(_pair_key, 0)
                                if _pair_cnt >= _jk_conn_max_per_pair:
                                    continue
                                _jk_pair_fk_count[_pair_key] = _pair_cnt + 1

                                if (_jk_tbl, _fk_col.lower()) not in _jk_existing_pairs:
                                    _jk_conn_inject_map.setdefault(_jk_tbl, []).append(_fk_col)

                                if (
                                    _fk_ref_col
                                    and (_fk_ref_ct, _fk_ref_col.lower()) not in _jk_existing_pairs
                                ):
                                    _jk_conn_inject_map.setdefault(_fk_ref_ct, []).append(_fk_ref_col)

                    for _t in _jk_conn_inject_map:
                        _seen_cols: Set[str] = set()
                        _deduped: List[str] = []
                        for _c in _jk_conn_inject_map[_t]:
                            if _c.lower() not in _seen_cols:
                                _seen_cols.add(_c.lower())
                                _deduped.append(_c)
                        _jk_conn_inject_map[_t] = _deduped

                    if _jk_conn_inject_map:
                        _jk_conn_score = float(os.getenv("JOIN_KEY_INJECT_SCORE", "0.0"))
                        _jk_conn_fetched = self._fetch_nodes_by_names(_jk_conn_inject_map)
                        for _jk_nid, _jk_node in _jk_conn_fetched.items():
                            if _jk_node.is_column and _jk_nid not in final_candidates:
                                _jk_t = (
                                    self._canonical_table_name(_jk_node.table_name)
                                    or _jk_node.table_name
                                )
                                if _jk_conn_score > 0:
                                    _jk_node.score = _jk_conn_score
                                else:
                                    _jk_base = _jk_table_max_score.get(_jk_t, 0.5)
                                    _jk_node.score = max(float(_jk_node.score or 0.0), _jk_base * 0.7)
                                if "join_key_inject" not in _jk_node.source_types:
                                    _jk_node.source_types.append("join_key_inject")
                                final_candidates[_jk_nid] = _jk_node
                                if _jk_node.table_name:
                                    _jk_ct = (
                                        self._canonical_table_name(_jk_node.table_name)
                                        or _jk_node.table_name
                                    )
                                    selected_column_tables.add(_jk_ct)

        col_table_inject_enabled = os.getenv("COL_TABLE_INJECT_ENABLED", "1") == "1"
        if selected_column_tables and col_table_inject_enabled:
            existing_tables: Set[str] = set()
            for n in final_candidates.values():
                if n.is_table and n.name:
                    existing_tables.add(self._canonical_table_name(n.name) or n.name)
                    if isinstance(n.original_name, str) and n.original_name:
                        existing_tables.add(
                            self._canonical_table_name(n.original_name) or n.original_name
                        )

            table_nodes_by_name: Dict[str, NodeItem] = {}
            for n in ppr_nodes_map.values():
                if not n.is_table or not n.name:
                    continue
                canonical_name = self._canonical_table_name(n.name) or n.name
                table_nodes_by_name.setdefault(canonical_name, n)
                table_nodes_by_name.setdefault(n.name, n)
                if isinstance(n.original_name, str) and n.original_name:
                    table_nodes_by_name.setdefault(n.original_name, n)

            missing_tables: List[str] = []
            for table_name in selected_column_tables:
                if table_name in existing_tables:
                    continue
                table_node = table_nodes_by_name.get(table_name)
                if table_node:
                    final_candidates[table_node.id] = table_node
                    existing_tables.add(table_name)
                else:
                    missing_tables.append(table_name)

            if missing_tables:
                fetched = self._fetch_nodes_by_names({t: [] for t in missing_tables})
                for nid, node in fetched.items():
                    if node.is_table:
                        final_candidates[nid] = node

        if self.phase1_only and self.phase1_split_stop == "phase1a":
            self._record_stage_trace("phase1a_after", nodes=final_candidates)
            return final_candidates

        final_candidates = self._inject_required_candidates(final_candidates, query)
        final_candidates = self._rerank_filter_columns(final_candidates, query, stage="phase1")

        _empty_tbl_prune = os.getenv("PHASE1_EMPTY_TABLE_PRUNE", "0") == "1"
        if _empty_tbl_prune and final_candidates:
            _etbl_table_names: Set[str] = set()
            _etbl_table_nodes: Dict[str, List[str]] = {}
            for _nid, _n in final_candidates.items():
                if _n.is_table and _n.name:
                    _t_l = self._canonical_table_name(_n.name) or _n.name
                    _etbl_table_names.add(_t_l)
                    _etbl_table_nodes.setdefault(_t_l, []).append(_nid)
            _etbl_col_table_names: Set[str] = set()
            for _n in final_candidates.values():
                if _n.is_column and _n.table_name:
                    _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                    _etbl_col_table_names.add(_t_l)
            _etbl_empty_tables = _etbl_table_names - _etbl_col_table_names

            if _etbl_empty_tables:
                _etbl_selective = os.getenv("PHASE1_EMPTY_TABLE_SELECTIVE", "0") == "1"
                _etbl_keep_tables: Set[str] = set()

                if _etbl_selective:
                    _etbl_min_score = float(os.getenv("PHASE1_EMPTY_TABLE_KEEP_MIN_SCORE", "0.80"))
                    _etbl_min_cols_text = int(
                        os.getenv("PHASE1_EMPTY_TABLE_KEEP_MIN_COLS_IN_TEXT", "2")
                    )
                    _etbl_q_lower = str(query.get("question") or "").lower()
                    _etbl_e_lower = str(query.get("evidence") or "").lower()
                    _etbl_combined_text = f"{_etbl_q_lower} {_etbl_e_lower}"

                    _etbl_text_tokens: Set[str] = set()
                    for _w in re.split(r"[^a-z0-9_]+", _etbl_combined_text):
                        if len(_w) >= 2:
                            _etbl_text_tokens.add(_w)

                    _etbl_schema_cols: Dict[str, List[str]] = {}
                    if self.schema:
                        for _t_obj in self.schema:
                            _t_n = self._canonical_table_name(
                                _t_obj.get("table_name", "")
                            ) or _t_obj.get("table_name", "")
                            _t_o = self._canonical_table_name(
                                _t_obj.get("original_table_name", "")
                            ) or _t_obj.get("original_table_name", "")
                            _cols = [
                                str(c.get("name", c.get("col", ""))).strip().lower()
                                for c in _t_obj.get("columns", [])
                            ]
                            if _t_n:
                                _etbl_schema_cols.setdefault(_t_n, []).extend(_cols)
                            if _t_o and _t_o != _t_n:
                                _etbl_schema_cols.setdefault(_t_o, []).extend(_cols)

                    for _et_name in _etbl_empty_tables:
                        _should_keep = True

                        _et_score = 0.0
                        for _et_nid in _etbl_table_nodes.get(_et_name, []):
                            _et_n = final_candidates.get(_et_nid)
                            if _et_n:
                                _et_score = max(_et_score, float(_et_n.score or 0.0))
                        if _et_score < _etbl_min_score:
                            _should_keep = False
                            continue

                        _et_has_seed_vector = False
                        for _et_nid in _etbl_table_nodes.get(_et_name, []):
                            _et_n = final_candidates.get(_et_nid)
                            if _et_n and "seed_vector" in (getattr(_et_n, "source_types", None) or []):
                                _et_has_seed_vector = True
                                break
                        if not _et_has_seed_vector:
                            _should_keep = False
                            continue

                        _et_fk_connected = False
                        _fk_infos = self._get_foreign_key_info(_et_name)
                        for _fk in _fk_infos:
                            _fk_ref = _fk.get("referenced_table", "")
                            _fk_ref_ct = (
                                self._canonical_table_name(_fk_ref) or _fk_ref if _fk_ref else ""
                            )
                            if _fk_ref_ct and _fk_ref_ct in _etbl_col_table_names:
                                _et_fk_connected = True
                                break

                        if not _et_fk_connected:
                            for _other_t in _etbl_col_table_names:
                                _other_fks = self._get_foreign_key_info(_other_t)
                                for _ofk in _other_fks:
                                    _ofk_ref = _ofk.get("referenced_table", "")
                                    _ofk_ref_ct = (
                                        self._canonical_table_name(_ofk_ref) or _ofk_ref
                                        if _ofk_ref
                                        else ""
                                    )
                                    if _ofk_ref_ct == _et_name:
                                        _et_fk_connected = True
                                        break
                                if _et_fk_connected:
                                    break
                        if not _et_fk_connected:
                            _should_keep = False
                            continue

                        _et_table_cols = _etbl_schema_cols.get(_et_name, [])
                        _et_cols_in_text = 0
                        for _c in _et_table_cols:
                            _c_parts = _c.replace("_", " ").replace("-", " ").split()
                            for _p in _c_parts:
                                if len(_p) >= 2 and _p in _etbl_text_tokens:
                                    _et_cols_in_text += 1
                                    break
                        if _et_cols_in_text < _etbl_min_cols_text:
                            _should_keep = False
                            continue

                        if _should_keep:
                            _etbl_keep_tables.add(_et_name)

                _etbl_to_prune = _etbl_empty_tables - _etbl_keep_tables
                if _etbl_to_prune:
                    _etbl_remove: List[str] = []
                    for _nid, _n in final_candidates.items():
                        if _n.is_table and _n.name:
                            _t_l = self._canonical_table_name(_n.name) or _n.name
                            if _t_l in _etbl_to_prune:
                                _etbl_remove.append(_nid)
                    for _nid in _etbl_remove:
                        del final_candidates[_nid]

        _tbl_prune_enabled = os.getenv("PHASE1_TABLE_PRUNE_ENABLED", "0") == "1"
        if _tbl_prune_enabled and final_candidates:
            _tbl_prune_jk_only = os.getenv("PHASE1_TABLE_PRUNE_JK_ONLY", "0") == "1"
            _strict_tbl_set = self._strict_required_tables(query)

            _strict_tbl_canonical: Set[str] = set()
            for _st in _strict_tbl_set:
                _strict_tbl_canonical.add(self._canonical_table_name(_st) or _st)

            _q_text = (query.get("question", "") or "").lower()
            _ev_text = (query.get("evidence", "") or "").lower()
            _q_ev_text = f"{_q_text} {_ev_text}"

            _table_has_organic: Set[str] = set()
            _table_has_any_col: Set[str] = set()
            _table_organic_scores: Dict[str, List[float]] = {}
            for _n in final_candidates.values():
                if _n.is_column and _n.table_name:
                    _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                    _table_has_any_col.add(_t_l)
                    _src_types = getattr(_n, "source_types", None) or []
                    if "join_key_inject" in _src_types:
                        continue
                    _table_has_organic.add(_t_l)
                    _table_organic_scores.setdefault(_t_l, []).append(float(_n.score or 0.0))

            _tables_to_prune: Set[str] = set()
            for _t_name in _table_has_any_col:
                if _t_name in _strict_tbl_canonical:
                    continue

                _is_pure_jk = _t_name not in _table_has_organic
                _has_text_match = self._table_has_query_relevance(_t_name, _q_ev_text)

                if _tbl_prune_jk_only:
                    if _is_pure_jk and not _has_text_match:
                        _tables_to_prune.add(_t_name)
                else:
                    _tbl_prune_min_avg = float(os.getenv("PHASE1_TABLE_PRUNE_MIN_AVG_SCORE", "0.15"))
                    _text_match_boost = float(os.getenv("PHASE1_TABLE_PRUNE_TEXT_MATCH_RELAX", "0.05"))
                    _effective_threshold = _tbl_prune_min_avg
                    if not _has_text_match:
                        _effective_threshold = max(0.0, _tbl_prune_min_avg - _text_match_boost)
                    _organic = _table_organic_scores.get(_t_name, [])
                    if not _organic:
                        _tables_to_prune.add(_t_name)
                        continue

                    _prune_topk = max(1, int(os.getenv("PHASE1_TABLE_PRUNE_TOPK", "3")))
                    _organic_sorted = sorted(_organic, reverse=True)
                    _topk_slice = _organic_sorted[:_prune_topk]
                    _avg_score = sum(_topk_slice) / len(_topk_slice)
                    if _avg_score < _effective_threshold:
                        _tables_to_prune.add(_t_name)

            if _tables_to_prune:
                _nodes_to_remove: List[str] = []
                for _nid, _n in final_candidates.items():
                    if _n.is_column and _n.table_name:
                        _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                        if _t_l in _tables_to_prune:
                            _nodes_to_remove.append(_nid)
                    elif _n.is_table and _n.name:
                        _t_l = self._canonical_table_name(_n.name) or _n.name
                        if _t_l in _tables_to_prune:
                            _nodes_to_remove.append(_nid)
                for _nid in _nodes_to_remove:
                    del final_candidates[_nid]

            _tbl_global_cap = int(os.getenv("PHASE1_TABLE_GLOBAL_CAP", "0"))
            if _tbl_global_cap > 0 and final_candidates:
                _cap_table_best: Dict[str, float] = {}
                for _n in final_candidates.values():
                    if _n.is_column and _n.table_name:
                        _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                        _src_types = getattr(_n, "source_types", None) or []
                        if "join_key_inject" in _src_types:
                            continue
                        _s = float(_n.score or 0.0)
                        _prev = _cap_table_best.get(_t_l, -1.0)
                        if _s > _prev:
                            _cap_table_best[_t_l] = _s

                _all_col_tables: Set[str] = set()
                for _n in final_candidates.values():
                    if _n.is_column and _n.table_name:
                        _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                        _all_col_tables.add(_t_l)
                for _t in _all_col_tables:
                    if _t not in _cap_table_best:
                        _cap_table_best[_t] = 0.0

                if len(_cap_table_best) > _tbl_global_cap:
                    _sorted_tables = sorted(_cap_table_best.items(), key=lambda x: x[1])
                    _cap_prune: Set[str] = set()
                    for _t_name, _bs in _sorted_tables:
                        if _t_name in _strict_tbl_canonical:
                            continue
                        _cap_prune.add(_t_name)
                        if len(_cap_table_best) - len(_cap_prune) <= _tbl_global_cap:
                            break

                    if _cap_prune:
                        _cap_remove: List[str] = []
                        for _nid, _n in final_candidates.items():
                            if _n.is_column and _n.table_name:
                                _t_l = self._canonical_table_name(_n.table_name) or _n.table_name
                                if _t_l in _cap_prune:
                                    _cap_remove.append(_nid)
                            elif _n.is_table and _n.name:
                                _t_l = self._canonical_table_name(_n.name) or _n.name
                                if _t_l in _cap_prune:
                                    _cap_remove.append(_nid)
                        for _nid in _cap_remove:
                            del final_candidates[_nid]

        _nm_enabled = os.getenv("PHASE1_NAME_COL_BACKFILL", "1") == "1"
        if _nm_enabled and final_candidates:
            _nm_name_suffix = (
                "name",
                "fname",
                "lname",
                "surname",
                "forename",
                "full_name",
                "displayname",
                "first_name",
                "last_name",
                "date",
                "time",
                "year",
                "amount",
                "price",
                "currency",
                "segment",
                "nationality",
                "status",
                "type",
                "count",
                "total",
                "code",
            )
            _nm_inject: Dict[str, List[str]] = {}
            _nm_existing_pairs = set()
            for _n in final_candidates.values():
                if _n.is_column and _n.table_name:
                    _nm_existing_pairs.add(
                        (
                            str(self._canonical_table_name(_n.table_name) or _n.table_name).lower(),
                            str(_n.original_name or _n.name or "").lower(),
                        )
                    )

            _nm_tables = set()
            for _n in final_candidates.values():
                if _n.is_column and _n.table_name:
                    _nm_tables.add(self._canonical_table_name(_n.table_name) or _n.table_name)
            if _nm_tables and isinstance(self.schema, list):
                for _nm_t in _nm_tables:
                    _nm_t_obj = self.schema_lookup.get(_nm_t) or self._lower_key_index.get(
                        _nm_t.lower()
                    )
                    if not isinstance(_nm_t_obj, dict):
                        continue
                    _nm_cols = _nm_t_obj.get("columns") or []
                    _nm_candidates = []
                    for _nm_col in _nm_cols:
                        if not isinstance(_nm_col, dict):
                            continue
                        _nm_c_name = str(
                            _nm_col.get("original_column_name") or _nm_col.get("col") or ""
                        ).strip()
                        if not _nm_c_name:
                            continue
                        _nm_c_lower = _nm_c_name.lower().rstrip("_")
                        if not _nm_c_lower.endswith(_nm_name_suffix):
                            continue
                        if (_nm_t.lower(), _nm_c_name.lower()) in _nm_existing_pairs:
                            continue
                        _nm_candidates.append(_nm_c_name)
                    if _nm_candidates:
                        _nm_inject.setdefault(_nm_t, [])
                        for _nm_c in _nm_candidates[:3]:
                            if _nm_c not in _nm_inject[_nm_t]:
                                _nm_inject[_nm_t].append(_nm_c)
            if _nm_inject:
                try:
                    _nm_fetched = self._fetch_nodes_by_names(_nm_inject)
                    for _nm_nid, _nm_node in _nm_fetched.items():
                        if _nm_nid in final_candidates:
                            continue
                        if not _nm_node.is_column:
                            continue
                        _nm_node.score = max(float(_nm_node.score or 0.0), 0.35)
                        if "name_backfill" not in _nm_node.source_types:
                            _nm_node.source_types.append("name_backfill")
                        final_candidates[_nm_nid] = _nm_node
                except Exception as _nm_e:
                    logger.warning(f"name column backfill failed: {_nm_e}")

        _tbl_mention_full = os.getenv("PHASE1_TABLE_MENTION_FULL_INJECT", "1") == "1"
        if _tbl_mention_full and _tm_tokens and isinstance(self.schema, list):
            _tbf_inject: Dict[str, List[str]] = {}
            for _tbf_table in self.schema:
                if not isinstance(_tbf_table, dict):
                    continue
                _tbf_t_name = str(_tbf_table.get("table_name") or "").strip()
                _tbf_t_orig = str(_tbf_table.get("original_table_name") or "").strip()
                _tbf_t_tokens = [
                    t for t in re.split(r"[_\s]+", (_tbf_t_orig or _tbf_t_name).lower()) if len(t) >= 2
                ]
                _tbf_hit = False
                for _tok in _tbf_t_tokens:
                    if _tok in _tm_tokens:
                        _tbf_hit = True
                        break
                    if _tok.endswith("s") and _tok[:-1] in _tm_tokens:
                        _tbf_hit = True
                        break
                    if _tok + "s" in _tm_tokens:
                        _tbf_hit = True
                        break
                if not _tbf_hit:
                    continue
                _tbf_canon = self._canonical_table_name(_tbf_t_name) or _tbf_t_name

                _tbf_has_col = any(
                    n.is_column
                    and (self._canonical_table_name(n.table_name or "") or n.table_name) == _tbf_canon
                    for n in final_candidates.values()
                )
                if _tbf_has_col:
                    continue
                _tbf_all_cols = []
                for _tbf_col in _tbf_table.get("columns") or []:
                    if not isinstance(_tbf_col, dict):
                        continue
                    _tbf_c = str(
                        _tbf_col.get("original_column_name") or _tbf_col.get("col") or ""
                    ).strip()
                    if _tbf_c:
                        _tbf_all_cols.append(_tbf_c)
                if _tbf_all_cols:
                    _tbf_inject[_tbf_canon] = _tbf_all_cols
            if _tbf_inject:
                try:
                    _tbf_fetched = self._fetch_nodes_by_names(_tbf_inject)
                    for _tbf_nid, _tbf_node in _tbf_fetched.items():
                        if _tbf_nid in final_candidates:
                            continue
                        if not _tbf_node.is_column:
                            continue
                        _tbf_node.score = max(float(_tbf_node.score or 0.0), 0.30)
                        if "table_mention" not in _tbf_node.source_types:
                            _tbf_node.source_types.append("table_mention")
                        final_candidates[_tbf_nid] = _tbf_node
                except Exception as _tbf_e:
                    logger.warning(f"table mention inject failed: {_tbf_e}")

        role_slot_enabled = os.getenv("PHASE1_ROLE_SLOT_SELECTION", "0") == "1"
        if role_slot_enabled:
            _rs_dropped = self._role_slot_restructure(final_candidates, query)
            if os.getenv("SEED_SOURCE_DIAG", "0") == "1":
                logger.info(f"[RoleSlot] dropped {_rs_dropped} structural FP columns")

        self._record_stage_trace("phase1_after", nodes=final_candidates)

        return final_candidates

    def _role_slot_restructure(
        self, final_candidates: Dict[str, NodeItem], query: Dict[str, Any]
    ) -> int:

        struct_pat = re.compile(
            r"(id|code|key|date|year|month|day|time|no|num|number|count|type|status|rank)$", re.I
        )
        min_seed = float(os.getenv("ROLE_SLOT_STRUCT_MIN_SEED", "0.5"))
        join_floor = float(os.getenv("ROLE_SLOT_JOIN_FLOOR", "0.45"))

        q_text = ((query.get("question") or "") + " " + (query.get("evidence") or "")).strip().lower()

        q_literals: Set[str] = set()
        for _lit in re.findall(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", q_text):
            q_literals.add(_lit.lower())
            q_literals.add(_lit.replace("/", "-").replace(".", "-").lower())
        for _m in re.findall(r"'([^']{1,40})'|\"([^\"]{1,40})\"", q_text):
            _s = (_m[0] or _m[1]).strip().lower()
            if _s:
                q_literals.add(_s)
        for _lit in re.findall(r"\b\d{1,6}(?:\.\d+)?\b", q_text):
            q_literals.add(_lit.lower())

        sel_tables: Set[str] = set()
        col_items: List[Tuple[str, NodeItem, str, str]] = []
        for nid, n in final_candidates.items():
            if n.is_table and n.original_name:
                sel_tables.add((self._canonical_table_name(n.original_name) or n.original_name).lower())
        for nid, n in final_candidates.items():
            if not n.is_column:
                continue
            t_canon = (self._canonical_table_name(n.table_name or "") or (n.table_name or "")).lower()
            c_lower = (n.original_name or n.name or "").lower()
            col_items.append((nid, n, t_canon, c_lower))
            if t_canon:
                sel_tables.add(t_canon)

        fk_adj: Dict[str, List[Tuple[str, str, str]]] = {}
        table_cols: Dict[str, Set[str]] = {}
        for tt in self.schema or []:
            if not isinstance(tt, dict):
                continue
            _t_canon = (
                self._canonical_table_name(
                    str(tt.get("original_table_name") or tt.get("table_name") or "")
                )
                or str(tt.get("original_table_name") or tt.get("table_name") or "")
            ).lower()
            table_cols[_t_canon] = {
                norm_col
                for norm_col in (
                    str(c.get("original_column_name") or c.get("col") or "").lower()
                    for c in (tt.get("columns") or [])
                    if isinstance(c, dict)
                )
                if norm_col
            }
            for fk_col, ref_t, ref_c in self._get_foreign_key_info(_t_canon):
                if not fk_col:
                    continue
                ref_canon = (self._canonical_table_name(ref_t) or (ref_t or "")).lower()
                if ref_canon and ref_canon in table_cols:
                    fk_adj.setdefault(_t_canon, []).append(
                        (ref_canon, fk_col.lower(), (ref_c or "").lower())
                    )
                    fk_adj.setdefault(ref_canon, []).append(
                        (_t_canon, fk_col.lower(), (ref_c or "").lower())
                    )
        j_max_hops = int(os.getenv("ROLE_SLOT_J_MAX_HOPS", "3"))
        j_keys: Set[Tuple[str, str]] = set()
        sel_list = sorted(sel_tables)
        for _i in range(len(sel_list)):
            for _j in range(_i + 1, len(sel_list)):
                j_keys |= self._fk_shortest_path_cols(fk_adj, sel_list[_i], sel_list[_j], j_max_hops)
        for t in sel_tables:
            for nb, c, rc in fk_adj.get(t, []):
                j_keys.add((t, c))
            for pk in self._get_primary_key_columns(t):
                j_keys.add((t, pk.lower()))
        j_keys = {(t, c) for (t, c) in j_keys if c in table_cols.get(t, set())}

        unprotected: Dict[str, List[Tuple[str, NodeItem, str, str]]] = {}
        for nid, n, t_canon, c_lower in col_items:
            is_struct = bool(struct_pat.search(c_lower)) and len(c_lower) <= 20
            if not is_struct:
                continue
            if (t_canon, c_lower) in j_keys:
                if float(n.score or 0.0) < join_floor:
                    n.score = join_floor
                if "role_slot_join" not in n.source_types:
                    n.source_types.append("role_slot_join")
                continue
            if c_lower and (c_lower in q_text or c_lower.replace("_", " ") in q_text):
                if "role_slot_evid" not in n.source_types:
                    n.source_types.append("role_slot_evid")
                continue

            if q_literals:
                _vtext = (n.value_description or "").lower()
                if n.examples:
                    _vtext += " " + " ".join(str(x) for x in n.examples[:10]).lower()
                if _vtext and any(_lit in _vtext for _lit in q_literals):
                    if "role_slot_value" not in n.source_types:
                        n.source_types.append("role_slot_value")
                    continue
            if float(n.score or 0.0) >= min_seed:
                if "role_slot_seed" not in n.source_types:
                    n.source_types.append("role_slot_seed")
                continue
            unprotected.setdefault(t_canon, []).append((nid, n, t_canon, c_lower))

        dropped = 0
        rerank_min = float(os.getenv("ROLE_SLOT_RERANK_MIN", "0.5"))
        protected: Set[str] = set()
        rerank_score_by_nid: Dict[str, float] = {}
        if unprotected and self.rerank_enabled:
            question = str(
                query.get("question")
                or query.get("rewritten_question")
                or query.get("original_question")
                or ""
            ).strip()
            evidence = str(query.get("evidence") or "").strip()
            rerank_query = question if not evidence else f"{question} Evidence: {evidence}"
            if rerank_query:
                for t_canon, items in unprotected.items():
                    docs = [self._column_to_rerank_doc(n) for (_, n, _, _) in items]
                    try:
                        ranked = self.reranker(rerank_query, docs, top_n=len(docs))
                    except Exception as e:
                        logger.warning(f"RoleSlot rerank failed for {t_canon}: {e}")
                        continue
                    for item in ranked:
                        idx = item.get("index")
                        if not isinstance(idx, int) or idx < 0 or idx >= len(items):
                            continue
                        _sc = float(item.get("score", 0.0))
                        rerank_score_by_nid[items[idx][0]] = _sc
                        if _sc >= rerank_min:
                            _pn = items[idx][1]
                            if "role_slot_rerank" not in _pn.source_types:
                                _pn.source_types.append("role_slot_rerank")
                            protected.add(items[idx][0])

        dropped = 0
        quota = int(os.getenv("ROLE_SLOT_PER_TABLE_QUOTA", "0"))

        rank_by_rerank = os.getenv("ROLE_SLOT_QUOTA_BY_RERANK", "1") == "1"
        for _t, items in unprotected.items():
            if quota > 0:
                if rank_by_rerank:
                    items = sorted(
                        items,
                        key=lambda x: (
                            -(
                                rerank_score_by_nid.get(x[0], -1.0)
                                if x[0] in rerank_score_by_nid
                                else float(x[1].score or 0.0)
                            )
                        ),
                    )
                else:
                    items = sorted(items, key=lambda x: -float(x[1].score or 0.0))
                keep_n = quota
            else:
                keep_n = 0
            for nid, n, _, _ in items:
                if nid in protected:
                    continue
                if keep_n > 0:
                    keep_n -= 1
                    if "role_slot_quota" not in n.source_types:
                        n.source_types.append("role_slot_quota")
                    continue
                del final_candidates[nid]
                dropped += 1
        return dropped

    @staticmethod
    def _fk_shortest_path_cols(
        fk_adj: Dict[str, List[Tuple[str, str, str]]], src: str, dst: str, max_hops: int
    ) -> Set[Tuple[str, str]]:

        if src == dst or src not in fk_adj:
            return set()
        prev: Dict[str, str] = {src: ""}
        q = deque([src])
        found = False
        while q and not found:
            cur = q.popleft()
            for nb, _, _ in fk_adj.get(cur, []):
                if nb in prev:
                    continue
                prev[nb] = cur
                if nb == dst:
                    found = True
                    break
                q.append(nb)
        if not found:
            return set()
        path = [dst]
        while prev[path[-1]]:
            path.append(prev[path[-1]])
        path.reverse()
        if len(path) - 1 > max_hops:
            return set()
        cols: Set[Tuple[str, str]] = set()
        for a, b in zip(path, path[1:]):
            for nb, c, rc in fk_adj.get(a, []):
                if nb == b:
                    cols.add((a, c))
                    if rc:
                        cols.add((b, rc))
        return cols

    def _expand_ppr_neighborhood(self, seed_nodes_map: Dict[str, NodeItem]) -> Dict[str, NodeItem]:

        if not seed_nodes_map:
            return {}

        if self.ppr_hops <= 0:
            return dict(seed_nodes_map)

        expanded: Dict[str, NodeItem] = dict(seed_nodes_map)
        frontier: Set[str] = set(seed_nodes_map.keys())
        visited: Set[str] = set(seed_nodes_map.keys())

        with self.driver.session(database=self.neo4j_database) as session:
            for _ in range(self.ppr_hops):
                if not frontier:
                    break

                res = session.run(
                    (
                        """
                        MATCH (n)-[r]-(m)
                        WHERE elementId(n) IN $ids
                          AND (n:Table OR n:Column)
                          AND (m:Table OR m:Column)
                          AND (
                              (m:Table AND m.db_id = $db_id)
                              OR
                              (m:Column AND EXISTS {
                                  MATCH (t2:Table {db_id: $db_id})-[:CONTAINS_COLUMN]->(m)
                              })
                          )
                        OPTIONAL MATCH (t:Table {db_id: $db_id})-[:CONTAINS_COLUMN]->(m)
                        RETURN DISTINCT elementId(m) as id,
                               m.name as name,
                               m.original_name as original_name,
                               labels(m) as labels,
                               m.table_name as table_name,
                               t.original_name as table_original_name,
                               m.description as description,
                               properties(m)['value_description'] as value_description,
                               properties(m)['examples'] as examples,
                               properties(m)['sample_values'] as sample_values
                        LIMIT $cap
                        """
                        if (self.db_id and self.use_db_id_filter)
                        else """
                        MATCH (n)-[r]-(m)
                        WHERE elementId(n) IN $ids
                          AND (n:Table OR n:Column)
                          AND (m:Table OR m:Column)
                        OPTIONAL MATCH (t:Table {name: m.table_name})
                        RETURN DISTINCT elementId(m) as id,
                               m.name as name,
                               m.original_name as original_name,
                               labels(m) as labels,
                               m.table_name as table_name,
                               t.original_name as table_original_name,
                               m.description as description,
                               properties(m)['value_description'] as value_description,
                               properties(m)['examples'] as examples,
                               properties(m)['sample_values'] as sample_values
                        LIMIT $cap
                        """
                    ),
                    ids=list(frontier),
                    cap=self.ppr_neighbor_cap,
                    db_id=self.db_id,
                )

                new_frontier: Set[str] = set()
                for r in res:
                    nid = r["id"]
                    if nid not in expanded:
                        examples = r.get("examples")
                        if not isinstance(examples, list):
                            sample_values = r.get("sample_values")
                            examples = sample_values if isinstance(sample_values, list) else []
                        expanded[nid] = NodeItem(
                            id=nid,
                            name=r["name"],
                            labels=r["labels"],
                            table_name=r.get("table_name"),
                            original_name=r.get("original_name"),
                            table_original_name=r.get("table_original_name"),
                            score=0.0,
                            description=r.get("description", ""),
                            value_description=r.get("value_description", "") or "",
                            examples=examples,
                            source_types=["ppr_neighbor"],
                        )

                    if nid not in visited:
                        new_frontier.add(nid)

                visited.update(new_frontier)
                frontier = new_frontier

        return expanded

    def _merge_source_types(self, left: List[str], right: List[str]) -> List[str]:
        out: List[str] = []
        for s in list(left or []) + list(right or []):
            if isinstance(s, str) and s and s not in out:
                out.append(s)
        return out

    def _normalize_source_tag(self, src: str) -> str:
        s = str(src or "").lower()
        if "ppr" in s or "seed" in s:
            return "ppr"
        if "tog" in s or "path" in s or "expand" in s:
            return "tog"
        if "rerank" in s:
            return "rerank"
        if "repair" in s or "fallback" in s:
            return "repair"
        if "bridge" in s or "fk" in s:
            return "bridge"
        if "semantic" in s or "consistency" in s:
            return "semantic"
        if "phase2_fetch" in s or "fetch" in s:
            return "phase2_fetch"
        return "other"

    def _collect_columns_from_nodes(self, nodes: Dict[str, NodeItem]) -> Set[str]:
        cols: Set[str] = set()
        if not isinstance(nodes, dict):
            return cols
        for n in nodes.values():
            if not isinstance(n, NodeItem) or not n.is_column:
                continue
            t = (
                self._canonical_table_name(str(n.table_name or "").strip())
                or str(n.table_name or "").strip()
            )
            c = str(n.original_name or n.name or "").strip()
            if t and c:
                cols.add(f"{t}.{c}".lower())
        return cols

    def _collect_columns_from_schema_map(self, schema_map: Dict[str, List[str]]) -> Set[str]:
        cols: Set[str] = set()
        if not isinstance(schema_map, dict):
            return cols
        for t_name, c_list in schema_map.items():
            canonical_t = (
                self._canonical_table_name(str(t_name or "").strip()) or str(t_name or "").strip()
            )
            if not canonical_t or not isinstance(c_list, list):
                continue
            for c in c_list:
                c_name = str(c or "").strip()
                if c_name:
                    cols.add(f"{canonical_t}.{c_name}".lower())
        return cols

    def _required_pairs(self, query: Dict[str, Any], include_soft: bool = True) -> Set[Tuple[str, str]]:
        merged = self._extract_required_schema_hints(query)
        if include_soft:
            merged = self._merge_schema_maps(merged, self._extract_strict_value_hit_schema(query))
        pairs: Set[Tuple[str, str]] = set()
        for t_name, cols in merged.items():
            canonical_t = self._canonical_table_name(t_name) or t_name
            t_l = str(canonical_t or "").lower()
            if not t_l or not isinstance(cols, list):
                continue
            for c in cols:
                c_l = str(c or "").strip().lower()
                if c_l:
                    pairs.add((t_l, c_l))
        return pairs

    def _strict_required_tables(self, query: Dict[str, Any]) -> Set[str]:
        strict_map = self._extract_strict_value_hit_schema(query)
        out: Set[str] = set()
        for t_name in strict_map.keys():
            canonical_t = self._canonical_table_name(t_name) or t_name
            t_l = str(canonical_t or "").lower()
            if t_l:
                out.add(t_l)
        return out

    def _strict_required_pairs(self, query: Dict[str, Any]) -> Set[Tuple[str, str]]:
        strict_map = self._extract_strict_value_hit_schema(query)
        pairs: Set[Tuple[str, str]] = set()
        for t_name, cols in strict_map.items():
            canonical_t = self._canonical_table_name(t_name) or t_name
            t_l = str(canonical_t or "").lower()
            if not t_l or not isinstance(cols, list):
                continue
            for c in cols:
                c_l = str(c or "").strip().lower()
                if c_l:
                    pairs.add((t_l, c_l))
        return pairs

    def _final_column_score(
        self, node: NodeItem, query: Dict[str, Any], rerank_score: Optional[float] = None
    ) -> float:
        table_name = self._canonical_table_name(node.table_name or "") or (node.table_name or "")
        col_name = str(node.original_name or node.name or "")

        rerank_part = 0.0
        if rerank_score is not None and rerank_score >= 0:
            rerank_part = float(rerank_score)
        else:
            rerank_part = max(0.0, min(1.0, float(node.score or 0.0)))

        evidence_part = max(
            0.0, min(1.0, self._score_evidence_column_alignment(query, table_name, col_name) / 8.0)
        )
        structure_part = (
            1.0
            if str(col_name).lower() in {str(x).lower() for x in self._get_join_key_columns(table_name)}
            else 0.0
        )
        prior_part = max(0.0, min(1.0, float(node.score or 0.0)))

        wr = self.final_score_weight_rerank
        we = self.final_score_weight_evidence
        ws = self.final_score_weight_structure
        wp = self.final_score_weight_prior
        denom = wr + we + ws + wp
        if denom <= 1e-9:
            wr, we, ws, wp, denom = 0.45, 0.30, 0.15, 0.10, 1.0

        return (wr * rerank_part + we * evidence_part + ws * structure_part + wp * prior_part) / denom

    def _stage_source_distribution(self, nodes: Optional[Dict[str, NodeItem]]) -> Dict[str, int]:
        dist: Dict[str, int] = {
            "ppr": 0,
            "tog": 0,
            "rerank": 0,
            "repair": 0,
            "bridge": 0,
            "semantic": 0,
            "other": 0,
        }
        if not isinstance(nodes, dict):
            return dist
        for n in nodes.values():
            if not isinstance(n, NodeItem) or not n.is_column:
                continue
            tags = n.source_types if isinstance(n.source_types, list) and n.source_types else ["other"]
            mapped = {self._normalize_source_tag(t) for t in tags}
            for m in mapped:
                dist[m] = dist.get(m, 0) + 1
        return dist

    def _record_stage_trace(
        self,
        stage_name: str,
        *,
        nodes: Optional[Dict[str, NodeItem]] = None,
        schema_map: Optional[Dict[str, List[str]]] = None,
        source_nodes: Optional[Dict[str, NodeItem]] = None,
    ) -> None:
        if os.getenv("STAGE_TRACE_ENABLED", "0") != "1":
            return

        if isinstance(nodes, dict):
            cur_cols = self._collect_columns_from_nodes(nodes)
            src_nodes = nodes
        elif isinstance(schema_map, dict):
            cur_cols = self._collect_columns_from_schema_map(schema_map)
            src_nodes = source_nodes if isinstance(source_nodes, dict) else None
        else:
            return

        added = cur_cols - self._stage_trace_last_cols
        removed = self._stage_trace_last_cols - cur_cols

        idx = self._stage_trace_name_counter.get(stage_name, 0) + 1
        self._stage_trace_name_counter[stage_name] = idx
        unique_stage = stage_name if idx == 1 else f"{stage_name}#{idx}"

        self._stage_trace.append(
            {
                "stage_name": unique_stage,
                "column_count": len(cur_cols),
                "added_columns": len(added),
                "removed_columns": len(removed),
                "source_types": self._stage_source_distribution(src_nodes),
                "column_keys": sorted(cur_cols),
            }
        )
        self._stage_trace_last_cols = cur_cols

    def _rerank_filter_columns(
        self, nodes: Dict[str, NodeItem], query: Dict[str, Any], stage: str = "phase1"
    ) -> Dict[str, NodeItem]:
        if not self.rerank_enabled or not nodes:
            return nodes

        columns: List[Tuple[str, NodeItem]] = [(nid, n) for nid, n in nodes.items() if n.is_column]
        if not columns:
            return nodes

        question = str(
            query.get("question")
            or query.get("rewritten_question")
            or query.get("original_question")
            or ""
        ).strip()
        evidence = str(query.get("evidence") or "").strip()
        rerank_query = question if not evidence else f"{question} Evidence: {evidence}"
        if not rerank_query:
            return nodes

        columns_by_table: Dict[str, List[Tuple[str, NodeItem]]] = {}
        for nid, node in columns:
            table_name = self._canonical_table_name(node.table_name or "") or (node.table_name or "")
            columns_by_table.setdefault(table_name, []).append((nid, node))

        score_by_id: Dict[str, float] = {}
        top_n = self.rerank_stage1_topn if stage == "phase1" else self.rerank_stage2_topn

        for table_name, items in columns_by_table.items():
            docs: List[str] = []
            col_ids: List[str] = []
            for nid, node in items:
                col_ids.append(nid)
                docs.append(self._column_to_rerank_doc(node))

            if not docs:
                continue

            top_n_table = min(top_n, len(docs))
            try:
                ranked = self.reranker(rerank_query, docs, top_n=top_n_table)
            except Exception as e:
                logger.warning(f"Rerank failed at {stage} for table {table_name}: {e}")
                continue

            for item in ranked:
                idx = item.get("index")
                if not isinstance(idx, int) or idx < 0 or idx >= len(col_ids):
                    continue
                score_by_id[col_ids[idx]] = float(item.get("score", 0.0))

        if not score_by_id:
            return nodes

        required_pairs = self._required_pairs(query, include_soft=True)
        strict_required_pairs = self._strict_required_pairs(query)
        strict_required_tables = self._strict_required_tables(query)

        rerank_values = [float(v) for v in score_by_id.values()]
        rerank_min = min(rerank_values) if rerank_values else 0.0
        rerank_max = max(rerank_values) if rerank_values else 1.0

        def norm_rerank(v: float) -> float:
            if rerank_max <= rerank_min + 1e-12:
                return 0.5
            return (float(v) - rerank_min) / (rerank_max - rerank_min)

        filtered: Dict[str, NodeItem] = {}
        table_to_cols: Dict[str, List[Tuple[str, NodeItem, float]]] = {}
        for nid, node in nodes.items():
            if node.is_table:
                filtered[nid] = node
                continue
            if not node.is_column:
                filtered[nid] = node
                continue

            rerank_score = score_by_id.get(nid)
            node_score_norm = max(0.0, min(1.0, float(node.score or 0.0)))
            if rerank_score is not None:
                rerank_norm = norm_rerank(float(rerank_score))
                fused = (1.0 - self.rerank_weight) * node_score_norm + self.rerank_weight * rerank_norm
                node.score = fused

            table_name = self._canonical_table_name(node.table_name or "") or (node.table_name or "")
            table_to_cols.setdefault(table_name, []).append(
                (nid, node, float(rerank_score) if rerank_score is not None else -1.0)
            )

        if stage == "phase1" and not self.rerank_stage1_filter:
            return nodes

        table_count = len(self.schema) if isinstance(self.schema, list) else 0
        strict_large_db = self.rerank_large_db_strict and table_count >= self.large_db_table_threshold

        budget = self._compute_query_adaptive_budget(query)
        demand = max(0.0, min(1.0, float(budget.get("demand", 0.5) or 0.5)))

        global_cap = (
            self.rerank_global_col_cap_phase1
            if stage == "phase1"
            else self.rerank_global_col_cap_phase2
        )
        cap_gain_ratio = max(0.0, float(os.getenv("ADAPTIVE_CAP_GAIN_RATIO", "0.4")))
        global_cap = max(1, int(round(global_cap * (1.0 + cap_gain_ratio * demand))))

        for table_name, rows in table_to_cols.items():
            rows.sort(key=lambda x: float(x[1].score or 0.0), reverse=True)
            join_keys_l = {str(x).lower() for x in self._get_join_key_columns(table_name)}

            cap = min(len(rows), self.rerank_stage2_max_keep_per_table)
            if strict_large_db:
                cap = min(cap, self.rerank_large_db_max_cols_per_table)
            cap = min(len(rows), max(1, int(round(cap * (1.0 + 0.30 * demand)))))

            _wide_tbl_threshold = max(10, int(os.getenv("RERANK_WIDE_TABLE_THRESHOLD", "20")))
            _wide_tbl_cap = max(2, int(os.getenv("RERANK_WIDE_TABLE_CAP", "4")))
            _tbl_obj = self.schema_lookup.get(table_name) or self._lower_key_index.get(
                table_name.lower() if isinstance(table_name, str) else ""
            )
            _total_cols_in_tbl = len(_tbl_obj.get("columns", [])) if isinstance(_tbl_obj, dict) else 0
            if _total_cols_in_tbl > _wide_tbl_threshold:
                cap = min(cap, _wide_tbl_cap)

            valid_scores = sorted([s for _, _, s in rows if s >= 0])
            quantile_cut = -1e9
            if valid_scores:
                q = self.rerank_stage2_quantile
                if strict_large_db:
                    q = min(0.90, q + 0.10)
                q_idx = int(round((len(valid_scores) - 1) * q))
                q_idx = max(0, min(len(valid_scores) - 1, q_idx))
                quantile_cut = valid_scores[q_idx]

            kept = 0
            pending_optional: List[Tuple[str, NodeItem, float]] = []
            for nid, node, rerank_score in rows:
                c_name = str(node.original_name or node.name or "").lower()
                pair = (table_name.lower(), c_name)
                is_required = pair in required_pairs
                is_strict_required = pair in strict_required_pairs
                is_join_key = c_name in join_keys_l
                is_table_hard = table_name.lower() in strict_required_tables

                pass_threshold = rerank_score >= max(self.rerank_min_score, quantile_cut)
                if is_strict_required or is_join_key or is_table_hard:
                    pass_threshold = True

                final_score = self._final_column_score(
                    node, query, rerank_score if rerank_score >= 0 else None
                )
                node.score = final_score

                if pass_threshold and kept < cap:
                    filtered[nid] = node
                    kept += 1
                elif (not is_required) and (not is_join_key):
                    pending_optional.append((nid, node, final_score))

            min_keep = min(cap, 1 if stage == "phase2" else self.rerank_stage2_min_keep_per_table)
            if kept < min_keep:
                pending_optional.sort(key=lambda x: x[2], reverse=True)
                for nid, node, score in pending_optional:
                    if nid in filtered:
                        continue
                    filtered[nid] = node
                    kept += 1
                    if kept >= min_keep:
                        break

        col_ids = [nid for nid, n in filtered.items() if n.is_column]
        if global_cap > 0 and len(col_ids) > global_cap:
            required_ids: Set[str] = set()
            optional_ids: List[Tuple[str, float]] = []
            for nid in col_ids:
                n = filtered[nid]
                table_name = self._canonical_table_name(n.table_name or "") or (n.table_name or "")
                t_l = str(table_name).lower()
                c_l = str(n.original_name or n.name or "").lower()
                pair = (t_l, c_l)
                is_required = pair in required_pairs or pair in strict_required_pairs
                is_join_key = c_l in {str(x).lower() for x in self._get_join_key_columns(table_name)}
                if is_required or is_join_key:
                    required_ids.add(nid)
                else:
                    optional_ids.append((nid, float(n.score or 0.0)))

            remaining = max(0, global_cap - len(required_ids))
            optional_ids.sort(key=lambda x: x[1], reverse=True)
            keep_optional = {nid for nid, _ in optional_ids[:remaining]}
            keep_ids = required_ids | keep_optional
            for nid in list(filtered.keys()):
                n = filtered[nid]
                if n.is_column and nid not in keep_ids:
                    filtered.pop(nid, None)

        return filtered

    def _column_to_rerank_doc(self, node: NodeItem) -> str:
        parts = [
            f"table: {node.table_name or ''}",
            f"column: {node.original_name or node.name or ''}",
            f"description: {node.description or ''}",
            f"value_description: {node.value_description or ''}",
        ]
        if isinstance(node.examples, list) and node.examples:
            ex = ", ".join([str(x) for x in node.examples[:5]])
            parts.append(f"examples: {ex}")
        return " | ".join(parts)

    def _dynamic_select_by_confidence(
        self,
        ranked_items: List[Tuple[str, float]],
        cap: int,
        min_conf: float,
        drop_ratio: float,
        min_keep: int,
        query_signal: float = 0.5,
    ) -> List[str]:

        if not ranked_items:
            return []

        cap = max(1, cap)
        signal = max(0.0, min(1.0, float(query_signal or 0.0)))
        min_conf_adj = max(0.0, min(1.0, float(min_conf) - 0.10 * signal))
        drop_ratio_adj = max(0.0, min(1.0, float(drop_ratio) - 0.12 * signal))
        _signal_uplift = float(os.getenv("PPR_SIGNAL_UPWEIGHT", "0.45"))
        min_keep_adj = max(1, int(round(float(min_keep) * (1.0 + _signal_uplift * signal))))
        min_keep = max(1, min(min_keep_adj, cap))
        top_score = max(float(ranked_items[0][1] or 0.0), 1e-12)

        selected: List[str] = []
        prev_score = None
        for idx, (nid, score) in enumerate(ranked_items):
            if len(selected) >= cap:
                break

            score_f = float(score or 0.0)
            conf = score_f / top_score

            if idx < min_keep:
                selected.append(nid)
                prev_score = score_f
                continue

            if conf < min_conf_adj:
                break

            if prev_score is not None and prev_score > 0:
                ratio = score_f / prev_score
                if ratio < drop_ratio_adj:
                    break

            selected.append(nid)
            prev_score = score_f

        if not selected:
            selected = [nid for nid, _ in ranked_items[:min_keep]]

        return selected

    def _build_evidence_seed_nodes(self, query: Dict[str, Any]) -> Dict[str, NodeItem]:

        required = self._extract_required_schema_hints(query)
        strict_hits = self._extract_strict_value_hit_schema(query)
        merged = self._merge_schema_maps(required, strict_hits)

        max_tables = self.evidence_seed_max_tables
        max_cols_per_table = self.evidence_seed_max_cols

        trimmed: Dict[str, List[str]] = {}
        for t_name in list(merged.keys())[:max_tables]:
            cols = merged.get(t_name, [])
            trimmed[t_name] = cols[:max_cols_per_table] if isinstance(cols, list) else []

        if not trimmed:
            return {}

        return self._fetch_nodes_by_names(trimmed)

    def _extract_strict_value_hit_schema(self, query: Dict[str, Any]) -> Dict[str, List[str]]:

        out: Dict[str, List[str]] = {}
        if not isinstance(self.schema, list):
            return out

        evidence = str(query.get("evidence") or "")
        question = str(query.get("question") or query.get("original_question") or "")
        merged_text = f"{question} {evidence}"
        quoted_values = re.findall(r"'([^']+)'|\"([^\"]+)\"", merged_text)
        values = [str(a or b).strip().lower() for a, b in quoted_values if str(a or b).strip()]
        if not values:
            return out

        max_tables = self.strict_value_hit_max_tables
        max_cols_per_table = self.strict_value_hit_max_cols

        for table in self.schema:
            t_name = table.get("table_name")
            if not isinstance(t_name, str) or not t_name:
                continue
            hits: List[str] = []
            for col in table.get("columns", []):
                if not isinstance(col, dict):
                    continue
                sample_values = col.get("sample_values", [])
                if not isinstance(sample_values, list) or not sample_values:
                    continue
                sample_norm = {str(v).strip().lower() for v in sample_values if str(v).strip()}
                if not sample_norm:
                    continue
                if any(v in sample_norm for v in values):
                    col_name = col.get("original_column_name") or col.get("col")
                    if isinstance(col_name, str) and col_name and col_name not in hits:
                        hits.append(col_name)

            if hits:
                out[t_name] = hits[:max_cols_per_table]
                if len(out) >= max_tables:
                    break

        return out

    def _merge_schema_maps(
        self, base: Dict[str, List[str]], extra: Dict[str, List[str]]
    ) -> Dict[str, List[str]]:
        merged: Dict[str, List[str]] = {}
        for src in (base, extra):
            if not isinstance(src, dict):
                continue
            for t_name, cols in src.items():
                canonical_t = self._canonical_table_name(t_name)
                if not canonical_t:
                    continue
                merged.setdefault(canonical_t, [])
                if isinstance(cols, list):
                    for c in cols:
                        if isinstance(c, str) and c and c not in merged[canonical_t]:
                            merged[canonical_t].append(c)
        return merged

    def _inject_required_candidates(
        self, candidates: Dict[str, NodeItem], query: Dict[str, Any]
    ) -> Dict[str, NodeItem]:

        max_inject_nodes = self.required_inject_max_nodes
        if max_inject_nodes == 0:
            return candidates

        required = self._merge_schema_maps(
            self._extract_required_schema_hints(query),
            self._extract_strict_value_hit_schema(query),
        )
        strict_pairs = self._strict_required_pairs(query)
        if not required:
            return candidates

        fetched = self._fetch_nodes_by_names(required)
        injected = 0
        for nid, node in fetched.items():
            if nid in candidates:
                continue
            if node.is_column:
                t_l = str(
                    self._canonical_table_name(node.table_name or "") or (node.table_name or "")
                ).lower()
                c_l = str(node.original_name or node.name or "").lower()
                pair = (t_l, c_l)
                if pair not in strict_pairs:
                    align = self._score_evidence_column_alignment(
                        query, t_l, str(node.original_name or node.name or "")
                    )
                    if align < self.required_inject_non_strict_min_align:
                        continue
            candidates[nid] = node
            injected += 1
            if injected >= max_inject_nodes:
                break

        return candidates

    def _parse_neo4j_result_to_nodes(self, result, node_map: Dict[str, NodeItem]):

        for r in result:
            nid = r["id"]
            score = float(r["score"])
            examples = r.get("examples")
            if not isinstance(examples, list):
                sample_values = r.get("sample_values")
                examples = sample_values if isinstance(sample_values, list) else []
            if nid in node_map:
                if score > node_map[nid].score:
                    node_map[nid].score = score
                if not node_map[nid].description and r.get("description"):
                    node_map[nid].description = r.get("description", "")
                if not node_map[nid].value_description and r.get("value_description"):
                    node_map[nid].value_description = r.get("value_description", "")
                if not node_map[nid].examples and examples:
                    node_map[nid].examples = examples
            else:
                node_map[nid] = NodeItem(
                    id=nid,
                    name=r["name"],
                    labels=r["labels"],
                    table_name=r.get("table_name"),
                    original_name=r.get("original_name"),
                    table_original_name=r.get("table_original_name"),
                    score=score,
                    description=r.get("description", ""),
                    value_description=r.get("value_description", "") or "",
                    examples=examples,
                    source_types=["seed_vector"],
                )

    def _estimate_query_complexity(self, question_l: str, evidence_l: str) -> str:
        text = f"{question_l} {evidence_l}"
        hard_markers = [
            "join",
            "group by",
            "having",
            "except",
            "intersect",
            "union",
            "between",
            "distinct",
            "order by",
        ]
        agg_markers = [
            "average",
            "avg",
            "max",
            "min",
            "count",
            "sum",
            "highest",
            "lowest",
            "top",
            "most",
            "least",
        ]

        hard_hits = sum(1 for m in hard_markers if m in text)
        agg_hits = sum(1 for m in agg_markers if m in text)
        quoted_vals = re.findall(r"'([^']+)'|\"([^\"]+)\"", text)
        val_count = len([1 for a, b in quoted_vals if (a or b)])

        if hard_hits >= 2 or (hard_hits >= 1 and agg_hits >= 2) or val_count >= 3:
            return "complex"
        if hard_hits == 0 and agg_hits <= 1 and val_count <= 1:
            return "simple"
        return "medium"

    def _get_dynamic_ppr_topk(self) -> Tuple[int, int]:
        budget = self._adaptive_budget_cache or {}
        demand = max(0.0, min(1.0, float(budget.get("demand", 0.5) or 0.5)))
        uncertainty = max(0.0, min(1.0, float(budget.get("uncertainty", 0.5) or 0.5)))
        cross_table = max(0.0, min(1.0, float(budget.get("cross_table", 0.0) or 0.0)))

        table_min = max(2, int(os.getenv("PPR_TOPK_TABLES_MIN", "4")))
        table_max = max(
            table_min,
            int(
                os.getenv("PPR_TOPK_TABLES_MAX", str(max(self.ppr_topk_tables_default, table_min + 6)))
            ),
        )
        col_min = max(4, int(os.getenv("PPR_TOPK_COLUMNS_MIN", "10")))
        col_max = max(
            col_min,
            int(
                os.getenv("PPR_TOPK_COLUMNS_MAX", str(max(self.ppr_topk_columns_default, col_min + 24)))
            ),
        )

        table_signal = 0.55 * demand + 0.30 * uncertainty + 0.15 * cross_table
        col_signal = 0.50 * demand + 0.35 * uncertainty + 0.15 * cross_table

        topk_tables = int(round(table_min + (table_max - table_min) * table_signal))
        topk_columns = int(round(col_min + (col_max - col_min) * col_signal))

        if self.recall_boost:
            topk_tables = min(table_max, topk_tables + 1)
            topk_columns = min(col_max, topk_columns + 4)

        return max(1, topk_tables), max(1, topk_columns)

    def _complexity_label_to_score(self, label: str) -> float:
        text = str(label or "").strip().lower()
        if text == "simple":
            return 0.2
        if text == "complex":
            return 0.85
        return 0.5

    def _estimate_semantic_complexity_fallback(self, query: Dict[str, Any]) -> float:
        q = str(query.get("question") or query.get("original_question") or "").lower()
        e = str(query.get("evidence") or "").lower()
        level = self._estimate_query_complexity(q, e)
        return self._complexity_label_to_score(level)

    def _compute_seed_uncertainty(
        self,
        table_ranked: Optional[List[Tuple[str, float]]] = None,
        column_ranked: Optional[List[Tuple[str, float]]] = None,
    ) -> float:
        def _margin_unc(rank: List[Tuple[str, float]]) -> float:
            if not rank:
                return 1.0
            top = float(rank[0][1] or 0.0)
            if top <= 1e-12:
                return 1.0
            k = min(5, len(rank))
            avgk = sum(float(s or 0.0) for _, s in rank[:k]) / float(k)
            margin = max(0.0, min(1.0, (top - avgk) / top))
            return 1.0 - margin

        t_unc = _margin_unc(table_ranked or [])
        c_unc = _margin_unc(column_ranked or [])
        return max(0.0, min(1.0, 0.45 * t_unc + 0.55 * c_unc))

    def _compute_cross_table_strength(self, query: Dict[str, Any]) -> float:
        required = self._extract_required_schema_hints(query)
        strict = self._extract_strict_value_hit_schema(query)
        merged = self._merge_schema_maps(required, strict)
        table_span = len([t for t in merged.keys() if isinstance(t, str) and t])
        if table_span <= 1:
            return 0.0
        return max(0.0, min(1.0, (table_span - 1) / 4.0))

    def _compute_query_adaptive_budget(
        self,
        query: Dict[str, Any],
        table_ranked: Optional[List[Tuple[str, float]]] = None,
        column_ranked: Optional[List[Tuple[str, float]]] = None,
    ) -> Dict[str, Any]:
        if self._adaptive_budget_cache is not None and table_ranked is None and column_ranked is None:
            return self._adaptive_budget_cache

        complexity_score_raw = query.get("complexity_score")
        complexity_conf_raw = query.get("complexity_confidence")
        complexity_label = str(query.get("complexity_label") or "").strip().lower()

        fallback_score = self._estimate_semantic_complexity_fallback(query)
        if isinstance(complexity_score_raw, (int, float)):
            llm_score = max(0.0, min(1.0, float(complexity_score_raw)))
        else:
            llm_score = self._complexity_label_to_score(complexity_label)

        llm_conf = float(complexity_conf_raw) if isinstance(complexity_conf_raw, (int, float)) else 0.5
        llm_conf = max(0.0, min(1.0, llm_conf))
        complexity_score = max(0.0, min(1.0, llm_conf * llm_score + (1.0 - llm_conf) * fallback_score))

        uncertainty = self._compute_seed_uncertainty(
            table_ranked=table_ranked, column_ranked=column_ranked
        )
        cross_table = self._compute_cross_table_strength(query)

        demand = max(0.0, min(1.0, 0.62 * complexity_score + 0.23 * uncertainty + 0.15 * cross_table))

        budget = {
            "complexity_score": round(float(complexity_score), 4),
            "complexity_confidence": round(float(llm_conf), 4),
            "complexity_label": complexity_label
            if complexity_label in {"simple", "medium", "complex"}
            else (
                "complex"
                if complexity_score >= 0.67
                else ("simple" if complexity_score < 0.34 else "medium")
            ),
            "uncertainty": round(float(uncertainty), 4),
            "cross_table": round(float(cross_table), 4),
            "demand": round(float(demand), 4),
        }
        self._adaptive_budget_cache = budget
        return budget

    def _get_primary_key_columns(self, table_name: str) -> List[str]:

        if not isinstance(self.schema, list):
            return []
        canonical_t = self._canonical_table_name(table_name) or table_name
        for t in self.schema:
            if not isinstance(t, dict):
                continue
            t_name = t.get("table_name") or t.get("original_table_name") or ""
            if (self._canonical_table_name(str(t_name)) or t_name) == canonical_t:
                pks = t.get("primary_keys", [])
                return [str(c) for c in pks] if isinstance(pks, list) else []
        return []

    def _get_foreign_key_info(self, table_name: str) -> List[Dict[str, str]]:

        if not isinstance(self.schema, list):
            return []
        canonical_t = self._canonical_table_name(table_name) or table_name
        for t in self.schema:
            if not isinstance(t, dict):
                continue
            t_name = t.get("table_name") or t.get("original_table_name") or ""
            if (self._canonical_table_name(str(t_name)) or t_name) == canonical_t:
                fks = t.get("foreign_keys", [])
                return fks if isinstance(fks, list) else []
        return []

    def _parallel_get_embeddings(self, texts):
        return {k: vec.tolist() for k, vec in self.embedder.encode_many(texts).items()}

    def _normalize_and_supplement(
        self, rewrite: Dict[str, Any], query: Dict[str, Any]
    ) -> Dict[str, Any]:

        if not isinstance(rewrite, dict):
            return {
                "original_question": query.get("question", ""),
                "intent": query.get("question", ""),
                "anchor_entities": [],
                "literal_bindings": [],
                "complexity_label": "medium",
                "complexity_score": 0.5,
                "complexity_confidence": 0.0,
                "complexity_rationale": "normalize_fallback",
                "reasoning_trace": [],
                "rewritten_question": query.get("question", ""),
                "keywords": [],
                "critic_violations": [],
            }

        out = dict(rewrite)
        out.setdefault("original_question", query.get("question", ""))
        out.setdefault("intent", out.get("rewritten_question", query.get("question", "")))
        out.setdefault("anchor_entities", [])
        out.setdefault("literal_bindings", [])
        out.setdefault("reasoning_trace", [])
        out.setdefault("critic_violations", [])

        if not isinstance(out["anchor_entities"], list):
            out["anchor_entities"] = []
        if not isinstance(out["literal_bindings"], list):
            out["literal_bindings"] = []
        if not isinstance(out["reasoning_trace"], list):
            out["reasoning_trace"] = []
        if not isinstance(out.get("critic_violations"), list):
            out["critic_violations"] = []
        if (
            not isinstance(out.get("rewritten_question"), str)
            or not out.get("rewritten_question", "").strip()
        ):
            out["rewritten_question"] = query.get("question", "")

        rule_label, rule_score = self._rule_based_complexity(out, query)
        out["complexity_label"] = rule_label
        out["complexity_score"] = rule_score
        out["complexity_confidence"] = 0.0
        out["complexity_rationale"] = f"rule_based:{rule_label}/{rule_score:.2f}"

        top25 = query.get("retrieved_top25_columns", [])
        normalized_bindings = []
        for item in out["literal_bindings"]:
            if not isinstance(item, dict):
                continue
            cand = str(item.get("candidate_column", "")).strip()
            literal = str(item.get("literal", "")).strip()

            cand = self._sanitize_candidate_column(cand)

            rule_conf = self._rule_based_binding_confidence(literal, cand, query, top25)
            normalized_bindings.append(
                {
                    "literal": literal,
                    "candidate_column": cand,
                    "confidence": rule_conf,
                    "why": str(item.get("why", "")).strip(),
                }
            )
        out["literal_bindings"] = normalized_bindings

        out["keywords"] = self._build_keywords_from_rules(query, out, top25)

        return out

    def _sanitize_candidate_column(self, candidate_column: str) -> str:

        cand = candidate_column.strip()
        if not cand:
            return cand

        cand_clean = cand.replace("`", "")

        if re.fullmatch(r"\w+\.\w+", cand_clean):
            return cand_clean

        if "." not in cand_clean:
            return ""

        _SQL_KW = frozenset(
            {
                "LIMIT",
                "AND",
                "OR",
                "WHERE",
                "HAVING",
                "GROUP",
                "ORDER",
                "BY",
                "NOT",
                "IN",
                "AS",
                "ON",
                "JOIN",
                "SELECT",
                "FROM",
                "COUNT",
                "SUM",
                "AVG",
                "MIN",
                "MAX",
                "NULL",
                "DISTINCT",
                "BETWEEN",
                "LIKE",
                "IS",
                "CASE",
                "WHEN",
                "THEN",
                "ELSE",
                "END",
                "EXISTS",
                "UNION",
                "ALL",
            }
        )

        for m in re.finditer(r"(\w+)\.(\w+)", cand_clean):
            tbl = m.group(1)
            if tbl.upper() not in _SQL_KW:
                return f"{tbl}.{m.group(2)}"

        for m in re.finditer(r"(\w+)\.(\w[\w ]*?\w)", cand_clean):
            tbl = m.group(1)
            col = m.group(2).strip()
            if tbl.upper() not in _SQL_KW and col:
                return f"{tbl}.{col}"

        return ""

    def _validate_and_enforce(self, rewrite: Dict[str, Any], query: Dict[str, Any]) -> Dict[str, Any]:

        if not isinstance(rewrite, dict):
            return rewrite
        rewrite = self._enforce_rewrite_evidence_consistency(rewrite, query)
        rewrite = self._apply_keyword_pollution_isolation(rewrite, query)
        return rewrite

    def _gate_or_fallback(
        self, original_query: Dict[str, Any], rewrite: Dict[str, Any]
    ) -> Dict[str, Any]:

        if not isinstance(rewrite, dict):
            return rewrite
        rewrite = self._apply_rewrite_soft_fallback(original_query, rewrite)
        rewrite = self._apply_rewrite_hard_gate(original_query, rewrite)
        return rewrite

    def _normalize_rewrite_output(
        self, rewrite: Dict[str, Any], query: Dict[str, Any]
    ) -> Dict[str, Any]:

        return self._normalize_and_supplement(rewrite, query)

    def _build_keywords_from_rules(
        self,
        query: Dict[str, Any],
        rewrite: Dict[str, Any],
        top25_columns: List[str],
    ) -> List[str]:

        MAX_KEYWORDS = int(os.getenv("REWRITE_MAX_KEYWORDS", "13"))
        MIN_BINDING_CONFIDENCE_FOR_KEYWORD = 0.25

        candidates: List[Tuple[str, float, bool]] = []
        seen_lower: Set[str] = set()

        def _add(kw: str, weight: float, is_tc: bool) -> None:
            kw_clean = kw.strip()
            if not kw_clean or kw_clean.lower() in seen_lower:
                return

            if is_tc and "." in kw_clean:
                candidates.append((kw_clean, weight, is_tc))
                seen_lower.add(kw_clean.lower())

                table_part = kw_clean.rsplit(".", 1)[0].strip()
                if table_part and table_part.lower() not in seen_lower:
                    candidates.append((table_part, weight * 0.3, False))
                    seen_lower.add(table_part.lower())
            else:
                candidates.append((kw_clean, weight, is_tc))
                seen_lower.add(kw_clean.lower())

        if isinstance(top25_columns, list):
            for col in top25_columns[:8]:
                if isinstance(col, str) and "." in col:
                    _add(col, 2.0, True)

        for b in rewrite.get("literal_bindings", []):
            if not isinstance(b, dict):
                continue
            cand = str(b.get("candidate_column", "") or "").strip()
            conf = float(b.get("confidence", 0.0) or 0.0)
            if cand and "." in cand and conf >= MIN_BINDING_CONFIDENCE_FOR_KEYWORD:
                _add(cand, conf * 3.0, True)

        for ent in rewrite.get("anchor_entities", []):
            if isinstance(ent, str) and ent.strip():
                if self._is_anchor_entity_grounded(ent.strip()):
                    is_tc = "." in ent.strip()
                    _add(ent.strip(), 1.5, is_tc)

        evidence = str(query.get("evidence") or "")
        pattern_bindings = self._parse_evidence_column_value_bindings(evidence)
        for col, val in pattern_bindings:
            _add(col, 3.0, True)

            if val and len(val) <= 60:
                _add(val, 1.0, False)

        try:
            signals = self._extract_evidence_signals(query)
            for literal, phrase in signals.get("mapped_pairs", []):
                best_col = ""
                best_score = 0.0
                universe = self._get_schema_column_universe()
                if universe:
                    for t_name, c_name in universe.keys():
                        s = self._score_literal_column_binding(query, literal, phrase, t_name, c_name)
                        if s > best_score:
                            best_score = s
                            best_col = f"{t_name}.{c_name}"
                if best_col and best_score >= self.evidence_literal_rewrite_threshold:
                    _add(best_col, 1.5, True)
        except Exception:
            pass

        tc_candidates = [(kw, w) for kw, w, is_tc in candidates if is_tc]
        non_tc_candidates = [(kw, w) for kw, w, is_tc in candidates if not is_tc]

        tc_candidates.sort(key=lambda x: x[1], reverse=True)
        tc_selected = [kw for kw, _ in tc_candidates[:MAX_KEYWORDS]]

        non_tc_candidates.sort(key=lambda x: x[1], reverse=True)
        remaining_budget = MAX_KEYWORDS - len(tc_selected)
        non_tc_selected = [kw for kw, _ in non_tc_candidates[: max(0, remaining_budget)]]

        final_keywords = tc_selected + non_tc_selected

        logger.info(
            f"[RuleKeywords] Generated {len(final_keywords)}/{len(candidates)} keywords "
            f"(tc={len(tc_selected)}, non_tc={len(non_tc_selected)}): "
            f"{final_keywords[:8]}..."
        )
        return final_keywords

    def _parse_evidence_column_value_bindings(self, evidence: str) -> List[Tuple[str, str]]:

        results: List[Tuple[str, str]] = []
        if not evidence:
            return results
        seen: Set[str] = set()

        def _try_add(col_expr: str, val: str) -> None:
            col_expr = col_expr.strip()
            val = val.strip()
            if not col_expr or not val:
                return
            dedup_key = f"{col_expr.lower()}={val.lower()}"
            if dedup_key in seen:
                return

            if "." in col_expr:
                canonical_t = self._canonical_table_name(col_expr.split(".")[0])
                if canonical_t and canonical_t in self.schema_lookup:
                    seen.add(dedup_key)
                    results.append((col_expr, val))
            else:
                col_lower = col_expr.lower()
                for t_name, t_obj in self.schema_lookup.items():
                    if not isinstance(t_obj, dict):
                        continue
                    for col in t_obj.get("columns", []):
                        if not isinstance(col, dict):
                            continue
                        cn = str(col.get("original_column_name") or col.get("col") or "").strip()
                        if cn.lower() == col_lower:
                            seen.add(dedup_key)
                            results.append((f"{t_name}.{cn}", val))
                            return
                    if len(results) >= 8:
                        return

        p1 = re.compile(
            r'(\w+(?:\.\w+)?)\s*=\s*[\'"]([^\'"]+)[\'"]',
            re.IGNORECASE,
        )
        for m in p1.finditer(evidence):
            _try_add(m.group(1), m.group(2))
            if len(results) >= 8:
                return results

        p2 = re.compile(
            r'`([^`]+)`\s*=\s*[\'"]([^\'"]+)[\'"]',
            re.IGNORECASE,
        )
        for m in p2.finditer(evidence):
            _try_add(m.group(1), m.group(2))
            if len(results) >= 8:
                return results

        p3 = re.compile(
            r"`([^`]+)`\s*=\s*(\d+(?:\.\d+)?)\b",
        )
        for m in p3.finditer(evidence):
            _try_add(m.group(1), m.group(2))
            if len(results) >= 8:
                return results

        p4 = re.compile(
            r"(?<![A-Za-z])(\w+(?:\.\w+)?)\s*=\s*(\d+(?:\.\d+)?)\b",
        )
        for m in p4.finditer(evidence):
            col_expr = m.group(1).strip()

            if col_expr.upper() in ("BETWEEN", "AND", "OR", "WHERE", "IN", "NOT", "LIKE", "HAVING"):
                continue
            _try_add(col_expr, m.group(2))
            if len(results) >= 8:
                return results

        return results

    def _rule_based_binding_confidence(
        self,
        literal: str,
        candidate_column: str,
        query: Dict[str, Any],
        top25: List[str],
    ) -> float:

        score = 0.0
        if not candidate_column or "." not in candidate_column:
            return 0.0

        table_raw, col_raw = candidate_column.split(".", 1)
        literal_lower = literal.lower().strip("'\"")
        col_lower = col_raw.lower()

        if literal_lower and literal_lower in col_lower:
            score += 0.35
        elif literal_lower:
            words = literal_lower.split()
            if any(w in col_lower for w in words if len(w) >= 2):
                score += 0.20

        top25_lower = {str(x).lower() for x in top25 if isinstance(x, str)}
        if candidate_column.lower() in top25_lower:
            score += 0.20

        evidence = str(query.get("evidence") or "").lower()
        if col_lower in evidence:
            score += 0.20

        table_name = self._canonical_table_name(table_raw)
        table_obj = self.schema_lookup.get(table_name)
        if isinstance(table_obj, dict):
            resolved = self._resolve_column_name(table_obj, col_raw)
            if resolved:
                for col in table_obj.get("columns", []):
                    if not isinstance(col, dict):
                        continue
                    cn = str(col.get("original_column_name") or col.get("col") or "").strip()
                    if cn == resolved:
                        samples = col.get("examples", [])
                        if isinstance(samples, list):
                            sample_strs = {str(s).lower().strip() for s in samples if s is not None}
                            if literal_lower in sample_strs:
                                score += 0.40
                        break

        if evidence:
            explicit_bindings = self._parse_evidence_column_value_bindings(evidence)
            for bound_col, bound_val in explicit_bindings:
                if bound_val.lower().strip("'\"") == literal_lower:
                    bound_col_lower = bound_col.lower()
                    cand_lower = candidate_column.lower()
                    if cand_lower == bound_col_lower or col_lower in bound_col_lower:
                        score += 0.30
                        break

        return min(1.0, score)

    def _rule_based_complexity(
        self, rewrite: Dict[str, Any], query: Dict[str, Any]
    ) -> Tuple[str, float]:

        score = 0.0

        q_lower = (query.get("question") or "").lower()
        complex_keywords = [
            "ratio",
            "percentage",
            "difference",
            "compare",
            "versus",
            "most",
            "least",
            "top",
            "bottom",
            "rank",
            "per capita",
            "average",
            "highest",
            "lowest",
            "more than",
            "how many",
        ]
        n_hits = sum(1 for kw in complex_keywords if kw in q_lower)
        if n_hits >= 3:
            score += 0.35
        elif n_hits >= 2:
            score += 0.25
        elif n_hits >= 1:
            score += 0.15

        ev_len = len(query.get("evidence") or "")
        if ev_len > 200:
            score += 0.20
        elif ev_len > 100:
            score += 0.10

        entities = rewrite.get("anchor_entities", [])
        if len(entities) >= 3:
            score += 0.20
        elif len(entities) >= 2:
            score += 0.10

        bindings = rewrite.get("literal_bindings", [])
        if len(bindings) >= 3:
            score += 0.15
        elif len(bindings) >= 2:
            score += 0.08

        trace_text = " ".join(rewrite.get("reasoning_trace", [])).lower()
        if any(kw in trace_text for kw in ["avg", "sum", "count", "max", "min"]):
            score += 0.10

        if score < 0.25:
            return "simple", round(score, 2)
        elif score < 0.50:
            return "medium", round(score, 2)
        else:
            return "complex", round(score, 2)

    def _is_anchor_entity_grounded(self, entity: str) -> bool:
        name = str(entity or "").strip()
        if not name:
            return True
        canonical = self._canonical_table_name(name)
        if canonical and canonical in self.schema_lookup:
            return True

        norm_name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower()
        canonical_norm = self._canonical_table_name(norm_name)
        return bool(canonical_norm and canonical_norm in self.schema_lookup)

    def _is_candidate_column_grounded(self, candidate_column: str) -> bool:
        token = str(candidate_column or "").strip()
        if not token:
            return True
        if "." not in token:
            return False
        table_raw, col_raw = token.split(".", 1)
        table_name = self._canonical_table_name(table_raw)
        table_obj = self.schema_lookup.get(table_name)
        if not isinstance(table_obj, dict):
            return False
        resolved = self._resolve_column_name(table_obj, col_raw)
        return bool(resolved)

    def _should_hard_reject_rewrite(self, rewrite: Dict[str, Any]) -> Tuple[bool, str]:
        if not isinstance(rewrite, dict):
            return False, ""

        anchors = (
            rewrite.get("anchor_entities", [])
            if isinstance(rewrite.get("anchor_entities"), list)
            else []
        )
        invalid_anchor_count = 0
        for ent in anchors:
            if isinstance(ent, str) and ent.strip() and (not self._is_anchor_entity_grounded(ent)):
                invalid_anchor_count += 1

        high_conf_invalid_bindings = 0
        bindings = (
            rewrite.get("literal_bindings", [])
            if isinstance(rewrite.get("literal_bindings"), list)
            else []
        )
        for b in bindings:
            if not isinstance(b, dict):
                continue
            try:
                conf = float(b.get("confidence", 0.0) or 0.0)
            except Exception:
                conf = 0.0

            if conf < 0.85:
                continue
            cand = str(b.get("candidate_column", "") or "").strip()
            if cand and (not self._is_candidate_column_grounded(cand)):
                high_conf_invalid_bindings += 1

        if invalid_anchor_count > 0 and high_conf_invalid_bindings > 0:
            return True, "structural_anchor_and_binding_mismatch"

        return False, ""

    def _apply_rewrite_hard_gate(
        self, original_query: Dict[str, Any], rewrite: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not self.rewrite_hard_gate_enabled or not isinstance(rewrite, dict):
            return rewrite
        reject, reason = self._should_hard_reject_rewrite(rewrite)
        if not reject:
            return rewrite

        logger.warning(
            f"Rewrite hard-gate triggered: {reason}. Falling back to original question/evidence."
        )
        time_constraints = (
            rewrite.get("normalized_time_constraints")
            if isinstance(rewrite.get("normalized_time_constraints"), dict)
            else {}
        )
        time_hint = str(rewrite.get("normalized_time_hint_text") or "")
        return {
            "original_question": original_query.get("question", ""),
            "intent": original_query.get("question", ""),
            "anchor_entities": [],
            "literal_bindings": [],
            "complexity_label": "medium",
            "complexity_score": 0.5,
            "complexity_confidence": 0.0,
            "complexity_rationale": f"hard_gate:{reason}",
            "reasoning_trace": [f"rewrite hard-gate fallback: {reason}"],
            "rewritten_question": original_query.get("question", ""),
            "keywords": [],
            "evidence": original_query.get("evidence", ""),
            "normalized_time_constraints": time_constraints,
            "normalized_time_hint_text": time_hint,
        }

    def _apply_rewrite_soft_fallback(
        self, original_query: Dict[str, Any], rewrite: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not self.rewrite_soft_fallback_enabled or not isinstance(rewrite, dict):
            return rewrite
        reject, reason = self._should_hard_reject_rewrite(rewrite)
        if not reject:
            rewrite["soft_fallback_applied"] = False
            rewrite["fallback_trigger_source"] = "none"
            return rewrite

        merged = dict(rewrite)
        original_q = str(original_query.get("question") or "").strip()
        rewritten_q = str(rewrite.get("rewritten_question") or "").strip()
        if rewritten_q and rewritten_q.lower() != original_q.lower():
            merged["rewritten_question"] = f"{original_q} {rewritten_q}".strip()
        else:
            merged["rewritten_question"] = original_q

        filtered_keywords: List[str] = []
        for k in rewrite.get("keywords", []) if isinstance(rewrite.get("keywords"), list) else []:
            if not isinstance(k, str) or not k.strip():
                continue
            k2 = k.strip().lower()
            if (
                k2 in original_q.lower()
                or k2 in str(original_query.get("evidence") or "").lower()
                or "." not in k2
            ):
                if k2 not in filtered_keywords:
                    filtered_keywords.append(k2)
        merged["keywords"] = filtered_keywords
        merged["soft_fallback_applied"] = True
        merged["fallback_trigger_source"] = "structural_guard"
        merged["complexity_confidence"] = min(
            1.0, float(merged.get("complexity_confidence", 0.5) or 0.5) * 0.7
        )
        merged["complexity_rationale"] = f"soft_fallback:{reason}"
        trace = merged.get("reasoning_trace", [])
        if not isinstance(trace, list):
            trace = []
        trace.append(f"rewrite soft-fallback applied: {reason}")
        merged["reasoning_trace"] = trace
        return merged

    def _apply_keyword_pollution_isolation(
        self, rewrite: Dict[str, Any], query: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not isinstance(rewrite, dict):
            return rewrite

        rewrite_threshold = self.evidence_literal_rewrite_threshold
        keywords = rewrite.get("keywords", [])
        if not isinstance(keywords, list):
            keywords = []
        top25 = query.get("retrieved_top25_columns", [])
        top25_l = (
            {str(x).lower() for x in top25 if isinstance(x, str)} if isinstance(top25, list) else set()
        )

        binding_columns_l: Set[str] = set()
        for b in rewrite.get("literal_bindings", []):
            if isinstance(b, dict):
                cand = str(b.get("candidate_column", "") or "").strip().lower()
                if cand and "." in cand:
                    binding_columns_l.add(cand)

        allowed: List[str] = []
        for k in keywords:
            if not isinstance(k, str) or not k.strip():
                continue
            token = k.strip()
            if "." not in token:
                if token not in allowed:
                    allowed.append(token)
                continue

            keep = False

            if token.lower() in binding_columns_l:
                keep = True
            if not keep and token.lower() in top25_l:
                keep = True
            if not keep:
                for b in rewrite.get("literal_bindings", []):
                    if not isinstance(b, dict):
                        continue
                    candidate = str(b.get("candidate_column", "")).strip()
                    conf = float(b.get("confidence", 0.0) or 0.0)
                    if candidate and token.lower() == candidate.lower() and conf >= rewrite_threshold:
                        keep = True
                        break
            if keep and token not in allowed:
                allowed.append(token)

        rewrite["keywords"] = allowed
        return rewrite

    def _enforce_rewrite_evidence_consistency(
        self, rewrite: Dict[str, Any], original_query: Dict[str, Any]
    ) -> Dict[str, Any]:

        if not isinstance(rewrite, dict):
            return rewrite

        signals = self._extract_evidence_signals(original_query)
        mapped_pairs = signals.get("mapped_pairs", [])
        if not mapped_pairs:
            return rewrite

        rewritten_question = str(
            rewrite.get("rewritten_question") or original_query.get("question") or ""
        )
        reasoning_trace = rewrite.get("reasoning_trace", [])
        if not isinstance(reasoning_trace, list):
            reasoning_trace = []
        keywords = rewrite.get("keywords", [])
        if not isinstance(keywords, list):
            keywords = []

        universe = self._get_schema_column_universe()
        if not universe:
            rewrite["reasoning_trace"] = reasoning_trace
            rewrite["keywords"] = keywords
            rewrite["rewritten_question"] = rewritten_question
            return rewrite

        evidence_bindings: List[Tuple[str, str, str, float]] = []
        trace_threshold = self.evidence_literal_trace_threshold
        rewrite_threshold = self.evidence_literal_rewrite_threshold

        for literal, phrase in mapped_pairs:
            scored_for_literal: List[Tuple[float, str, str]] = []
            for t_name, c_name in universe.keys():
                s = self._score_literal_column_binding(original_query, literal, phrase, t_name, c_name)
                feats = self._literal_binding_features(original_query, literal, phrase, t_name, c_name)

                if feats.get("sample_hit") or feats.get("phrase_overlap", 0) >= 2:
                    if s > 0:
                        scored_for_literal.append((s, t_name, c_name))
            if not scored_for_literal:
                continue
            scored_for_literal.sort(key=lambda x: x[0], reverse=True)
            top_score, top_table, top_col = scored_for_literal[0]
            if top_score >= trace_threshold:
                evidence_bindings.append((literal, top_table, top_col, top_score))
                rewrite.setdefault("literal_bindings", [])
                rewrite["literal_bindings"].append(
                    {
                        "literal": literal,
                        "candidate_column": f"{top_table}.{top_col}",
                        "confidence": round(float(top_score), 3),
                        "why": "evidence literal-column soft alignment",
                    }
                )

        if not evidence_bindings:
            rewrite["reasoning_trace"] = reasoning_trace
            rewrite["keywords"] = keywords
            rewrite["rewritten_question"] = rewritten_question
            return rewrite

        bind_notes = []
        for literal, t_name, c_name, score in evidence_bindings:
            bind_notes.append(f"'{literal}' -> {t_name}.{c_name} (alignment_score={score:.1f})")

            if score >= rewrite_threshold:
                if t_name not in keywords:
                    keywords.append(t_name)
                if c_name not in keywords:
                    keywords.append(c_name)
                tc = f"{t_name}.{c_name}"
                if tc not in keywords:
                    keywords.append(tc)

            if (
                score >= rewrite_threshold
                and literal
                and literal.lower() in rewritten_question.lower()
                and c_name.lower() not in rewritten_question.lower()
            ):
                rewritten_question = (
                    f"{rewritten_question.rstrip('.')} "
                    f"Use literal '{literal}' as a filter on {t_name}.{c_name}."
                )

        reasoning_trace.append("Evidence-column consistency validation: " + "; ".join(bind_notes))

        rewrite["rewritten_question"] = rewritten_question
        rewrite["reasoning_trace"] = reasoning_trace
        rewrite["keywords"] = self._dedupe_preserve_order(
            [k for k in keywords if isinstance(k, str) and k.strip()]
        )
        return rewrite

    def _dedupe_preserve_order(self, items: List[str]) -> List[str]:
        seen = set()
        result = []
        for item in items:
            if item and item not in seen:
                seen.add(item)
                result.append(item)
        return result

    def _extract_evidence_signals(self, query: Dict) -> Dict[str, Any]:
        evidence = (query.get("evidence") or "").strip()
        question = (query.get("question") or query.get("original_question") or "").strip()

        quoted_values = re.findall(r"'([^']+)'|\"([^\"]+)\"", evidence)
        values = [v.strip() for a, b in quoted_values for v in [a or b] if v and v.strip()]

        mapped_pairs: List[Tuple[str, str]] = []
        for m in re.finditer(
            r"'([^']+)'\s+represents\s+for\s+'([^']+)'", evidence, flags=re.IGNORECASE
        ):
            left = m.group(1).strip()
            right = m.group(2).strip()
            if left and right:
                mapped_pairs.append((left, right))

        alias_pairs: List[Tuple[str, str]] = []
        for m in re.finditer(
            r"([A-Za-z][A-Za-z0-9_]*)\s+contains\s+(?:the\s+data\s+of\s+)?([A-Za-z][A-Za-z0-9_ ]+)",
            evidence,
            flags=re.IGNORECASE,
        ):
            src = m.group(1).strip()
            dst = m.group(2).strip()
            if src and dst:
                alias_pairs.append((src, dst))

        phrases = [p.strip() for p in re.split(r"[;,.]", f"{question};{evidence}") if p.strip()]

        return {
            "evidence": evidence,
            "question": question,
            "values": values,
            "mapped_pairs": mapped_pairs,
            "alias_pairs": alias_pairs,
            "phrases": phrases,
        }

    def _get_schema_column_universe(self) -> Dict[Tuple[str, str], Dict[str, Any]]:

        if self._schema_column_universe_cache is not None:
            return self._schema_column_universe_cache

        universe: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if not isinstance(self.schema, list):
            return universe

        for table in self.schema:
            t_name = table.get("table_name")
            if not isinstance(t_name, str) or not t_name:
                continue
            for col in table.get("columns", []):
                if not isinstance(col, dict):
                    continue
                c_orig = col.get("original_column_name")
                c_disp = col.get("col")
                canonical = c_orig if isinstance(c_orig, str) and c_orig.strip() else c_disp
                if not isinstance(canonical, str) or not canonical.strip():
                    continue
                canonical = canonical.strip()
                key = (t_name, canonical)
                universe[key] = {
                    "table": t_name,
                    "column": canonical,
                    "display": c_disp if isinstance(c_disp, str) else canonical,
                    "type": str(col.get("type") or "").lower(),
                    "sample_values": col.get("sample_values", [])
                    if isinstance(col.get("sample_values", []), list)
                    else [],
                    "description": str(col.get("column_description") or ""),
                }

        self._schema_column_universe_cache = universe
        return universe

    def _tokenize_text(self, text: str) -> List[str]:
        if not isinstance(text, str):
            return []
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        stop = {
            "the",
            "and",
            "for",
            "with",
            "from",
            "into",
            "that",
            "this",
            "those",
            "these",
            "table",
            "column",
            "data",
            "value",
            "values",
            "type",
            "id",
            "name",
            "transaction",
            "account",
            "client",
            "district",
            "region",
        }
        return [t for t in tokens if len(t) >= 3 and t not in stop]

    def _literal_value_kind(self, literal: str) -> str:
        s = (literal or "").strip()
        if not s:
            return "unknown"
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return "number"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return "date"
        return "text"

    def _literal_binding_features(
        self, query: Dict, literal: str, phrase: str, table_name: str, column_name: str
    ) -> Dict[str, Any]:
        universe = self._get_schema_column_universe()
        key = (self._canonical_table_name(table_name), column_name)
        meta = universe.get(key)
        if not meta:
            return {"sample_hit": False, "phrase_overlap": 0, "token_overlap": 0}

        literal_l = (literal or "").strip().lower()
        phrase_l = (phrase or "").strip().lower()
        col_name = str(meta.get("column") or "")
        col_display = str(meta.get("display") or "")
        col_desc = str(meta.get("description") or "")
        combined_tokens = set(self._tokenize_text(f"{col_name} {col_display} {col_desc}".lower()))
        phrase_tokens = set(self._tokenize_text(phrase_l))

        sample_values = {
            str(v).strip().lower() for v in meta.get("sample_values", []) if str(v).strip()
        }
        sample_hit = bool(literal_l and literal_l in sample_values)
        token_overlap = len(phrase_tokens & combined_tokens)
        phrase_overlap = 2 if token_overlap >= 2 else (1 if token_overlap == 1 else 0)
        return {
            "sample_hit": sample_hit,
            "phrase_overlap": phrase_overlap,
            "token_overlap": token_overlap,
        }

    def _score_literal_column_binding(
        self, query: Dict, literal: str, phrase: str, table_name: str, column_name: str
    ) -> float:

        universe = self._get_schema_column_universe()
        key = (self._canonical_table_name(table_name), column_name)
        meta = universe.get(key)
        if not meta:
            return 0.0

        literal_l = (literal or "").strip().lower()
        phrase_l = (phrase or "").strip().lower()
        question_l = str(query.get("question") or query.get("original_question") or "").lower()
        evidence_l = str(query.get("evidence") or "").lower()
        top25 = query.get("retrieved_top25_columns", [])
        top25_l = (
            {str(x).lower() for x in top25 if isinstance(x, str)} if isinstance(top25, list) else set()
        )

        col_name = str(meta.get("column") or "")
        col_display = str(meta.get("display") or "")
        col_desc = str(meta.get("description") or "")
        col_type = str(meta.get("type") or "").lower()
        combined = f"{col_name} {col_display} {col_desc}".lower()
        combined_tokens = set(self._tokenize_text(combined))

        score = 0.0

        sample_values = {
            str(v).strip().lower() for v in meta.get("sample_values", []) if str(v).strip()
        }
        if literal_l and literal_l in sample_values:
            score += 6.0

        phrase_tokens = set(self._tokenize_text(phrase_l))
        if phrase_tokens:
            overlap = len(phrase_tokens & combined_tokens)
            if overlap > 0:
                score += min(4.0, overlap * 1.5)

        if phrase_l and phrase_l in (question_l + " " + evidence_l):
            token_hits = len(set(self._tokenize_text(phrase_l)) & combined_tokens)
            score += min(2.0, token_hits * 0.8)

        kind = self._literal_value_kind(literal_l)
        if kind == "text":
            if "text" in col_type or "char" in col_type:
                score += 1.0
            elif "int" in col_type or "real" in col_type or "num" in col_type:
                score -= 3.5
        elif kind == "number":
            if "int" in col_type or "real" in col_type or "num" in col_type:
                score += 1.0
            elif "text" in col_type or "char" in col_type:
                score -= 0.5

        tc = f"{self._canonical_table_name(table_name)}.{column_name}".lower()
        if tc in top25_l:
            score += 1.0

        return score

    def _score_evidence_column_alignment(self, query: Dict, table_name: str, column_name: str) -> float:
        universe = self._get_schema_column_universe()
        key = (self._canonical_table_name(table_name), column_name)
        meta = universe.get(key)
        if not meta:
            return 0.0

        signals = self._extract_evidence_signals(query)
        question_lower = signals["question"].lower()
        evidence_lower = signals["evidence"].lower()
        col_tokens = self._normalize_token(
            f"{meta.get('display', '')} {column_name} {meta.get('description', '')}"
        )
        score = 0.0

        sample_values = {
            str(v).strip().lower() for v in meta.get("sample_values", []) if str(v).strip()
        }
        for v in signals["values"]:
            if v.lower() in sample_values:
                score += 4.0

        for left, right in signals["mapped_pairs"]:
            score += min(
                5.0, self._score_literal_column_binding(query, left, right, table_name, column_name)
            )

        for src, dst in signals["alias_pairs"]:
            src_norm = self._normalize_token(src)
            dst_norm = self._normalize_token(dst)
            if src_norm and self._normalize_token(column_name) == src_norm:
                score += 3.0
            if dst_norm and dst_norm in col_tokens:
                score += 2.0

        if self._normalize_token(column_name) in self._normalize_token(question_lower):
            score += 1.0
        if self._normalize_token(column_name) in self._normalize_token(evidence_lower):
            score += 1.0

        return score

    def _match_domain_hint_trigger(
        self, trigger: Dict[str, Any], q_lower: str, evidence_lower: str
    ) -> bool:

        q_any = trigger.get("question_any")
        q_hit = (not q_any) or any(kw in q_lower for kw in q_any)

        e_any = trigger.get("evidence_any")
        e_hit = (not e_any) or any(kw in evidence_lower for kw in e_any)

        req = trigger.get("require_any_of")
        req_hit = True
        if isinstance(req, dict):
            pool = req.get("question_or_evidence", [])
            combined = f"{q_lower} {evidence_lower}"
            req_hit = any(kw in combined for kw in pool)

        checks = []
        if q_any:
            checks.append(q_hit)
        if e_any:
            checks.append(e_hit)
        if req:
            checks.append(req_hit)
        return all(checks) if checks else False

    def _apply_domain_specific_hints(
        self,
        query: Dict,
        q_lower: str,
        evidence_lower: str,
        add_hint_fn,
    ) -> None:

        db_id_lower = str(self.db_id or "").lower()
        rules = self._domain_hints_cache.get("rules", [])

        for rule in rules:
            if not isinstance(rule, dict):
                continue

            pattern = str(rule.get("db_id_pattern", "")).lower()
            if pattern and pattern != db_id_lower:
                continue

            for hint in rule.get("hints", []):
                if not isinstance(hint, dict):
                    continue
                trigger = hint.get("trigger", {})
                if not isinstance(trigger, dict):
                    continue
                if self._match_domain_hint_trigger(trigger, q_lower, evidence_lower):
                    table = hint.get("table", "")
                    for col in hint.get("columns", []):
                        add_hint_fn(table, col)

            anchor_table = self._extract_anchor_table(q_lower)
            if anchor_table:
                for ah in rule.get("anchor_table_hints", []):
                    if not isinstance(ah, dict):
                        continue
                    if ah.get("anchor_table", "").lower() == anchor_table.lower():
                        canonical = self._canonical_table_name(anchor_table) or anchor_table
                        for col in ah.get("columns", []):
                            add_hint_fn(canonical, col)

            rj = rule.get("region_join_hint")
            if isinstance(rj, dict):
                trig_q = rj.get("trigger_question_any", [])
                trig_e = rj.get("trigger_evidence_any", [])
                q_match = any(kw in q_lower for kw in trig_q) if trig_q else False
                e_match = any(kw in evidence_lower for kw in trig_e) if trig_e else False
                if q_match or e_match:
                    add_hint_fn(rj.get("table", ""), rj.get("column", ""))

    def _query_cache_key(self, query: Dict[str, Any]) -> Tuple[Any, ...]:
        q = str(query.get("question") or query.get("original_question") or "")
        e = str(query.get("evidence") or query.get("original_evidence") or "")
        rt = query.get("retrieved_top25_columns")
        rt_key = tuple(rt) if isinstance(rt, list) else tuple()
        db = str(self.db_id or "")
        return (db, q, e, rt_key)

    def _extract_required_schema_hints(self, query: Dict) -> Dict[str, List[str]]:
        key = self._query_cache_key(query)
        if self._required_hints_cache_key == key and isinstance(self._required_hints_cache, dict):
            return self._required_hints_cache

        required: Dict[str, List[str]] = {}
        evidence = (query.get("evidence") or "").strip()
        question = (query.get("question") or query.get("original_question") or "").strip()

        def add_hint(table_name: str, column_name: str):
            if not table_name or not column_name:
                return
            canonical_table = self._canonical_table_name(table_name)
            table_obj = self.schema_lookup.get(canonical_table)
            if not table_obj:
                return

            resolved_column = self._resolve_column_name(table_obj, column_name)
            if not resolved_column:
                return

            if canonical_table not in required:
                required[canonical_table] = []
            if resolved_column not in required[canonical_table]:
                required[canonical_table].append(resolved_column)

        quoted_values = re.findall(r"'([^']+)'|\"([^\"]+)\"", evidence)
        flat_values = [a or b for a, b in quoted_values if (a or b)]
        value_match_count = 0
        if isinstance(self.schema, list) and flat_values:
            for table in self.schema:
                t_name = table.get("table_name")
                if not t_name:
                    continue
                for col in table.get("columns", []):
                    sample_values = col.get("sample_values", [])
                    if not isinstance(sample_values, list):
                        continue
                    sample_values_norm = {
                        str(v).strip().lower() for v in sample_values if str(v).strip()
                    }
                    if not sample_values_norm:
                        continue
                    for raw_val in flat_values:
                        if raw_val.strip().lower() in sample_values_norm:
                            c_name = col.get("col")
                            c_orig = col.get("original_column_name")
                            if isinstance(c_name, str):
                                add_hint(t_name, c_name)
                                value_match_count += 1
                            if isinstance(c_orig, str):
                                add_hint(t_name, c_orig)
                                value_match_count += 1

        q_lower = question.lower()
        evidence_lower = evidence.lower()

        self._apply_domain_specific_hints(query, q_lower, evidence_lower, add_hint)

        top25_cols = query.get("retrieved_top25_columns", [])
        if isinstance(top25_cols, list) and flat_values and value_match_count == 0:
            anchor_table = self._extract_anchor_table(question)
            region_requested = "region" in q_lower or "region" in evidence_lower
            chosen_anchor = False

            candidates: List[Tuple[int, str, str]] = []
            for raw in top25_cols[:25]:
                if not isinstance(raw, str) or "." not in raw:
                    continue
                table_name, col_name = raw.split(".", 1)
                table_name = table_name.strip()
                col_name = col_name.strip()
                if not table_name or not col_name:
                    continue

                canonical_table = self._canonical_table_name(table_name)
                score = 0
                col_norm = col_name.lower()
                if (
                    anchor_table
                    and canonical_table
                    and (canonical_table.lower() == anchor_table.lower())
                ):
                    score += 3
                if col_norm in {"frequency", "a3"}:
                    score += 2
                if "region" in col_norm and "region" in q_lower:
                    score += 2
                candidates.append((score, canonical_table or table_name, col_name))

            candidates.sort(key=lambda x: x[0], reverse=True)
            for score, table_name, col_name in candidates:
                if score <= 0:
                    continue
                if anchor_table and table_name.lower() == anchor_table.lower() and not chosen_anchor:
                    add_hint(table_name, col_name)
                    chosen_anchor = True
                if (
                    region_requested
                    and table_name.lower() == "district"
                    and col_name.lower() in {"a3", "region"}
                ):
                    add_hint(table_name, col_name)

            self._required_hints_cache = required
            self._required_hints_cache_key = key
            return required

        self._required_hints_cache = required
        self._required_hints_cache_key = key
        return required

    def _extract_anchor_table(self, question: str) -> str:
        if not question:
            return ""
        q = question.lower().strip()
        m = re.search(r"how many\s+([a-z_]+)", q)
        if not m:
            m = re.search(r"number of\s+([a-z_]+)", q)
        if not m:
            return ""
        token = m.group(1)
        if token.endswith("s") and len(token) > 1:
            token = token[:-1]
        return token

    def _normalize_name_key(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        return re.sub(r"[^a-z0-9]", "", text.lower())

    def _get_name_embedding(self, text: str) -> Optional[List[float]]:
        key = str(text or "").strip().lower()
        if not key:
            return None
        cached = self._name_embedding_cache.get(key)
        if isinstance(cached, list) and cached:
            return cached
        try:
            emb = self._parallel_get_embeddings([key])[key]
            if isinstance(emb, list) and emb:
                self._name_embedding_cache[key] = emb
                return emb
        except Exception as e:
            logger.warning(f"Name embedding failed for '{text}': {e}")
        return None

    def _semantic_match_table_name(self, raw_name: str) -> str:
        if not self.semantic_schema_match_enabled:
            return ""
        query_key = str(raw_name or "").strip()
        if not query_key:
            return ""
        cache_key = (str(self.db_id or ""), query_key.lower())
        if cache_key in self._semantic_table_cache:
            return self._semantic_table_cache[cache_key]

        emb = self._get_name_embedding(query_key)
        if not isinstance(emb, list) or not emb:
            self._semantic_table_cache[cache_key] = ""
            return ""

        best_name = ""
        top_scores: List[float] = []
        try:
            with self.driver.session(database=self.neo4j_database) as session:
                if self.db_id and self.use_db_id_filter:
                    res = session.run(
                        """
                        CALL db.index.vector.queryNodes('table_embedding', $k, $emb)
                        YIELD node AS n, score
                        WHERE n.db_id = $db_id
                        RETURN n.name as name, score
                        """,
                        k=5,
                        emb=emb,
                        db_id=self.db_id,
                    )
                else:
                    res = session.run(
                        """
                        CALL db.index.vector.queryNodes('table_embedding', $k, $emb)
                        YIELD node AS n, score
                        RETURN n.name as name, score
                        """,
                        k=5,
                        emb=emb,
                    )
                rows = list(res)
        except Exception as e:
            logger.warning(f"Semantic table match failed for '{raw_name}': {e}")
            rows = []

        if rows:
            rows_sorted = sorted(rows, key=lambda r: float(r.get("score") or 0.0), reverse=True)
            top_scores = [float(r.get("score") or 0.0) for r in rows_sorted[:2]]
            top = rows_sorted[0]
            top_name = str(top.get("name") or "").strip()
            top_score = float(top.get("score") or 0.0)
            second_score = top_scores[1] if len(top_scores) > 1 else -1.0
            margin = top_score - second_score
            if (
                top_name
                and top_score >= self.semantic_table_match_min_score
                and margin >= self.semantic_table_match_min_margin
            ):
                best_name = self._canonical_table_name(top_name)

        self._semantic_table_cache[cache_key] = best_name or ""
        return best_name or ""

    def _semantic_match_column_name(self, table_name: str, raw_col: str) -> str:
        if not self.semantic_schema_match_enabled:
            return ""
        canonical_t = self._canonical_table_name(table_name)
        if not canonical_t:
            return ""
        query_key = str(raw_col or "").strip()
        if not query_key:
            return ""
        cache_key = (str(self.db_id or ""), canonical_t.lower(), query_key.lower())
        if cache_key in self._semantic_column_cache:
            return self._semantic_column_cache[cache_key]

        emb = self._get_name_embedding(query_key)
        if not isinstance(emb, list) or not emb:
            self._semantic_column_cache[cache_key] = ""
            return ""

        rows: List[Any] = []
        try:
            with self.driver.session(database=self.neo4j_database) as session:
                if self.db_id and self.use_db_id_filter:
                    res = session.run(
                        """
                        CALL db.index.vector.queryNodes('column_embedding', $k, $emb)
                        YIELD node AS n, score
                        MATCH (t:Table {db_id: $db_id})-[:CONTAINS_COLUMN]->(n)
                        WHERE n.table_name = $table_name
                        RETURN n.name as name, n.original_name as original_name, score
                        """,
                        k=8,
                        emb=emb,
                        db_id=self.db_id,
                        table_name=canonical_t,
                    )
                else:
                    res = session.run(
                        """
                        CALL db.index.vector.queryNodes('column_embedding', $k, $emb)
                        YIELD node AS n, score
                        WHERE n.table_name = $table_name
                        RETURN n.name as name, n.original_name as original_name, score
                        """,
                        k=8,
                        emb=emb,
                        table_name=canonical_t,
                    )
                rows = list(res)
        except Exception as e:
            logger.warning(f"Semantic column match failed for '{table_name}.{raw_col}': {e}")

        resolved = ""
        if rows:
            rows_sorted = sorted(rows, key=lambda r: float(r.get("score") or 0.0), reverse=True)
            top = rows_sorted[0]
            top_score = float(top.get("score") or 0.0)
            second_score = float(rows_sorted[1].get("score") or 0.0) if len(rows_sorted) > 1 else -1.0
            margin = top_score - second_score
            if (
                top_score >= self.semantic_column_match_min_score
                and margin >= self.semantic_column_match_min_margin
            ):
                resolved = str(top.get("original_name") or top.get("name") or "").strip()

        self._semantic_column_cache[cache_key] = resolved
        return resolved

    def _normalize_time_constraints(self, query: Dict[str, Any]) -> Dict[str, Any]:
        question = str(query.get("question") or query.get("original_question") or "")
        evidence = str(query.get("evidence") or query.get("original_evidence") or "")
        text = f"{question} {evidence}"
        out: Dict[str, Any] = {}

        m_ym = re.findall(r"\b(\d{6})\b", text)
        if m_ym:
            out["year_month_tokens"] = sorted(set(m_ym))[:10]

        m_date_dash = re.findall(r"\b(\d{4}-\d{1,2}-\d{1,2})\b", text)
        m_date_slash = re.findall(r"\b(\d{4}/\d{1,2}/\d{1,2})\b", text)
        date_tokens = []
        for d in m_date_dash + m_date_slash:
            parts = re.split(r"[-/]", d)
            if len(parts) == 3:
                y, mm, dd = parts
                try:
                    date_tokens.append(f"{int(y):04d}-{int(mm):02d}-{int(dd):02d}")
                except Exception:
                    continue
        if date_tokens:
            out["date_tokens"] = sorted(set(date_tokens))[:10]

        years = re.findall(r"\b(19\d{2}|20\d{2})\b", text)
        if years:
            out["years"] = sorted(set(years))[:10]

        time_points = re.findall(r"\b([0-2]?\d:[0-5]\d(?::[0-5]\d)?)\b", text)
        if time_points:
            norm_t = []
            for t in time_points:
                parts = t.split(":")
                if len(parts) == 2:
                    h, m = parts
                    s = "00"
                else:
                    h, m, s = parts
                try:
                    norm_t.append(f"{int(h):02d}:{int(m):02d}:{int(s):02d}")
                except Exception:
                    continue
            out["time_points"] = sorted(set(norm_t))[:10]

        if out.get("time_points") and len(out["time_points"]) >= 2:
            out["time_range"] = [out["time_points"][0], out["time_points"][1]]

        date_cols: List[str] = []
        time_cols: List[str] = []
        if isinstance(self.schema, list):
            for t in self.schema:
                t_name = str(t.get("table_name") or "").strip()
                if not t_name:
                    continue
                for c in t.get("columns", []):
                    if not isinstance(c, dict):
                        continue
                    c_name = str(c.get("original_column_name") or c.get("col") or "").strip()
                    if not c_name:
                        continue
                    c_type = str(c.get("type") or "").lower()
                    lc = c_name.lower()
                    pair = f"{t_name}.{c_name}"
                    if ("date" in lc) or ("date" in c_type):
                        date_cols.append(pair)
                    if ("time" in lc) or ("time" in c_type):
                        time_cols.append(pair)
        if date_cols:
            out["candidate_date_columns"] = sorted(set(date_cols))[:25]
        if time_cols:
            out["candidate_time_columns"] = sorted(set(time_cols))[:25]

        return out

    def _build_time_hint_text(self, constraints: Dict[str, Any]) -> str:
        if not isinstance(constraints, dict) or not constraints:
            return ""
        parts: List[str] = ["[Normalized Time Hints]"]
        for k in [
            "years",
            "year_month_tokens",
            "date_tokens",
            "time_points",
            "time_range",
            "candidate_date_columns",
            "candidate_time_columns",
        ]:
            v = constraints.get(k)
            if isinstance(v, list) and v:
                parts.append(f"- {k}: {v}")
        return "\n".join(parts)

    def _compose_evidence_with_time_hint(self, evidence: Any, time_hint_text: str) -> str:
        base = str(evidence or "")
        if not time_hint_text:
            return base
        return f"{time_hint_text}\n{base}".strip()

    def _is_table_explicitly_mentioned(self, text: str, variants: List[str]) -> bool:
        raw = str(text or "").strip().lower()
        if not raw or not variants:
            return False
        compact_raw = re.sub(r"[^a-z0-9]", "", raw)
        for v in variants:
            vv = str(v or "").strip().lower()
            if not vv:
                continue

            if re.search(rf"(?<![a-z0-9]){re.escape(vv)}(?![a-z0-9])", raw):
                return True

            compact_v = re.sub(r"[^a-z0-9]", "", vv)
            if len(compact_v) >= 5 and compact_v in compact_raw:
                return True
        return False

    def _build_rewrite_schema_context_text(
        self, query: Dict[str, Any], normalized_time_hint_text: str = ""
    ) -> str:

        if not isinstance(self.schema, list) or not self.schema:
            query["retrieved_top25_columns"] = []
            return "(not provided)"

        question = str(query.get("question") or "").strip()
        evidence = self._compose_evidence_with_time_hint(
            query.get("evidence", ""), normalized_time_hint_text
        )
        retrieval_text = f"{question}\n{evidence}".strip()
        if not retrieval_text:
            query["retrieved_top25_columns"] = []
            return "(not provided)"

        emb_map = self._parallel_get_embeddings([retrieval_text])
        emb = emb_map.get(retrieval_text) if isinstance(emb_map, dict) else None
        if not isinstance(emb, list) or not emb:
            query["retrieved_top25_columns"] = []
            return "(not provided)"

        table_scores: Dict[str, float] = {}

        column_candidates: List[Tuple[float, str, str]] = []

        with self.driver.session(database=self.neo4j_database) as session:
            if self.db_id and self.use_db_id_filter:
                table_res = session.run(
                    """
                    CALL db.index.vector.queryNodes('table_embedding', $k, $emb)
                    YIELD node AS n, score
                    WHERE score >= $thresh AND n.db_id = $db_id
                    RETURN n.name as name, n.original_name as original_name, score
                    ORDER BY score DESC
                    LIMIT $k
                    """,
                    k=self.rewrite_schema_topk,
                    emb=emb,
                    thresh=self.rewrite_schema_min_score,
                    db_id=self.db_id,
                )
            else:
                table_res = session.run(
                    """
                    CALL db.index.vector.queryNodes('table_embedding', $k, $emb)
                    YIELD node AS n, score
                    WHERE score >= $thresh
                    RETURN n.name as name, n.original_name as original_name, score
                    ORDER BY score DESC
                    LIMIT $k
                    """,
                    k=self.rewrite_schema_topk,
                    emb=emb,
                    thresh=self.rewrite_schema_min_score,
                )

            for r in table_res:
                score = float(r.get("score") or 0.0)
                raw_name = str(r.get("name") or "").strip()
                raw_orig = str(r.get("original_name") or "").strip()

                canonical = ""
                if raw_name:
                    canonical = self._canonical_table_name(raw_name)
                if (not canonical) and raw_orig:
                    canonical = self._canonical_table_name(raw_orig)
                if not canonical:
                    continue
                if canonical not in self.schema_lookup:
                    continue

                prev = table_scores.get(canonical)
                if prev is None or score > prev:
                    table_scores[canonical] = score

            col_k = self.rewrite_column_topk
            col_thresh = 0.0
            if self.db_id and self.use_db_id_filter:
                col_res = session.run(
                    """
                    CALL db.index.vector.queryNodes('column_embedding', $k, $emb)
                    YIELD node AS n, score
                    MATCH (t:Table {db_id: $db_id})-[:CONTAINS_COLUMN]->(n)
                    RETURN n.name as col_name, n.table_name as table_name,
                           t.original_name as table_original_name, score
                    ORDER BY score DESC
                    LIMIT $k
                    """,
                    k=col_k,
                    emb=emb,
                    thresh=col_thresh,
                    db_id=self.db_id,
                )
            else:
                col_res = session.run(
                    """
                    CALL db.index.vector.queryNodes('column_embedding', $k, $emb)
                    YIELD node AS n, score
                    MATCH (t:Table)-[:CONTAINS_COLUMN]->(n)
                    RETURN n.name as col_name, n.table_name as table_name,
                           t.original_name as table_original_name, score
                    ORDER BY score DESC
                    LIMIT $k
                    """,
                    k=col_k,
                    emb=emb,
                    thresh=col_thresh,
                )

            seen_col_keys: set = set()
            for r in col_res:
                score = float(r.get("score") or 0.0)
                raw_col = str(r.get("col_name") or "").strip()
                raw_table = str(r.get("table_name") or "").strip()
                raw_table_orig = str(r.get("table_original_name") or "").strip()
                if not raw_col or not raw_table:
                    continue

                canonical_t = self._canonical_table_name(raw_table)
                if not canonical_t and raw_table_orig:
                    canonical_t = self._canonical_table_name(raw_table_orig)
                if not canonical_t or canonical_t not in self.schema_lookup:
                    continue

                dedup_key = f"{canonical_t}.{raw_col.lower()}"
                if dedup_key in seen_col_keys:
                    continue
                seen_col_keys.add(dedup_key)
                column_candidates.append((score, canonical_t, raw_col))

        column_candidates.sort(key=lambda x: x[0], reverse=True)
        top25_list = [f"{t}.{c}" for _, t, c in column_candidates[:25]]
        query["retrieved_top25_columns"] = top25_list
        logger.info(
            f"[RewriteSchema] Column retrieval: {len(column_candidates)} candidates, "
            f"top25 written to query: {top25_list[:5]}..."
        )

        evidence_raw = str(query.get("evidence") or "")
        mentioned_in_evidence: Set[str] = set()
        mentioned_in_question: Set[str] = set()
        if self.rewrite_schema_mention_boost_enabled and (question or evidence_raw):
            for canonical_t, table_obj in self.schema_lookup.items():
                if not isinstance(table_obj, dict):
                    continue
                variants = [
                    str(canonical_t or "").strip(),
                    str(table_obj.get("table_name") or "").strip(),
                    str(table_obj.get("original_table_name") or "").strip(),
                ]
                variants = [v for v in variants if v]
                if not variants:
                    continue

                if self._is_table_explicitly_mentioned(evidence_raw, variants):
                    prev = table_scores.get(canonical_t, 0.0)
                    table_scores[canonical_t] = min(
                        self.rewrite_schema_mention_score_cap,
                        prev + self.rewrite_schema_mention_boost_evidence,
                    )
                    mentioned_in_evidence.add(canonical_t)
                elif self._is_table_explicitly_mentioned(question, variants):
                    prev = table_scores.get(canonical_t, 0.0)
                    table_scores[canonical_t] = min(
                        self.rewrite_schema_mention_score_cap,
                        prev + self.rewrite_schema_mention_boost_question,
                    )
                    mentioned_in_question.add(canonical_t)

        selected_tables = [
            t
            for t, _ in sorted(table_scores.items(), key=lambda x: x[1], reverse=True)[
                : self.rewrite_schema_topk
            ]
        ]

        high_conf_cols = [
            (s, t, c) for s, t, c in column_candidates if s >= self.rewrite_column_min_score
        ][: self.rewrite_column_max_for_llm]
        for _, tbl, _ in high_conf_cols:
            if tbl not in selected_tables:
                selected_tables.append(tbl)

        if not selected_tables:
            return "(not provided)"

        logger.info(
            f"[RewriteSchema] Selected tables for LLM context: {selected_tables} "
            f"(from table_emb: {list(table_scores.keys())}, "
            f"high-conf cols: {[(t, c) for _, t, c in high_conf_cols]}, "
            f"mentioned_evidence: {sorted(list(mentioned_in_evidence))}, "
            f"mentioned_question: {sorted(list(mentioned_in_question))})"
        )

        model_name = os.getenv("OPENAI_API_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct").lower()
        use_compact = os.getenv("REWRITE_SCHEMA_COMPACT", "").lower() in ("1", "true", "yes")

        if not use_compact:
            for tag in ("7b", "1.5b", "3b", "0.5b", "1b", "tiny", "mini", "small"):
                if tag in model_name:
                    use_compact = True
                    break

        if use_compact:
            return self._format_compact_schema_context_for_rewrite(
                selected_tables,
                column_candidates=column_candidates,
                high_conf_cols=high_conf_cols,
            )
        return self._format_schema_context_for_rewrite(selected_tables)

    def _format_schema_context_for_rewrite(self, table_names: List[str]) -> str:
        if not table_names:
            return "(not provided)"

        type_alias = {
            "integer": "INTEGER",
            "int": "INTEGER",
            "real": "REAL",
            "float": "REAL",
            "double": "REAL",
            "text": "TEXT",
            "string": "TEXT",
            "date": "DATE",
            "datetime": "DATETIME",
            "boolean": "BOOLEAN",
            "bool": "BOOLEAN",
        }

        db_id = str(self.db_id or "")
        all_fk_lines: List[str] = []
        schema_desc: List[str] = []

        seen_tables: Set[str] = set()
        for table_name in table_names:
            canonical_t = self._canonical_table_name(table_name)
            table_obj = self.schema_lookup.get(canonical_t)
            if not isinstance(table_obj, dict):
                continue

            real_table_name = table_obj.get("original_table_name", table_obj.get("table_name", ""))
            if not isinstance(real_table_name, str) or not real_table_name:
                continue

            table_key = str(table_obj.get("table_name") or real_table_name)
            if table_key in seen_tables:
                continue
            seen_tables.add(table_key)

            db_id = db_id or str(table_obj.get("db_id") or "")
            columns = (
                table_obj.get("columns", []) if isinstance(table_obj.get("columns", []), list) else []
            )
            primary_keys = set(
                table_obj.get("primary_keys", [])
                if isinstance(table_obj.get("primary_keys", []), list)
                else []
            )
            foreign_keys = (
                table_obj.get("foreign_keys", [])
                if isinstance(table_obj.get("foreign_keys", []), list)
                else []
            )

            fk_by_column: Dict[str, Tuple[str, str]] = {}
            for fk in foreign_keys:
                if not isinstance(fk, dict):
                    continue
                src_col = fk.get("column", "")
                ref_table = fk.get("referenced_table", "")
                ref_col = fk.get("referenced_column", "")
                if src_col and ref_table and ref_col:
                    fk_by_column[src_col] = (ref_table, ref_col)
                    all_fk_lines.append(f"{real_table_name}.{src_col}={ref_table}.{ref_col}")

            schema_desc.append(f"# Table: {real_table_name}")
            schema_desc.append("[")
            for col in columns:
                if not isinstance(col, dict):
                    continue
                col_name = (
                    col.get("original_column_name") or col.get("col") or col.get("column_name", "")
                )
                if not isinstance(col_name, str) or not col_name:
                    continue
                col_type_raw = str(col.get("type", "")).strip().lower()
                col_type = type_alias.get(col_type_raw, str(col.get("type", "")).upper())
                original_col_name = str(col.get("original_column_name", "") or "")
                col_desc = str(col.get("description", "") or "")
                value_desc = str(col.get("value_description", "") or "")
                examples = col.get("examples", [])

                col_parts = [f"{col_name}:{col_type}"]
                if col_name in primary_keys:
                    col_parts.append("Primary Key")

                desc_parts: List[str] = []
                if col_desc and col_desc != original_col_name:
                    desc_parts.append(col_desc)
                if value_desc:
                    desc_parts.append(value_desc)
                if desc_parts:
                    col_parts.append("; ".join(desc_parts))

                if col_name in fk_by_column:
                    ref_table, ref_col = fk_by_column[col_name]
                    col_parts.append(f"Maps to {ref_table}({ref_col})")
                if isinstance(examples, list) and examples:
                    col_parts.append(f"Examples: {json.dumps(examples, ensure_ascii=False)}")

                schema_desc.append(f"({', '.join(col_parts)}),")
            schema_desc.append("]")
            schema_desc.append("")

        if not schema_desc:
            return "(not provided)"

        schema_text_parts = [
            f"[DB_ID] {db_id}",
            "[Schema]",
            "\n".join(schema_desc).rstrip(),
        ]
        if all_fk_lines:
            schema_text_parts.append("[Foreign keys]")
            schema_text_parts.extend(all_fk_lines)

        return "\n".join(part for part in schema_text_parts if part)

    def _format_compact_schema_context_for_rewrite(
        self,
        table_names: List[str],
        column_candidates: Optional[List[Tuple[float, str, str]]] = None,
        high_conf_cols: Optional[List[Tuple[float, str, str]]] = None,
    ) -> str:

        if not table_names:
            return "(not provided)"

        MAX_COLS_PER_TABLE = 20
        MAX_DESC_LEN = 60
        MAX_COL_DESC_LEN = 50

        MAX_TOTAL_CHARS = int(os.getenv("REWRITE_SCHEMA_MAX_CHARS", "12000"))

        table_highlight_cols: Dict[str, Dict[str, float]] = {}
        if high_conf_cols:
            for score, tbl, col in high_conf_cols:
                canonical_t = self._canonical_table_name(tbl)
                table_highlight_cols.setdefault(canonical_t, {})[col] = score

        table_candidate_cols: Dict[str, Set[str]] = {}
        if column_candidates:
            for _score, tbl, col in column_candidates:
                canonical_t = self._canonical_table_name(tbl)
                table_candidate_cols.setdefault(canonical_t, set()).add(col)

        db_id = str(self.db_id or "")
        all_fk_lines: List[str] = []
        schema_desc: List[str] = []

        seen_tables: Set[str] = set()
        for table_name in table_names:
            canonical_t = self._canonical_table_name(table_name)
            table_obj = self.schema_lookup.get(canonical_t)
            if not isinstance(table_obj, dict):
                continue

            real_table_name = table_obj.get("original_table_name", table_obj.get("table_name", ""))
            if not isinstance(real_table_name, str) or not real_table_name:
                continue

            table_key = str(table_obj.get("table_name") or real_table_name)
            if table_key in seen_tables:
                continue
            seen_tables.add(table_key)

            db_id = db_id or str(table_obj.get("db_id") or "")
            columns = table_obj.get("columns", [])
            if not isinstance(columns, list):
                columns = []
            primary_keys = set(table_obj.get("primary_keys", []) or [])
            foreign_keys = table_obj.get("foreign_keys", []) or []

            fk_by_column: Dict[str, Tuple[str, str]] = {}
            for fk in foreign_keys:
                if not isinstance(fk, dict):
                    continue
                src_col = fk.get("column", "")
                ref_table = fk.get("referenced_table", "")
                ref_col = fk.get("referenced_column", "")
                if src_col and ref_table and ref_col:
                    fk_by_column[src_col] = (ref_table, ref_col)
                    all_fk_lines.append(f"{real_table_name}.{src_col} -> {ref_table}.{ref_col}")

            highlight = table_highlight_cols.get(canonical_t, {})
            candidates = table_candidate_cols.get(canonical_t, set())

            col_desc_map: Dict[str, str] = {}
            for col in columns:
                if not isinstance(col, dict):
                    continue
                col_name = (
                    col.get("original_column_name") or col.get("col") or col.get("column_name", "")
                )
                if not isinstance(col_name, str) or not col_name:
                    continue
                desc = str(col.get("description", "") or "").strip()
                if desc and desc != col_name:
                    col_desc_map[col_name] = desc[:MAX_COL_DESC_LEN]

            selected_cols: List[str] = []
            seen_col_names: Set[str] = set()

            for col_name, _score in sorted(highlight.items(), key=lambda x: -x[1]):
                if col_name not in seen_col_names:
                    selected_cols.append(col_name)
                    seen_col_names.add(col_name)

            for col_name in sorted(candidates):
                if col_name not in seen_col_names:
                    selected_cols.append(col_name)
                    seen_col_names.add(col_name)

            for col in columns:
                if not isinstance(col, dict):
                    continue
                col_name = (
                    col.get("original_column_name") or col.get("col") or col.get("column_name", "")
                )
                if col_name in primary_keys or col_name in fk_by_column:
                    if col_name not in seen_col_names:
                        selected_cols.append(col_name)
                        seen_col_names.add(col_name)

            selected_cols = selected_cols[:MAX_COLS_PER_TABLE]

            col_entries: List[str] = []
            for col_name in selected_cols:
                parts = [col_name]
                if col_name in primary_keys:
                    parts.append("PK")
                if col_name in fk_by_column:
                    ref_t, ref_c = fk_by_column[col_name]
                    parts.append(f"-> {ref_t}.{ref_c}")
                if col_name in highlight:
                    parts.append("★")
                    desc = col_desc_map.get(col_name, "")
                    if desc:
                        parts.append(desc)
                col_entries.append(" ".join(parts))

            table_header = f"Table: {real_table_name}"
            tbl_desc = str(table_obj.get("description", "") or "").strip()
            if tbl_desc:
                table_header += f" ({tbl_desc[:MAX_DESC_LEN]})"

            schema_desc.append(table_header)
            if col_entries:
                schema_desc.append("Columns: " + ", ".join(col_entries))
            schema_desc.append("")

        if not schema_desc:
            return "(not provided)"

        parts = [f"[DB_ID] {db_id}", "[Schema]"]
        parts.extend(line for line in schema_desc if line)
        if all_fk_lines:
            parts.append("[Foreign keys]")
            parts.extend(all_fk_lines)

        result = "\n".join(parts)

        if len(result) > MAX_TOTAL_CHARS:
            truncated_parts = [f"[DB_ID] {db_id}", "[Schema]"]
            char_budget = MAX_TOTAL_CHARS - len(f"[DB_ID] {db_id}\n[Schema]\n")
            for line in schema_desc:
                if not line:
                    continue
                if char_budget <= 0:
                    break
                line_len = len(line) + 1
                if char_budget >= line_len:
                    truncated_parts.append(line)
                    char_budget -= line_len
                else:
                    truncated_parts.append(line[:char_budget])
                    char_budget = 0
            if all_fk_lines and char_budget > 50:
                truncated_parts.append("[Foreign keys]")
                for fk_line in all_fk_lines:
                    if char_budget <= 0:
                        break
                    fk_len = len(fk_line) + 1
                    if char_budget >= fk_len:
                        truncated_parts.append(fk_line)
                        char_budget -= fk_len
            result = "\n".join(truncated_parts)
            logger.info(
                f"[RewriteSchema] Compact context truncated to {len(result)} chars (~{len(result) // 4} tokens)"
            )

        return result

    def _canonical_table_name(self, table_name: str) -> str:
        if not table_name:
            return ""
        key = table_name.strip()

        table_obj = self.schema_lookup.get(key)
        if table_obj:
            return table_obj.get("table_name", key)

        table_obj = self._lower_key_index.get(key.lower())
        if table_obj:
            return table_obj.get("table_name", key)

        key_norm = self._normalize_name_key(key)
        if key_norm and key_norm in self._norm_table_lookup:
            return self._norm_table_lookup[key_norm]

        semantic = self._semantic_match_table_name(key)
        if semantic:
            return semantic
        return key

    def _normalize_token(self, token: str) -> str:
        if not isinstance(token, str):
            return ""
        return re.sub(r"[^a-z0-9]", "", token.lower())

    def _resolve_column_name(self, table_obj: Dict[str, Any], input_col: str) -> str:
        if not table_obj or not isinstance(input_col, str):
            return ""

        columns = table_obj.get("columns", [])
        if not isinstance(columns, list):
            return ""

        raw = input_col.strip()
        raw_lower = raw.lower()
        raw_norm = self._normalize_token(raw)

        canonical_by_lower: Dict[str, str] = {}
        canonical_by_norm: Dict[str, str] = {}
        for col_obj in columns:
            c_clean = col_obj.get("col")
            c_orig = col_obj.get("original_column_name")
            canonical = c_orig if isinstance(c_orig, str) and c_orig.strip() else c_clean
            if not isinstance(canonical, str) or not canonical.strip():
                continue
            canonical = canonical.strip()
            for variant in [c_clean, c_orig, canonical]:
                if isinstance(variant, str) and variant.strip():
                    canonical_by_lower[variant.lower()] = canonical
                    canonical_by_norm[self._normalize_token(variant)] = canonical

        if raw_lower in canonical_by_lower:
            return canonical_by_lower[raw_lower]
        if raw_norm in canonical_by_norm:
            return canonical_by_norm[raw_norm]

        alias_map = {
            "average_salary": ["a11"],
            "avg_salary": ["a11"],
            "salary": ["a11"],
            "location_of_branch": ["district_id"],
            "branch_location": ["district_id"],
        }
        for alias_key, candidates in alias_map.items():
            if raw_norm == self._normalize_token(alias_key):
                for candidate in candidates:
                    c_lower = candidate.lower()
                    c_norm = self._normalize_token(candidate)
                    if c_lower in canonical_by_lower:
                        return canonical_by_lower[c_lower]
                    if c_norm in canonical_by_norm:
                        return canonical_by_norm[c_norm]

        table_name = str(table_obj.get("table_name") or "").strip()
        semantic = self._semantic_match_column_name(table_name, raw)
        if semantic:
            sem_lower = semantic.lower()
            sem_norm = self._normalize_token(semantic)
            if sem_lower in canonical_by_lower:
                return canonical_by_lower[sem_lower]
            if sem_norm in canonical_by_norm:
                return canonical_by_norm[sem_norm]

        return ""

    def _table_has_query_relevance(self, table_name: str, q_text_lower: str) -> bool:

        if not q_text_lower or not table_name:
            return True

        t_norm = re.sub(r"([A-Z])", r"_\1", table_name).lower()
        t_parts = [p for p in re.split(r"[_\s]+", t_norm) if len(p) >= 3]
        for part in t_parts:
            if part in q_text_lower:
                return True

        table_obj = self.schema_lookup.get(table_name) or self._lower_key_index.get(
            table_name.lower() if isinstance(table_name, str) else ""
        )
        if isinstance(table_obj, dict):
            for col_info in table_obj.get("columns", []):
                col_name = str(
                    col_info.get("column_name") or col_info.get("original_column_name") or ""
                )
                if not col_name:
                    continue
                c_norm = re.sub(r"([A-Z])", r"_\1", col_name).lower()
                c_parts = [p for p in re.split(r"[_\s]+", c_norm) if len(p) >= 4]
                for part in c_parts:
                    if part in q_text_lower:
                        return True

        return False

    def _get_join_key_columns(self, table_name: str) -> List[str]:
        cols: List[str] = []
        table_obj = self.schema_lookup.get(table_name)
        if not table_obj:
            return cols

        for pk in table_obj.get("primary_keys", []):
            if isinstance(pk, str) and pk not in cols:
                cols.append(pk)

        for fk in table_obj.get("foreign_keys", []):
            c = fk.get("column")
            if isinstance(c, str) and c not in cols:
                cols.append(c)

        return cols

    def _build_map_from_nodes(self, nodes: Dict[str, NodeItem], include_scores: bool = False) -> Any:

        if not self.schema:
            return self._build_simple_map(nodes, include_scores=include_scores)

        schema_map = {}
        for table in self.schema:
            t_name = table.get("table_name")
            t_orig = table.get("original_table_name")
            if t_name:
                schema_map[t_name] = table
            if t_orig:
                schema_map[t_orig] = table

        selected_tables = set()
        selected_columns = {}
        selected_column_meta = {}

        for node in nodes.values():
            if not node.is_table:
                continue
            table_key = None
            for name in [node.name, node.original_name]:
                if name and name in schema_map:
                    table_key = schema_map[name].get("table_name")
                    break
            if table_key:
                selected_tables.add(table_key)

        for node in nodes.values():
            if not node.is_column:
                continue
            table_key = None
            for name in [node.table_name, node.table_original_name]:
                if name and name in schema_map:
                    table_key = schema_map[name].get("table_name")
                    break
            if table_key:
                selected_tables.add(table_key)
                if table_key not in selected_columns:
                    selected_columns[table_key] = set()
                if table_key not in selected_column_meta:
                    selected_column_meta[table_key] = {}
                if node.name:
                    selected_columns[table_key].add(node.name)
                if node.original_name:
                    selected_columns[table_key].add(node.original_name)

                meta = {
                    "description": str(node.description or ""),
                    "value_description": str(node.value_description or ""),
                    "examples": node.examples if isinstance(node.examples, list) else [],
                    "score": float(node.score or 0.0),
                }
                if node.name:
                    selected_column_meta[table_key][str(node.name).lower()] = meta
                if (
                    node.original_name
                    and str(node.original_name).lower() != str(node.name or "").lower()
                ):
                    selected_column_meta[table_key][str(node.original_name).lower()] = meta

        final_list = []

        for table in self.schema:
            t_name = table.get("table_name")

            if t_name in selected_tables:
                new_table = table.copy()

                cols_needed = selected_columns.get(t_name, set())
                original_cols = table.get("columns", [])
                new_cols = []

                selected_originals = set()
                for node in nodes.values():
                    if not node.is_column:
                        continue
                    t_key = None
                    for nm in [node.table_name, node.table_original_name]:
                        if nm and nm in schema_map:
                            t_key = schema_map[nm].get("table_name")
                            break
                    if t_key == t_name:
                        if node.original_name:
                            selected_originals.add(node.original_name)
                        if node.name:
                            selected_originals.add(node.name)

                for col in original_cols:
                    c_name = col.get("col")
                    c_orig = col.get("original_column_name")

                    matched = False
                    if c_orig and (c_orig in cols_needed or c_orig in selected_originals):
                        matched = True
                    elif c_name and c_name in cols_needed:
                        if not c_orig or c_orig == c_name:
                            matched = True
                        else:
                            matched = c_orig in cols_needed or c_orig in selected_originals
                    if matched:
                        new_col = col.copy()
                        meta_lookup = selected_column_meta.get(t_name, {})
                        meta = None
                        if isinstance(c_orig, str):
                            meta = meta_lookup.get(c_orig.lower())
                        if meta is None and isinstance(c_name, str):
                            meta = meta_lookup.get(c_name.lower())

                        if meta:
                            if meta.get("description"):
                                new_col["description"] = meta.get("description")
                            if meta.get("value_description"):
                                new_col["value_description"] = meta.get("value_description")
                            if isinstance(meta.get("examples"), list):
                                new_col["examples"] = meta.get("examples")
                            if include_scores:
                                new_col["_phase_score"] = float(meta.get("score") or 0.0)

                        new_cols.append(new_col)

                if include_scores:
                    table_score = 0.0
                    for n in nodes.values():
                        if not n.is_table:
                            continue
                        t_candidates = [n.name, n.original_name]
                        if t_name in t_candidates:
                            table_score = max(table_score, float(n.score or 0.0))
                    new_table["_phase_score"] = float(table_score)

                new_table["columns"] = new_cols
                final_list.append(new_table)

        return final_list

    def _build_simple_map(
        self, nodes: Dict[str, NodeItem], include_scores: bool = False
    ) -> Dict[str, Any]:

        result: Dict[str, Any] = {}

        tables = set()
        columns_map = {}

        for node in nodes.values():
            if node.is_table:
                t_name = node.original_name if node.original_name else node.name
                tables.add(t_name)
            elif node.is_column:
                t_name = node.table_original_name if node.table_original_name else node.table_name
                if t_name:
                    if t_name not in columns_map:
                        columns_map[t_name] = []
                    c_name = node.original_name if node.original_name else node.name
                    columns_map[t_name].append(c_name)
                    tables.add(t_name)

        for t in tables:
            if not include_scores:
                result[t] = columns_map.get(t, [])
            else:
                table_score = 0.0
                cols_payload = []
                for n in nodes.values():
                    if n.is_table and (n.name == t or n.original_name == t):
                        table_score = max(table_score, float(n.score or 0.0))
                    if n.is_column and ((n.table_name == t) or (n.table_original_name == t)):
                        c_name = n.original_name if n.original_name else n.name
                        cols_payload.append(
                            {
                                "name": c_name,
                                "_phase_score": float(n.score or 0.0),
                            }
                        )
                result[t] = {
                    "_phase_score": float(table_score),
                    "columns": cols_payload,
                }
        return result

    def _fetch_nodes_by_names(self, schema_map: Dict[str, List[str]]) -> Dict[str, NodeItem]:

        fetched_nodes: Dict[str, NodeItem] = {}
        if not self.schema_lookup:
            return {}

        normalized_tables: List[Dict[str, Any]] = []
        column_rows: List[Dict[str, Any]] = []
        column_local_meta: Dict[int, Dict[str, Any]] = {}

        for t_name_input, cols in schema_map.items():
            table_obj = self.schema_lookup.get(t_name_input)
            if not table_obj and isinstance(t_name_input, str):
                table_obj = self._lower_key_index.get(t_name_input.lower())

            if not table_obj:
                logger.warning(f"Table '{t_name_input}' not found in local schema JSON.")
                continue

            real_t_name = table_obj.get("table_name")
            real_t_orig = table_obj.get("original_table_name")
            if not isinstance(real_t_name, str) or not real_t_name:
                continue

            normalized_tables.append(
                {
                    "t_name": real_t_name,
                    "t_orig": str(real_t_orig or ""),
                }
            )

            col_lookup_exact: Dict[str, dict] = {}
            col_lookup_lower: Dict[str, dict] = {}
            for c_obj in table_obj.get("columns", []):
                c_name = c_obj.get("col")
                c_orig = c_obj.get("original_column_name")
                if c_name:
                    col_lookup_exact[c_name] = c_obj
                    if isinstance(c_name, str):
                        col_lookup_lower.setdefault(c_name.lower(), c_obj)
                if c_orig:
                    col_lookup_exact[c_orig] = c_obj
                    if isinstance(c_orig, str):
                        col_lookup_lower.setdefault(c_orig.lower(), c_obj)

            for c_name_input in cols:
                col_obj = col_lookup_exact.get(c_name_input)
                if not col_obj and isinstance(c_name_input, str):
                    col_obj = col_lookup_lower.get(c_name_input.lower())
                if not col_obj:
                    logger.warning(f"Column '{c_name_input}' not found in table '{real_t_name}'")
                    continue

                real_c_name = col_obj.get("col")
                real_c_orig = col_obj.get("original_column_name")
                if not isinstance(real_c_name, str) or not real_c_name:
                    continue

                row_idx = len(column_rows)
                column_rows.append(
                    {
                        "idx": row_idx,
                        "t_name": real_t_name,
                        "t_orig": str(real_t_orig or ""),
                        "c_name": real_c_name,
                        "c_orig": str(real_c_orig or ""),
                    }
                )
                column_local_meta[row_idx] = {
                    "table_name": real_t_name,
                    "table_original_name": real_t_orig,
                    "col_name": real_c_name,
                    "col_original_name": real_c_orig,
                    "description": str(col_obj.get("description") or ""),
                    "value_description": str(col_obj.get("value_description") or ""),
                    "examples": (
                        col_obj.get("examples") if isinstance(col_obj.get("examples"), list) else []
                    ),
                }

        if not normalized_tables:
            return fetched_nodes

        table_rows = list({(r["t_name"], r["t_orig"]): r for r in normalized_tables}.values())
        table_records: Dict[str, Dict[str, Any]] = {}
        column_records: Dict[int, Dict[str, Any]] = {}

        with self.driver.session(database=self.neo4j_database) as session:
            if self.db_id and self.use_db_id_filter:
                t_res = session.run(
                    """
                    UNWIND $rows as row
                    OPTIONAL MATCH (t:Table)
                    WHERE t.db_id = $db_id
                      AND (t.name = row.t_name OR (row.t_orig <> '' AND t.original_name = row.t_orig))
                    WITH row, collect(t)[0] as t
                    RETURN row.t_name as t_name,
                           elementId(t) as id,
                           t.name as name,
                           t.original_name as original_name,
                           t.description as description
                    """,
                    rows=table_rows,
                    db_id=self.db_id,
                )
                c_res = (
                    session.run(
                        """
                    UNWIND $rows as row
                    OPTIONAL MATCH (t:Table)-[:CONTAINS_COLUMN]->(c:Column)
                    WHERE t.db_id = $db_id
                      AND (t.name = row.t_name OR (row.t_orig <> '' AND t.original_name = row.t_orig))
                      AND (c.name = row.c_name OR (row.c_orig <> '' AND c.original_name = row.c_orig))
                    WITH row, t, collect(c)[0] as c
                    RETURN row.idx as idx,
                           elementId(c) as id,
                           c.name as name,
                           c.original_name as original_name,
                           c.description as description,
                           properties(c)['value_description'] as value_description,
                           properties(c)['examples'] as examples,
                           properties(c)['sample_values'] as sample_values
                    """,
                        rows=column_rows,
                        db_id=self.db_id,
                    )
                    if column_rows
                    else []
                )
            else:
                t_res = session.run(
                    """
                    UNWIND $rows as row
                    OPTIONAL MATCH (t:Table)
                    WHERE t.name = row.t_name OR (row.t_orig <> '' AND t.original_name = row.t_orig)
                    WITH row, collect(t)[0] as t
                    RETURN row.t_name as t_name,
                           elementId(t) as id,
                           t.name as name,
                           t.original_name as original_name,
                           t.description as description
                    """,
                    rows=table_rows,
                )
                c_res = (
                    session.run(
                        """
                    UNWIND $rows as row
                    OPTIONAL MATCH (t:Table)-[:CONTAINS_COLUMN]->(c:Column)
                    WHERE (t.name = row.t_name OR (row.t_orig <> '' AND t.original_name = row.t_orig))
                      AND (c.name = row.c_name OR (row.c_orig <> '' AND c.original_name = row.c_orig))
                    WITH row, t, collect(c)[0] as c
                    RETURN row.idx as idx,
                           elementId(c) as id,
                           c.name as name,
                           c.original_name as original_name,
                           c.description as description,
                           properties(c)['value_description'] as value_description,
                           properties(c)['examples'] as examples,
                           properties(c)['sample_values'] as sample_values
                    """,
                        rows=column_rows,
                    )
                    if column_rows
                    else []
                )

            for r in t_res:
                table_records[str(r.get("t_name") or "")] = {
                    "id": r.get("id"),
                    "name": r.get("name"),
                    "original_name": r.get("original_name"),
                    "description": r.get("description"),
                }

            if column_rows:
                for r in c_res:
                    idx = r.get("idx")
                    if isinstance(idx, int):
                        column_records[idx] = {
                            "id": r.get("id"),
                            "name": r.get("name"),
                            "original_name": r.get("original_name"),
                            "description": r.get("description"),
                            "value_description": r.get("value_description"),
                            "examples": r.get("examples"),
                            "sample_values": r.get("sample_values"),
                        }

        for row in table_rows:
            t_name = row["t_name"]
            t_orig = row["t_orig"]
            rec = table_records.get(t_name, {})
            if rec.get("id"):
                t_id = rec["id"]
                fetched_nodes[t_id] = NodeItem(
                    id=t_id,
                    name=rec.get("name") or t_name,
                    labels=["Table"],
                    table_name=rec.get("name") or t_name,
                    original_name=rec.get("original_name") or t_orig,
                    description=rec.get("description") or "",
                    source_types=["phase2_fetch"],
                )
            else:
                t_id = f"json_tbl_{t_name}"
                fetched_nodes[t_id] = NodeItem(
                    id=t_id,
                    name=t_name,
                    labels=["Table"],
                    table_name=t_name,
                    original_name=t_orig,
                    description="",
                    source_types=["phase2_fetch"],
                )

        for idx, local in column_local_meta.items():
            rec = column_records.get(idx, {})
            real_t_name = str(local.get("table_name") or "")
            real_t_orig = local.get("table_original_name")
            real_c_name = str(local.get("col_name") or "")
            real_c_orig = local.get("col_original_name")

            if rec.get("id"):
                examples = rec.get("examples")
                if not isinstance(examples, list):
                    sample_values = rec.get("sample_values")
                    examples = sample_values if isinstance(sample_values, list) else []
                fetched_nodes[rec["id"]] = NodeItem(
                    id=rec["id"],
                    name=rec.get("name") or real_c_name,
                    labels=["Column"],
                    table_name=real_t_name,
                    table_original_name=real_t_orig,
                    original_name=rec.get("original_name") or real_c_orig,
                    description=rec.get("description") or "",
                    value_description=rec.get("value_description") or "",
                    examples=examples,
                    source_types=["phase2_fetch"],
                )
            else:
                c_id = f"json_col_{real_t_name}_{real_c_name}"
                fetched_nodes[c_id] = NodeItem(
                    id=c_id,
                    name=real_c_name,
                    labels=["Column"],
                    table_name=real_t_name,
                    table_original_name=real_t_orig,
                    original_name=real_c_orig,
                    description=str(local.get("description") or ""),
                    value_description=str(local.get("value_description") or ""),
                    examples=local.get("examples") if isinstance(local.get("examples"), list) else [],
                    source_types=["phase2_fetch"],
                )

        return fetched_nodes
