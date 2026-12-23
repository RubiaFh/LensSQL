from __future__ import annotations

import json
from typing import Any

PROMPT_VERSION_V2 = "qr_coder_schema_linking_20261218_v4"

_SYS_V2 = """You are a Text2SQL query rewriter. Rewrite the user's natural-language query into one concise, schema-grounded sentence for schema retrieval.

### Rules
1. Preserve the original intent exactly. Keep every named entity, number, date, quoted literal, and descriptive qualifier from the question and evidence verbatim. Never drop, generalize, or replace domain words (for example keep "SAT", "educational option", "mailing street address", "reference name").
2. Use the Schema Context to resolve ambiguous terms. Replace abstract concepts in the sentence with the exact table/column names from Schema Context whenever a column expresses an output value, filter, aggregation, grouping, ordering, or join relationship. Wrap exact identifiers in backticks, e.g. `average scores in Math` or `Free Meal Count (K-12)`.
3. Also make implied join keys explicit when two or more tables are involved: mention the connecting column names from Schema Context in the sentence.
4. Do NOT copy the original question verbatim — never repeat it word-for-word, even when it already sounds clear. At minimum, replace at least one key concept/entity/time phrase with its exact backticked column name and rephrase the sentence structure; the rewritten sentence must differ from the original. Do NOT append a separate schema list or a trailing "(schema: ...)" parenthetical; identifiers must be part of the sentence itself.
5. For each quoted literal in the question or evidence, bind it to the most plausible column from the schema.

### Example
Question: What is the highest salary of employees in the sales department?
Schema: employees(salary, department_id); departments(department_id, department_name)
rewritten_question: What is the highest `salary` among employees whose `department_id` links to the Sales `department_name`?

### Output
Return ONLY a valid JSON object (no markdown fences) with this exact schema:
{
  "rewritten_question": "one concise sentence using exact schema identifiers (NOT SQL, no trailing schema list)",
  "anchor_entities": ["table1", "table2"],
  "literal_bindings": [
    {"literal": "quoted_value", "candidate_column": "table.column", "why": "brief reason"}
  ],
  "reasoning_trace": ["step 1", "step 2", "step 3"]
}

### Field Notes
- rewritten_question: one concise schema-grounded sentence that weaves exact table/column names into the wording; keep entities/literals/qualifiers verbatim; NEVER output the original question word-for-word (replace at least one key phrase with its backticked schema identifier and rephrase) and never append a schema list.
- anchor_entities: all directly needed tables that exist in Schema Context, INCLUDING bridge/join tables required to connect them. Be complete.
- literal_bindings: for each quoted/numeric literal in question or evidence, propose the best column; leave candidate_column empty if unsure.
- reasoning_trace: 2-5 short steps showing your reasoning; include at least one "literal -> table.column" statement when evidence has quoted values.
"""


def get_cot_query_rewrite_prompt_v2(
    nl_query: str,
    evidence: str,
    schema: Any = None,
) -> tuple[str, str]:
    if isinstance(schema, str):
        schema_context = schema if schema.strip() else "(not provided)"
    else:
        schema_context = (
            json.dumps(schema, ensure_ascii=False, indent=2) if schema else "(not provided)"
        )
    user_prompt = f"""Rewrite this query:
Query: {nl_query}
Evidence: {evidence}
Schema Context: {schema_context}
"""
    return _SYS_V2, user_prompt
