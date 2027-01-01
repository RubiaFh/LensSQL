"""Prepare generation-only inputs for the independent verifier training pool."""

import json

from lenssql import prompts as p
from lenssql.versions import MAX_INPUT
from lenssql.verify import extract_clean_context, render_qwen_prompt_prefix

FOCUS_INSTRUCTION = (
    "Candidate Column IDs map to identifiers already named in the schema or its "
    "foreign-key section. Schema Focus lists suggested candidate columns. "
    "Use the question, evidence and the full schema to construct the query. "
    "Focus=None supplies no suggestions. Return only a JSON object with the sql key."
)

TRAIN_COT_SYSTEM_PROMPT = (
    "You are an expert SQLite Text-to-SQL engineer. Given a database schema, matched cell "
    "values, optional hints, and a question:\n"
    "1. Briefly reason in at most 2 concise bullet points (target output columns, "
    "tables/joins/matched values, edge cases).\n"
    "2. Output the final executable SQLite query inside a single ```sql ... ``` code block."
)


def direct_messages(messages, columns):
    mapping = "\n".join(
        f"C{i:03d} = {json.dumps([t, c], ensure_ascii=False)}"
        for i, (t, c) in enumerate(columns, 1)
    )
    suffix = f"\n\n[Candidate Column IDs]\n{mapping}\n\n[Schema Focus]\nNone"
    previous = "Generate a SQLite query to answer this question. Return ONLY the SQL query."
    if messages[1]["content"].count(previous) != 1:
        raise ValueError("Direct prompt contract changed")
    user = messages[1]["content"].replace(
        previous, "Generate a SQLite query to answer this question. Return ONLY the JSON object."
    )
    return [
        {"role": "system", "content": messages[0]["content"] + "\n\n" + FOCUS_INSTRUCTION},
        {"role": "user", "content": user + suffix},
    ]


def reasoning_messages(raw, schema, matched, tokenizer):
    clean = extract_clean_context(raw)
    cols, keys = p.build_additional_schema_blocks(schema, clean)
    values = p.format_matched_values_block(matched)
    messages = [{"role": "system", "content": TRAIN_COT_SYSTEM_PROMPT},
                {"role": "user", "content": p.insert_before_hint_or_question(clean, [cols, keys, values])}]
    if len(tokenizer.encode(render_qwen_prompt_prefix(messages), add_special_tokens=False).ids) > MAX_INPUT:
        messages[1]["content"] = p.insert_before_hint_or_question(clean, [keys, values])
    return messages


def independent_views(case, catalog, matched, tok):
    msgs, promoted, _, inline, advertised, *_ = p.render(
        case, catalog.db, catalog.physical, catalog.tables
    )
    physical = {(t.casefold(), c.casefold()): (t, c)
                for t, cols in catalog.physical[0].items() for c in cols}
    visible = {(t.casefold(), c.casefold()) for t, c in set(promoted) | inline | advertised}
    cols = [physical[key] for key in sorted(visible & physical.keys())]
    direct = direct_messages(msgs, cols)
    return {"direct": direct, "reason": reasoning_messages(direct[1]["content"], catalog.schema, matched, tok)}
