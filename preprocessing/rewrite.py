import json
import time

import requests

from retrieval.runtime import parser, run

from .rewrite_prompt import get_cot_query_rewrite_prompt_v2


def rewrite(engine, row, generate):
    constraints = engine._normalize_time_constraints(row)
    hint = engine._build_time_hint_text(constraints)
    context = engine._build_rewrite_schema_context_text(row, normalized_time_hint_text=hint)
    system, user = get_cot_query_rewrite_prompt_v2(
        row["question"], engine._compose_evidence_with_time_hint(row["evidence"], hint), schema=context
    )
    raw = generate([{"role": "system", "content": system}, {"role": "user", "content": user}])
    if not isinstance(raw, dict):
        raise ValueError("Rewriter must return an object")
    obj = engine._normalize_and_supplement(raw, row)
    obj["normalized_time_constraints"] = constraints
    obj["normalized_time_hint_text"] = hint
    obj = engine._validate_and_enforce(obj, row)
    obj = engine._gate_or_fallback(row, obj)
    obj["retrieved_top25_columns"] = row.get("retrieved_top25_columns", [])
    return {"rewrite": obj}


def main():
    ap = parser("Generate BIRD retrieval rewrites using the untuned Coder endpoint")
    ap.add_argument("--api-base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    args = ap.parse_args()
    with requests.Session() as session:
        session.trust_env = False

        def generate(messages):
            for attempt in range(3):
                try:
                    response = session.post(
                        args.api_base.rstrip("/") + "/v1/chat/completions",
                        json={
                            "model": args.model,
                            "temperature": 0.0,
                            "messages": messages,
                            "max_tokens": 4096,
                            "response_format": {"type": "json_object"},
                        },
                        timeout=(10, 300),
                    )
                    response.raise_for_status()
                    return json.loads(response.json()["choices"][0]["message"]["content"])
                except (ValueError, requests.RequestException):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)

        run(args, lambda engine, row: rewrite(engine, row, generate))


if __name__ == "__main__":
    main()
