"""Render candidate SQL for the verifier. Never execute the displayed text."""

import re

# SQLite string literals, quoted identifiers and comments. A doubled closing
# delimiter is an escape in string, double-quote and backtick notation.
_TOKENS = re.compile(
    r"""'(?:''|[^'])*'|"(?:""|[^"])*"|\x60(?:\x60\x60|[^\x60])*\x60|\[[^\]]*\]|--[^\r\n]*|/\*.*?(?:\*/|$)""",
    flags=re.DOTALL,
)


def protect_sql(sql):
    """Hide quoted spans during lexical rewrites and remove comments as separators."""
    prefix = "__lens_literal_"
    while prefix in sql.lower():
        prefix += "_"
    values = {}

    def protect(m):
        token = m.group()
        if token.startswith(("--", "/*")):
            return " "
        key = f"{prefix}{len(values)}__"
        values[key] = token
        return key

    masked = _TOKENS.sub(protect, sql)
    placeholders = re.compile(re.escape(prefix) + r"[0-9]+__")

    def restore(text):
        return placeholders.sub(lambda match: values[match.group()], text)

    return masked, restore


def sanitize_sql_display(sql: str) -> str:
    """Remove formatting cues outside literals and identifiers in the displayed query."""
    masked, restore = protect_sql(sql)
    compact = " ".join(masked.split()).rstrip(";").strip()
    aliases = {}

    def definition(match):
        keyword, table, alias = match.groups()
        aliases[alias.upper()] = table
        return f"{keyword} {table}"

    compact = re.sub(r"\b(FROM|JOIN)\s+([A-Za-z_][\w.]*)\s+(?:AS\s+)?(T[1-4])\b",
                     definition, compact, flags=re.I)
    for alias, table in aliases.items():
        compact = re.sub(rf"\b{alias}\b", lambda _: table, compact, flags=re.I)
    return restore(compact)


def display_column(column):
    """Drop generated table prefixes outside quoted portions of a column label."""
    masked, restore = protect_sql(str(column))
    return restore(re.sub(r"\bT[1-4]\.", "", masked))
