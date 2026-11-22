from __future__ import annotations

import re
import sqlite3
from pathlib import Path

_QUESTION_STOP_WORDS = {
    "and",
    "are",
    "each",
    "for",
    "from",
    "have",
    "how",
    "many",
    "most",
    "the",
    "there",
    "which",
    "with",
}


def _normalized_token(value: str) -> str:
    value = value.lower()
    if value.endswith("ies") and len(value) > 4:
        return value[:-3] + "y"
    if value.endswith("s") and not value.endswith("ss") and len(value) > 3:
        return value[:-1]
    return value


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _literal(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def schema_from_connection(connection: sqlite3.Connection, sample_rows: int = 3) -> str:
    """Render deterministic CREATE statements plus representative INSERT rows."""
    # Some Spider databases contain legacy malformed UTF-8 text values.
    connection.text_factory = lambda value: value.decode("utf-8", errors="replace")
    rows = connection.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    blocks: list[str] = []
    for table_name, create_sql in rows:
        if not create_sql:
            continue
        block = create_sql.rstrip().rstrip(";") + ";"
        if sample_rows > 0:
            columns = [
                row[1]
                for row in connection.execute(
                    f"PRAGMA table_info({quote_identifier(table_name)})"
                ).fetchall()
            ]
            data = connection.execute(
                f"SELECT * FROM {quote_identifier(table_name)} LIMIT ?", (sample_rows,)
            ).fetchall()
            if data and columns:
                names = ", ".join(quote_identifier(x) for x in columns)
                values = ["(" + ", ".join(_literal(x) for x in row) + ")" for row in data]
                block += (
                    f"\n-- Example rows\nINSERT INTO {quote_identifier(table_name)} "
                    f"({names}) VALUES\n"
                )
                block += ",\n".join(values) + ";"
        blocks.append(block)
    return "\n\n".join(blocks)


def schema_from_database(path: str | Path, sample_rows: int = 3) -> str:
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        return schema_from_connection(connection, sample_rows)


def trim_schema(schema: str, max_chars: int) -> str:
    """Deterministically keep whole schema blocks until the shared character budget."""
    if len(schema) <= max_chars:
        return schema
    kept: list[str] = []
    used = 0
    for block in schema.split("\n\n"):
        extra = len(block) + (2 if kept else 0)
        if used + extra > max_chars:
            break
        kept.append(block)
        used += extra
    return "\n\n".join(kept) + "\n\n-- Schema truncated deterministically."


def select_relevant_schema(schema: str, question: str, max_chars: int) -> str:
    """Keep question-matching tables and their directly referenced tables."""
    terms = {
        _normalized_token(token)
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_]*", question)
        if len(token) > 2 and token.lower() not in _QUESTION_STOP_WORDS
    }
    blocks = schema.split("\n\n")
    table_blocks: list[tuple[str, str, set[str], set[str]]] = []
    for block in blocks:
        match = re.search(r"CREATE\s+TABLE\s+[`\"\[]?([^\s(`\"\]]+)", block, re.IGNORECASE)
        if not match:
            continue
        table_name = match.group(1)
        identifiers = {
            _normalized_token(token)
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_]*", block)
        }
        references = {
            match.group(1).lower()
            for match in re.finditer(
                r"REFERENCES\s+[`\"\[]?([^\s(`\"\]]+)", block, re.IGNORECASE
            )
        }
        table_blocks.append((table_name, block, identifiers, references))

    selected = {
        name.lower()
        for name, _block, identifiers, _references in table_blocks
        if terms.intersection(identifiers)
    }
    if not selected:
        return trim_schema(schema, max_chars)
    for name, _block, _identifiers, references in table_blocks:
        if name.lower() in selected:
            selected.update(references)

    chosen = [block for name, block, _ids, _refs in table_blocks if name.lower() in selected]
    return trim_schema("\n\n".join(chosen), max_chars)
