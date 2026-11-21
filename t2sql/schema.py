from __future__ import annotations

import sqlite3
from pathlib import Path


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
