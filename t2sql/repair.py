"""Execution-feedback repair for generated SQL (the pre-registered v3 plan, ROADMAP_V3.md).

When a generated query fails to execute, the database says exactly what is wrong
("no such column: studnt_name"). Three variants use that message without retraining:

- A: ask the model once more, showing it its previous SQL and the database error;
- B: the same, up to two retries;
- C: first replace an unknown column or table name with its clearly closest real
  name (no model call), then use model repair x2 only if the query still fails.

Only the database's error text is used. The reference SQL and the expected rows are
never passed in, and a query that runs but returns wrong rows is never retried.
"""

from __future__ import annotations

import difflib
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from t2sql.evaluate import execute_read_only
from t2sql.extract import extract_sql
from t2sql.prompts import build_messages

# variant -> (model repairs allowed, deterministic name snapping before them)
VARIANTS: dict[str, tuple[int, bool]] = {"A": (1, False), "B": (2, False), "C": (2, True)}
MAX_SNAPS = 5
SNAP_MIN_SCORE = 0.75  # how close a real name must be to replace an unknown one
SNAP_MIN_MARGIN = 0.05  # and how far ahead of the second-closest name

REPAIR_REQUEST = (
    "That query failed in SQLite with this error:\n{error}\n"
    "Return a corrected single read-only SQL query and no explanation."
)
_UNKNOWN_NAME = re.compile(r"no such (column|table): (.+)$", re.IGNORECASE)


def repair_messages(schema: str, question: str, previous_sql: str, error: str) -> list[dict[str, str]]:
    """The original prompt (unchanged), then the failed query and the database's error."""
    messages = build_messages(schema, question)
    messages.append({"role": "assistant", "content": previous_sql.strip() or "-- no SQL returned"})
    messages.append({"role": "user", "content": REPAIR_REQUEST.format(error=error.strip())})
    return messages


@dataclass(frozen=True)
class DatabaseNames:
    tables: tuple[str, ...]
    columns: tuple[str, ...]


def database_names(database: str | Path) -> DatabaseNames:
    """Every real table and column name, read from the database (read-only)."""
    uri = Path(database).resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.text_factory = lambda value: value.decode("utf-8", errors="replace")
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        columns: list[str] = []
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            columns.extend(row[1] for row in connection.execute(f"PRAGMA table_info({quoted})"))
    return DatabaseNames(tuple(dict.fromkeys(tables)), tuple(dict.fromkeys(columns)))


def _normalized(name: str) -> str:
    return re.sub(r"[\s_]+", "_", name.strip().lower())


def closest_name(missing: str, candidates: tuple[str, ...]) -> str | None:
    """The real name that is clearly closest to `missing`, or None if there is no clear winner."""
    target = _normalized(missing)
    scored = sorted(
        ((difflib.SequenceMatcher(None, target, _normalized(c)).ratio(), c) for c in candidates),
        reverse=True,
    )
    if not scored or scored[0][0] < SNAP_MIN_SCORE:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < SNAP_MIN_MARGIN:
        return None
    return scored[0][1]


def snap_unknown_name(sql: str, error: str, names: DatabaseNames) -> str | None:
    """Replace the one unknown column or table the database complained about with its
    clearly closest real name. Returns None when nothing should change."""
    match = _UNKNOWN_NAME.search(error or "")
    if not match:
        return None
    kind, raw = match.group(1).lower(), match.group(2).strip().strip('"`[]')
    missing = raw.split(".")[-1].strip('"`[]') if kind == "column" else raw
    if not missing:
        return None
    candidates = names.columns if kind == "column" else names.tables
    best = closest_name(missing, candidates)
    if best is None or best.lower() == missing.lower():
        return None  # no clear winner, or the name exists (e.g. in another table)
    pattern = re.compile(r"(?<![\w])" + re.escape(missing) + r"(?![\w])", re.IGNORECASE)
    snapped = pattern.sub(best, sql)
    return snapped if snapped != sql else None


@dataclass
class Attempt:
    sql: str
    error: str | None
    kind: str  # "model" (a generation) or "snap" (deterministic rename)


@dataclass
class RepairResult:
    sql: str
    attempts: list[Attempt] = field(default_factory=list)
    latency_seconds: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    model_calls: int = 0

    @property
    def first_sql(self) -> str:
        return self.attempts[0].sql

    @property
    def first_error(self) -> str | None:
        return self.attempts[0].error

    @property
    def needed_repair(self) -> bool:
        return self.first_error is not None

    @property
    def repaired(self) -> bool:
        return self.needed_repair and self.attempts[-1].error is None


def _add(total: int | None, extra: int | None) -> int | None:
    if extra is None:
        return total
    return extra if total is None else total + extra


def generate_with_repair(
    model,
    database: str | Path,
    schema: str,
    question: str,
    variant: str,
    max_new_tokens: int = 256,
    timeout_seconds: float = 5.0,
) -> RepairResult:
    """Generate SQL, and fix it using the database's error text under the chosen variant.

    Latency is the wall time of the whole call, so every attempt counts. The reference
    SQL is deliberately not a parameter."""
    repairs_allowed, snap = VARIANTS[variant]
    started = time.perf_counter()
    result = RepairResult(sql="")

    def run(messages) -> tuple[str, object]:
        generation = model.generate_messages(messages, max_new_tokens)
        result.model_calls += 1
        result.prompt_tokens = _add(result.prompt_tokens, generation.prompt_tokens)
        result.completion_tokens = _add(result.completion_tokens, generation.completion_tokens)
        sql = extract_sql(generation.text)
        return sql, execute_read_only(database, sql, timeout_seconds)

    sql, outcome = run(build_messages(schema, question))
    result.attempts.append(Attempt(sql, None if outcome.ok else outcome.error, "model"))

    if snap and not outcome.ok:
        names = database_names(database)
        for _ in range(MAX_SNAPS):
            snapped = snap_unknown_name(sql, outcome.error or "", names)
            if snapped is None:
                break
            sql = snapped
            outcome = execute_read_only(database, sql, timeout_seconds)
            result.attempts.append(Attempt(sql, None if outcome.ok else outcome.error, "snap"))
            if outcome.ok:
                break

    for _ in range(repairs_allowed):
        if outcome.ok:
            break
        sql, outcome = run(repair_messages(schema, question, sql, outcome.error or "unknown error"))
        result.attempts.append(Attempt(sql, None if outcome.ok else outcome.error, "model"))

    result.sql = sql
    result.latency_seconds = time.perf_counter() - started
    return result
