from __future__ import annotations

import math
import random
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

READ_ONLY = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
ORDER_BY = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)


def normalize_sql(sql: str) -> str:
    """Normalize superficial formatting for a transparent exact-match metric."""
    return " ".join(sql.strip().rstrip(";").lower().split())


@dataclass
class QueryResult:
    ok: bool
    rows: list[tuple]
    latency_seconds: float
    error: str | None = None
    columns: list[str] | None = None
    query_plan: list[tuple] | None = None


def _normalize(value: object) -> object:
    if isinstance(value, float) and math.isclose(value, round(value), abs_tol=1e-9):
        return round(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def execute_read_only(
    database: str | Path, sql: str, timeout_seconds: float = 5.0
) -> QueryResult:
    """Execute one SELECT on a read-only SQLite URI with a progress deadline."""
    started = time.perf_counter()
    if not READ_ONLY.match(sql) or ";" in sql.rstrip().rstrip(";"):
        return QueryResult(False, [], 0.0, "Only one SELECT/WITH statement is allowed")
    deadline = started + timeout_seconds
    uri = Path(database).resolve().as_uri() + "?mode=ro&immutable=1"
    try:
        with sqlite3.connect(uri, uri=True, timeout=timeout_seconds) as connection:
            # Spider's wta_1 database contains a legacy text value with malformed
            # UTF-8. Decode it deterministically instead of failing the whole run.
            connection.text_factory = lambda value: value.decode("utf-8", errors="replace")
            connection.execute("PRAGMA query_only = ON")
            connection.set_progress_handler(lambda: int(time.perf_counter() > deadline), 1000)
            query_plan = connection.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
            cursor = connection.execute(sql)
            rows = cursor.fetchall()
            columns = [description[0] for description in cursor.description or []]
        normalized = [tuple(_normalize(value) for value in row) for row in rows]
        return QueryResult(
            True,
            normalized,
            time.perf_counter() - started,
            columns=columns,
            query_plan=query_plan,
        )
    except sqlite3.Error as exc:
        return QueryResult(False, [], time.perf_counter() - started, str(exc))


def _values_equal(left: object, right: object, tolerance: float = 1e-6) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)
    return left == right


def _rows_equal(left: Sequence[object], right: Sequence[object]) -> bool:
    return len(left) == len(right) and all(_values_equal(a, b) for a, b in zip(left, right))


def rows_equal(predicted: Sequence[tuple], reference: Sequence[tuple], ordered: bool) -> bool:
    if len(predicted) != len(reference):
        return False
    if ordered:
        return all(_rows_equal(left, right) for left, right in zip(predicted, reference))
    remaining = list(reference)
    for predicted_row in predicted:
        match = next(
            (index for index, reference_row in enumerate(remaining) if _rows_equal(predicted_row, reference_row)),
            None,
        )
        if match is None:
            return False
        remaining.pop(match)
    return not remaining


def classify_failure(predicted_sql: str, predicted: QueryResult, correct: bool) -> str | None:
    if correct:
        return None
    if not predicted_sql.strip():
        return "empty_output"
    if predicted.ok:
        return "wrong_result"
    error = (predicted.error or "").lower()
    if "interrupted" in error or "timeout" in error:
        return "timeout"
    if "no such table" in error:
        return "unknown_table"
    if "no such column" in error or "ambiguous column" in error:
        return "unknown_column"
    return "syntax_error"


def score_prediction(
    database: str | Path, predicted_sql: str, reference_sql: str, timeout_seconds: float = 5.0
) -> dict:
    predicted = execute_read_only(database, predicted_sql, timeout_seconds)
    reference = execute_read_only(database, reference_sql, timeout_seconds)
    ordered = bool(ORDER_BY.search(reference_sql))
    correct = predicted.ok and reference.ok and rows_equal(predicted.rows, reference.rows, ordered)
    return {
        "correct": correct,
        "exact_match": normalize_sql(predicted_sql) == normalize_sql(reference_sql),
        "valid_sql": predicted.ok,
        "ordered": ordered,
        "failure_type": classify_failure(predicted_sql, predicted, correct),
        "predicted": asdict(predicted),
        "reference": asdict(reference),
    }


def bootstrap_accuracy_ci(
    outcomes: Sequence[bool], samples: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    rng = random.Random(seed)
    n = len(outcomes)
    estimates = sorted(
        sum(outcomes[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)
    )
    return estimates[int(samples * 0.025)], estimates[min(samples - 1, int(samples * 0.975))]


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float | int]:
    """Two-sided exact McNemar test without a mandatory SciPy dependency."""
    if len(a) != len(b):
        raise ValueError("paired outcome arrays must have equal length")
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(a_only, b_only) + 1))
        p_value = min(1.0, 2.0 * tail / (2**discordant))
    return {"a_only": a_only, "b_only": b_only, "discordant": discordant, "p_value": p_value}


def summarize(records: Iterable[dict], bootstrap_samples: int = 10_000) -> dict:
    items = list(records)
    outcomes = [bool(row["correct"]) for row in items]
    if not outcomes:
        raise ValueError("No evaluation records")
    by_difficulty: dict[str, list[bool]] = {}
    for row, outcome in zip(items, outcomes):
        by_difficulty.setdefault(row.get("difficulty") or "unknown", []).append(outcome)
    low, high = bootstrap_accuracy_ci(outcomes, bootstrap_samples)
    return {
        "count": len(items),
        "execution_accuracy": sum(outcomes) / len(outcomes),
        "execution_accuracy_ci95": [low, high],
        "exact_match_accuracy": sum(bool(row.get("exact_match")) for row in items) / len(items),
        "valid_sql_rate": sum(bool(row["valid_sql"]) for row in items) / len(items),
        "failure_types": dict(
            sorted(Counter(row.get("failure_type") for row in items if row.get("failure_type")).items())
        ),
        "by_difficulty": {
            key: {"count": len(values), "accuracy": sum(values) / len(values)}
            for key, values in sorted(by_difficulty.items())
        },
    }
