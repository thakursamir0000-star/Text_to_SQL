from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

EMPTY_SQL = {
    "except": None,
    "from": {"conds": [], "table_units": []},
    "groupBy": [],
    "having": [],
    "intersect": None,
    "limit": None,
    "orderBy": [],
    "select": [False, []],
    "union": None,
    "where": [],
}


@lru_cache(maxsize=1)
def _load_evaluator(vendor_directory: str):
    root = Path(vendor_directory).resolve()
    spec = importlib.util.spec_from_file_location(
        "t2sql_vendored_spider_evaluation", root / "evaluation.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Spider evaluator from {root}")
    sys.path.insert(0, str(root))
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(root))
    return module


def official_exact_match(
    *,
    predicted_sql: str,
    reference_sql: str,
    db_id: str,
    database_root: str | Path,
    tables_json: str | Path,
    vendor_directory: str | Path = "vendor/spider_test_suite",
) -> dict[str, object]:
    """Score one Spider query with the pinned official exact-set evaluator."""
    evaluator_module = _load_evaluator(str(Path(vendor_directory).resolve()))
    database = Path(database_root) / db_id / f"{db_id}.sqlite"
    schema = evaluator_module.Schema(evaluator_module.get_schema(str(database)))
    foreign_keys = evaluator_module.build_foreign_key_map_from_json(str(tables_json))
    gold = evaluator_module.get_sql(schema, reference_sql)
    hardness = evaluator_module.Evaluator().eval_hardness(gold)
    try:
        predicted = evaluator_module.get_sql(schema, predicted_sql)
    except Exception:  # noqa: BLE001 - invalid model SQL can raise several parser errors
        predicted = EMPTY_SQL.copy()

    key_map = foreign_keys[db_id]
    gold_columns = evaluator_module.build_valid_col_units(gold["from"]["table_units"], schema)
    gold = evaluator_module.rebuild_sql_val(gold)
    gold = evaluator_module.rebuild_sql_col(gold_columns, gold, key_map)
    predicted_columns = evaluator_module.build_valid_col_units(
        predicted["from"]["table_units"], schema
    )
    predicted = evaluator_module.rebuild_sql_val(predicted)
    predicted = evaluator_module.rebuild_sql_col(predicted_columns, predicted, key_map)
    exact = bool(evaluator_module.Evaluator().eval_exact_match(predicted, gold))
    return {"official_exact_match": exact, "difficulty": hardness}
