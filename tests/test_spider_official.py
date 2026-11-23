import json
import sqlite3

from t2sql.spider_official import official_exact_match


def test_official_evaluator_wrapper(tmp_path):
    database_root = tmp_path / "database"
    database_directory = database_root / "tiny"
    database_directory.mkdir(parents=True)
    database = database_directory / "tiny.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT)")
    tables = [
        {
            "db_id": "tiny",
            "table_names_original": ["items"],
            "table_names": ["items"],
            "column_names_original": [[-1, "*"], [0, "id"], [0, "name"]],
            "column_names": [[-1, "*"], [0, "id"], [0, "name"]],
            "column_types": ["text", "number", "text"],
            "primary_keys": [1],
            "foreign_keys": [],
        }
    ]
    tables_json = tmp_path / "tables.json"
    tables_json.write_text(json.dumps(tables), encoding="utf-8")
    result = official_exact_match(
        predicted_sql="SELECT name FROM items",
        reference_sql="SELECT name FROM items",
        db_id="tiny",
        database_root=database_root,
        tables_json=tables_json,
    )
    assert result["official_exact_match"] is True
    assert result["difficulty"] == "easy"
