import sqlite3

from t2sql.prompts import make_prompt
from t2sql.schema import schema_from_connection, trim_schema


def test_schema_contains_create_and_sample_rows():
    connection = sqlite3.connect(":memory:")
    connection.executescript(
        "CREATE TABLE person(id INTEGER PRIMARY KEY, name TEXT); "
        "INSERT INTO person VALUES (1, 'Ada');"
    )
    schema = schema_from_connection(connection, sample_rows=3)
    assert "CREATE TABLE person" in schema
    assert "INSERT INTO \"person\"" in schema
    assert "'Ada'" in schema
    prompt = make_prompt(schema, "Who is listed?")
    assert prompt.endswith("SQL:")
    assert "Who is listed?" in prompt


def test_schema_trimming_is_deterministic():
    schema = "CREATE TABLE a(x);\n\nCREATE TABLE b(y);"
    assert trim_schema(schema, 18).startswith("CREATE TABLE a")
    assert trim_schema(schema, 18) == trim_schema(schema, 18)
