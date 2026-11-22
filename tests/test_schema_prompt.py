import sqlite3

from t2sql.prompts import make_prompt
from t2sql.schema import schema_from_connection, select_relevant_schema, trim_schema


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


def test_schema_tolerates_malformed_utf8():
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE legacy(value TEXT)")
    connection.execute("INSERT INTO legacy VALUES (CAST(X'61FF62' AS TEXT))")
    schema = schema_from_connection(connection)
    assert "'a\ufffdb'" in schema


def test_relevant_schema_selects_plural_table_names_and_references():
    schema = (
        "CREATE TABLE department(dept_name TEXT PRIMARY KEY);\n\n"
        "CREATE TABLE student(id TEXT, dept_name TEXT REFERENCES department(dept_name));\n\n"
        "CREATE TABLE course(id TEXT, title TEXT);"
    )
    selected = select_relevant_schema(schema, "How many students are in each department?", 5000)
    assert "CREATE TABLE department" in selected
    assert "CREATE TABLE student" in selected
    assert "CREATE TABLE course" not in selected
