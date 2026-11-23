import sqlite3

from t2sql.prompts import make_prompt, render_inference_prefix, render_training_text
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
    assert "Who is listed?" in prompt
    assert "Return exactly one read-only SQL query" in prompt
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


def test_training_and_inference_chat_prefixes_are_identical():
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False
            text = "".join(f"<{row['role']}>{row['content']}" for row in messages)
            if add_generation_prompt:
                text += "<assistant>"
            return text

    tokenizer = FakeTokenizer()
    inference = render_inference_prefix(tokenizer, "CREATE TABLE t(x);", "Count rows")
    training_prefix, training_text = render_training_text(
        tokenizer, "CREATE TABLE t(x);", "Count rows", "SELECT count(*) FROM t"
    )
    assert training_prefix == inference
    assert training_text.startswith(inference)
