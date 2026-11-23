import sqlite3

from t2sql.evaluate import (
    bootstrap_accuracy_ci,
    classify_failure,
    execute_read_only,
    mcnemar_exact,
    normalize_sql,
    rows_equal,
    score_prediction,
)


def make_database(tmp_path):
    database = tmp_path / "tiny.sqlite"
    connection = sqlite3.connect(database)
    connection.executescript(
        "CREATE TABLE items(id INTEGER, name TEXT);"
        "INSERT INTO items VALUES (1, 'one'), (2, 'two'), (3, 'two');"
    )
    connection.close()
    return database


def test_reference_scores_against_itself(tmp_path):
    database = make_database(tmp_path)
    sql = "SELECT name FROM items ORDER BY id"
    score = score_prediction(database, sql, sql)
    assert score["correct"] is True
    assert score["valid_sql"] is True


def test_unordered_comparison_is_a_multiset():
    assert rows_equal([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not rows_equal([(1,), (1,)], [(1,)], ordered=False)
    assert not rows_equal([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert rows_equal([(1.0000001,)], [(1.0000002,)], ordered=True)


def test_database_is_read_only_and_rejects_multiple_statements(tmp_path):
    database = make_database(tmp_path)
    assert not execute_read_only(database, "DELETE FROM items").ok
    assert not execute_read_only(database, "SELECT 1; DELETE FROM items").ok
    connection = sqlite3.connect(database)
    assert connection.execute("SELECT count(*) FROM items").fetchone()[0] == 3


def test_invalid_sql_is_reported(tmp_path):
    result = execute_read_only(make_database(tmp_path), "SELECT missing FROM items")
    assert result.ok is False
    assert result.error


def test_query_result_has_real_column_names_and_plan(tmp_path):
    result = execute_read_only(make_database(tmp_path), "SELECT count(*) AS item_count FROM items")
    assert result.ok is True
    assert result.columns == ["item_count"]
    assert result.query_plan


def test_failure_types_are_explicit(tmp_path):
    database = make_database(tmp_path)
    unknown = execute_read_only(database, "SELECT * FROM missing")
    syntax = execute_read_only(database, "SELECT FROM items")
    valid = execute_read_only(database, "SELECT name FROM items")
    assert classify_failure("", unknown, False) == "empty_output"
    assert classify_failure("SELECT * FROM missing", unknown, False) == "unknown_table"
    assert classify_failure("SELECT FROM items", syntax, False) == "syntax_error"
    assert classify_failure("SELECT name FROM items", valid, False) == "wrong_result"


def test_malformed_utf8_is_decoded_deterministically(tmp_path):
    database = tmp_path / "legacy.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE names(value TEXT)")
    connection.execute("INSERT INTO names VALUES (CAST(X'626164FF6E616D65' AS TEXT))")
    connection.commit()
    connection.close()

    result = execute_read_only(database, "SELECT value FROM names")
    assert result.ok is True
    assert result.rows == [("bad\ufffdname",)]
    score = score_prediction(database, "SELECT value FROM names", "SELECT value FROM names")
    assert score["correct"] is True


def test_statistics_are_bounded_and_paired():
    low, high = bootstrap_accuracy_ci([True, True, False, False], samples=1000, seed=1)
    assert 0 <= low <= high <= 1
    result = mcnemar_exact([True, True, False], [False, True, True])
    assert result["a_only"] == 1
    assert result["b_only"] == 1
    assert result["p_value"] == 1.0


def test_sql_exact_match_normalization():
    assert normalize_sql(" SELECT  *  FROM T; ") == normalize_sql("select * from t")
    assert normalize_sql("SELECT a FROM t") != normalize_sql("SELECT b FROM t")
