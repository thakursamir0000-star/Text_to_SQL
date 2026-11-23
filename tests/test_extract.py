import pytest

from t2sql.extract import extract_sql


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("SELECT * FROM users;", "SELECT * FROM users;"),
        ("SQL: SELECT count(*) FROM t", "SELECT count(*) FROM t"),
        ("```sql\nSELECT x FROM y;\n```", "SELECT x FROM y;"),
        (
            "Here it is:\nWITH x AS (SELECT 1) SELECT * FROM x; explanation",
            "WITH x AS (SELECT 1) SELECT * FROM x;",
        ),
        ("I cannot answer that question.", ""),
        ("```text\nnot sql\n```\n```sql\nSELECT 1;\n```", "SELECT 1;"),
        ("<|im_end|> SQL: SELECT 1", "SELECT 1"),
    ],
)
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected
