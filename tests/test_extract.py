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
    ],
)
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected
