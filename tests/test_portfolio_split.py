from t2sql.data import Example
from t2sql.portfolio import example_id


def test_portfolio_example_ids_are_stable():
    example = Example("question", "SELECT 1", "database")
    assert example_id(example) == example_id(example)
    assert example_id(example) != example_id(Example("other", "SELECT 1", "database"))
