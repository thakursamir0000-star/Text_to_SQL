from t2sql.data import Example


def test_portfolio_example_ids_are_stable():
    from scripts.make_portfolio_split import example_id

    example = Example("question", "SELECT 1", "database")
    assert example_id(example) == example_id(example)
    assert example_id(example) != example_id(Example("other", "SELECT 1", "database"))
