from t2sql.data import Example
from t2sql.portfolio import example_id, select_database_stratified


def test_portfolio_example_ids_are_stable():
    example = Example("question", "SELECT 1", "database")
    assert example_id(example) == example_id(example)
    assert example_id(example) != example_id(Example("other", "SELECT 1", "database"))


def test_stratified_selection_spreads_databases():
    examples = [
        Example(f"q{i}", "SELECT 1", db_id)
        for db_id in ("a", "b", "c")
        for i in range(4)
    ]
    selected, indices = select_database_stratified(examples, 6, seed=42)
    assert len(indices) == len(set(indices)) == 6
    assert {row.db_id for row in selected} == {"a", "b", "c"}
