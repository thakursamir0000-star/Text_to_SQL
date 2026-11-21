from t2sql.data import Example, split_train_validation


def test_split_is_by_database_and_deterministic():
    examples = [
        Example(f"q-{db}-{index}", "SELECT 1", db)
        for db in ["a", "b", "c", "d", "e"]
        for index in range(2)
    ]
    train, validation, validation_ids = split_train_validation(examples, 0.2, seed=7)
    assert {x.db_id for x in train}.isdisjoint({x.db_id for x in validation})
    assert {x.db_id for x in validation} == validation_ids
    assert split_train_validation(examples, 0.2, seed=7)[2] == validation_ids
