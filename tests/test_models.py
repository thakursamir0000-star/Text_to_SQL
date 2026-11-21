from t2sql.models import local_model_from_env


def test_local_model_environment(monkeypatch):
    monkeypatch.setenv("T2SQL_API_BASE", "http://localhost:9999/v1")
    monkeypatch.setenv("T2SQL_API_MODEL", "test-model")
    model = local_model_from_env()
    assert model.url == "http://localhost:9999/v1/chat/completions"
    assert model.model == "test-model"
