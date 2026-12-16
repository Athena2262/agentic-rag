from config import Settings


def test_defaults(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    s = Settings(_env_file=None)
    assert s.llm_provider == "groq"
    assert s.embedding_provider == "local"


def test_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    s = Settings(_env_file=None)
    assert s.llm_model == "test-model"


def test_packages_importable():
    import agent  # noqa: F401
    import eval  # noqa: F401
    import ingest  # noqa: F401
    import retrieval  # noqa: F401
