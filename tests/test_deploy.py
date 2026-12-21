"""Tests for the deployment helpers (no Databricks calls)."""

from types import SimpleNamespace

import pytest

from config import Settings
from dbx import deploy


def _settings(**kw):
    return Settings(_env_file=None, llm_provider="deepinfra", llm_model="Qwen/Qwen3.8-27B",
                    deepinfra_api_key="secret-value", **kw)


def test_serving_env_uses_secret_reference_not_the_key():
    env = deploy.serving_env(_settings(), "wh123")
    assert env["DEEPINFRA_API_KEY"] == "{{secrets/agentic-rag/deepinfra_api_key}}"
    assert "secret-value" not in env.values()
    assert env["RETRIEVAL_PROVIDER"] == env["SQL_PROVIDER"] == "databricks"
    assert env["DATABRICKS_WAREHOUSE_ID"] == "wh123"
    assert env["LLM_MODEL"] == "Qwen/Qwen3.8-27B"
    assert env["RERANKER_CACHE_DIR"] == "/tmp/reranker"
    assert not any(k.startswith("DATABRICKS_TOKEN") or k == "DATABRICKS_HOST" for k in env)


def test_unsupported_llm_provider_is_rejected():
    with pytest.raises(ValueError, match="not supported"):
        deploy.llm_key(Settings(_env_file=None, llm_provider="databricks"))


def test_resources_cover_index_warehouse_and_tables():
    res = deploy.model_resources(_settings(), "wh123")
    names = {r.name for r in res}
    assert "workspace.agentic_rag.handbook_chunks_index" in names
    assert "wh123" in names
    assert {f"workspace.agentic_rag.{t}" for t in
            ["handbook_chunks", "departments", "employees", "pto"]} <= names


def test_pip_requirements_are_pinned():
    reqs = deploy.pip_requirements()
    assert all("==" in r for r in reqs)
    assert any(r.startswith("mlflow==") for r in reqs)


def test_registered_name_is_in_project_schema():
    assert deploy.registered_name(_settings()) == "workspace.agentic_rag.handbook_agent"


class _FakeSecrets:
    def __init__(self, scopes=()):
        self.scopes = list(scopes)
        self.put = []

    def list_scopes(self):
        return [SimpleNamespace(name=n) for n in self.scopes]

    def create_scope(self, name):
        self.scopes.append(name)

    def put_secret(self, scope, key, string_value):
        self.put.append((scope, key, string_value))


def test_store_secret_creates_scope_once_and_does_not_log_the_key():
    secrets = _FakeSecrets()
    logs = []
    w = SimpleNamespace(secrets=secrets)
    deploy.store_secret(w, _settings(), log=logs.append)
    deploy.store_secret(w, _settings(), log=logs.append)
    assert secrets.scopes == ["agentic-rag"]
    assert secrets.put[-1] == ("agentic-rag", "deepinfra_api_key", "secret-value")
    assert not any("secret-value" in line for line in logs)


def test_store_secret_needs_the_key():
    s = Settings(_env_file=None, llm_provider="deepinfra", deepinfra_api_key="")
    with pytest.raises(RuntimeError, match="DEEPINFRA_API_KEY"):
        deploy.store_secret(SimpleNamespace(secrets=_FakeSecrets()), s)


def test_code_paths_exist():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for p in deploy.CODE_PATHS:
        assert (root / p).exists(), p
