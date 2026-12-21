"""Application settings, loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "groq"
    groq_api_key: str = ""
    deepinfra_api_key: str = ""
    deepinfra_base_url: str = "https://api.deepinfra.com/v1/openai"
    # Qwen3 "thinks" before answering; unlimited, it can reason for minutes and never answer.
    # Applied to the agent model only; the judge keeps its default reasoning.
    llm_reasoning_effort: str = "low"  # low / medium / high, or "" for the model default
    llm_max_tokens: int = 8000  # hard cap on one reply (reasoning + answer)
    llm_model: str = "qwen/qwen3.8-27b"
    judge_model: str = "openai/gpt-oss-120b"  # evaluation judge: a different model on purpose

    embedding_provider: str = "local"
    reranker_cache_dir: Path = Path("models")  # cross-encoder files (bundled when deployed)

    data_dir: Path = Path("data")
    chroma_dir: Path = Path("chroma")
    sqlite_path: Path = Path("data/hr.db")

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"  # or "databricks"
    mlflow_experiment: str = ""  # empty: agentic-rag-eval (local) or /Users/<you>/... (Databricks)
    mlflow_tracing: bool = False  # record each agent run as an MLflow trace
    mlflow_trace_location: str = ""  # Databricks catalog.schema for trace tables (default: ours)

    # Where retrieval and the HR SQL run: "local" (Chroma + BM25, SQLite) or "databricks".
    # Separate switches so each part can be moved and validated one step at a time.
    retrieval_provider: str = "local"
    sql_provider: str = "local"

    databricks_host: str = ""
    databricks_token: str = ""
    databricks_catalog: str = "workspace"
    databricks_schema: str = "agentic_rag"
    databricks_warehouse_id: str = ""  # empty: use the first SQL warehouse in the workspace
    databricks_vs_endpoint: str = "agentic-rag-vs"
    databricks_embedding_endpoint: str = "databricks-gte-large-en"

    @property
    def databricks_prefix(self) -> str:
        return f"{self.databricks_catalog}.{self.databricks_schema}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
