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

    data_dir: Path = Path("data")
    chroma_dir: Path = Path("chroma")
    sqlite_path: Path = Path("data/hr.db")

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"

    databricks_host: str = ""
    databricks_token: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
