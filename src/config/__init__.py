"""Application settings, loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "groq"
    groq_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"

    embedding_provider: str = "local"

    data_dir: Path = Path("data")
    chroma_dir: Path = Path("chroma")
    sqlite_path: Path = Path("data/hr.db")

    mlflow_tracking_uri: str = "mlruns"

    databricks_host: str = ""
    databricks_token: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
