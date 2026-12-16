"""LLM provider interface. The agent only uses these two methods, so swapping Groq for
Databricks Foundation Model APIs (Phase 6) means adding one class here."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...
    def structured(self, system: str, user: str, schema: type[T]) -> T: ...


class LangChainLLM:
    """Wraps any LangChain chat model (ChatGroq today, ChatDatabricks later)."""

    def __init__(self, chat_model):
        self._model = chat_model

    def complete(self, system: str, user: str) -> str:
        return self._model.invoke([("system", system), ("user", user)]).content

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        return self._model.with_structured_output(schema).invoke(
            [("system", system), ("user", user)]
        )


def get_llm() -> LLM:
    from config import get_settings

    s = get_settings()
    if s.llm_provider == "groq":
        if not s.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env")
        from langchain_groq import ChatGroq

        return LangChainLLM(
            ChatGroq(model=s.llm_model, api_key=s.groq_api_key, temperature=0, max_retries=3)
        )
    raise ValueError(f"Unknown LLM provider: {s.llm_provider!r}")
