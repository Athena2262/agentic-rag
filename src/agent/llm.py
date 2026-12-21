"""LLM provider interface. The agent only uses these two methods, so a provider (Groq,
DeepInfra, Databricks Foundation Model APIs) is just a different chat model behind them."""

from __future__ import annotations

import json
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...
    def structured(self, system: str, user: str, schema: type[T]) -> T: ...


def message_text(content) -> str:
    """The reply text. Most providers send a string; some (e.g. Databricks reasoning models)
    send a list of blocks such as [{"type": "reasoning", ...}, {"type": "text", "text": ...}].
    Keep only the text blocks."""
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def parse_json_reply(text: str, schema: type[T]) -> T:
    """Validate the JSON object in a reply, ignoring any text or code fences around it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("No JSON object in the reply")
    return schema.model_validate_json(text[start : end + 1])


class LangChainLLM:
    """Wraps any LangChain chat model (ChatGroq, or ChatOpenAI for OpenAI-compatible APIs)."""

    def __init__(self, chat_model):
        self._model = chat_model

    def complete(self, system: str, user: str) -> str:
        return message_text(self._model.invoke([("system", system), ("user", user)]).content)

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        """Tool-calling structured output, falling back to JSON mode, then to plain text.

        Some models occasionally call a tool that doesn't exist or reply in prose, and the
        provider rejects the request. JSON mode with the schema in the prompt is a reliable
        second attempt. Last resort: ask for JSON as plain text and parse it ourselves, which
        also works for models whose replies come as reasoning + text blocks."""
        messages = [("system", system), ("user", user)]
        try:
            return self._model.with_structured_output(schema).invoke(messages)
        except Exception as first_error:  # provider errors differ; retry regardless
            json_messages = [
                ("system", f"{system}\n\nReply with only a JSON object matching this JSON "
                           f"schema:\n{json.dumps(schema.model_json_schema())}"),
                ("user", user),
            ]
            try:
                return self._model.with_structured_output(schema, method="json_mode").invoke(
                    json_messages
                )
            except Exception:
                pass
            try:
                return parse_json_reply(
                    message_text(self._model.invoke(json_messages).content), schema
                )
            except Exception:
                raise first_error from None


def get_llm(model: str | None = None) -> LLM:
    """The configured LLM; pass `model` to override it (e.g. a separate judge model)."""
    from config import get_settings

    s = get_settings()
    if s.llm_provider == "groq":
        if not s.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env")
        from langchain_groq import ChatGroq

        return LangChainLLM(
            ChatGroq(model=model or s.llm_model, api_key=s.groq_api_key, temperature=0,
                     max_retries=6)  # retries honour Groq's per-minute rate-limit waits
        )
    if s.llm_provider == "deepinfra":
        if not s.deepinfra_api_key:
            raise RuntimeError("DEEPINFRA_API_KEY is not set. Add it to .env")
        from langchain_openai import ChatOpenAI

        name = model or s.llm_model
        effort = s.llm_reasoning_effort if name != s.judge_model else ""
        # DeepInfra serves an OpenAI-compatible API, so the OpenAI client works with a base URL.
        return LangChainLLM(
            ChatOpenAI(model=name, api_key=s.deepinfra_api_key,
                       base_url=s.deepinfra_base_url, temperature=0, max_retries=6,
                       timeout=180,  # without a timeout a stalled request hangs forever
                       max_tokens=s.llm_max_tokens,
                       reasoning_effort=effort or None)
        )
    if s.llm_provider == "databricks":
        if not s.databricks_host or not s.databricks_token:
            raise RuntimeError("Set DATABRICKS_HOST and DATABRICKS_TOKEN in .env")
        from langchain_openai import ChatOpenAI

        # Model Serving endpoints (Foundation Model APIs) are OpenAI-compatible too; the
        # model name is the serving endpoint's name, e.g. databricks-meta-llama-3-3-70b-instruct.
        return LangChainLLM(
            ChatOpenAI(model=model or s.llm_model, api_key=s.databricks_token,
                       base_url=f"{s.databricks_host.rstrip('/')}/serving-endpoints",
                       temperature=0, max_retries=6, timeout=180,
                       max_tokens=s.llm_max_tokens)
        )
    raise ValueError(f"Unknown LLM provider: {s.llm_provider!r}")
