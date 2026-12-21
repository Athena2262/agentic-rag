import pytest
from pydantic import BaseModel

from agent.llm import LangChainLLM


class Out(BaseModel):
    ok: bool


class _Runnable:
    def __init__(self, fn):
        self.invoke = fn


class FakeChat:
    """Mimics a LangChain chat model whose tool-calling mode fails."""

    def __init__(self, tool_calling_works: bool, json_mode_works: bool = True):
        self.tool_calling_works = tool_calling_works
        self.json_mode_works = json_mode_works
        self.methods = []
        self.last_messages = None

    def with_structured_output(self, schema, method="function_calling"):
        self.methods.append(method)

        def invoke(messages):
            self.last_messages = messages
            tool_mode = method == "function_calling"
            works = self.tool_calling_works if tool_mode else self.json_mode_works
            if not works:
                raise RuntimeError(f"{method} failed")
            return schema(ok=True)

        return _Runnable(invoke)


def test_structured_uses_tool_calling_when_it_works():
    chat = FakeChat(tool_calling_works=True)
    assert LangChainLLM(chat).structured("sys", "user", Out).ok
    assert chat.methods == ["function_calling"]


def test_structured_falls_back_to_json_mode_with_schema_in_prompt():
    chat = FakeChat(tool_calling_works=False)
    assert LangChainLLM(chat).structured("sys", "user", Out).ok
    assert chat.methods == ["function_calling", "json_mode"]
    assert '"ok"' in chat.last_messages[0][1]  # schema included in the system prompt


REASONING_REPLY = [{"type": "reasoning", "summary": [{"text": "thinking..."}]},
                   {"type": "text", "text": '```json\n{"ok": true}\n```'}]


def test_message_text_keeps_only_text_blocks():
    from agent.llm import message_text

    assert message_text("  hi \n") == "hi"
    assert message_text(REASONING_REPLY) == '```json\n{"ok": true}\n```'


def test_structured_parses_plain_text_json_when_structured_modes_fail():
    """Databricks reasoning models reply in blocks that LangChain's JSON mode can't parse."""
    chat = FakeChat(tool_calling_works=False, json_mode_works=False)
    chat.invoke = lambda messages: type("Msg", (), {"content": REASONING_REPLY})()
    assert LangChainLLM(chat).structured("sys", "user", Out).ok
    assert chat.methods == ["function_calling", "json_mode"]


@pytest.fixture
def deepinfra(monkeypatch):
    from config import get_settings

    monkeypatch.setenv("LLM_PROVIDER", "deepinfra")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen3.8-27B")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_deepinfra_agent_model_has_capped_reasoning_and_timeout(deepinfra):
    from agent.llm import get_llm

    chat = get_llm()._model
    assert chat.model_name == "Qwen/Qwen3.8-27B"
    assert chat.reasoning_effort == "low"
    assert chat.max_tokens == 8000
    assert chat.request_timeout == 180


def test_deepinfra_judge_keeps_default_reasoning(deepinfra):
    from agent.llm import get_llm

    assert get_llm("openai/gpt-oss-120b")._model.reasoning_effort is None


def test_structured_raises_original_error_if_both_fail():
    chat = FakeChat(tool_calling_works=False, json_mode_works=False)
    with pytest.raises(RuntimeError, match="function_calling failed"):
        LangChainLLM(chat).structured("sys", "user", Out)
