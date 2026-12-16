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


def test_structured_raises_original_error_if_both_fail():
    chat = FakeChat(tool_calling_works=False, json_mode_works=False)
    with pytest.raises(RuntimeError, match="function_calling failed"):
        LangChainLLM(chat).structured("sys", "user", Out)
