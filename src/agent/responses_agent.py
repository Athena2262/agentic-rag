"""The agent behind MLflow's ResponsesAgent interface (Mosaic AI Agent Framework).

ResponsesAgent is the standard shape Databricks expects from an agent: it takes an
OpenAI-Responses-style request (a list of chat messages) and returns output items. Wrapping
our LangGraph agent in it is what lets MLflow log, register and deploy it to Model Serving,
where the Review App and the AI Playground can talk to it.

    request {"input": [{"role": "user", "content": "..."}]}
        -> latest user message -> LangGraph agent (route, search/SQL/clarify, verify)
        -> one text output item: answer + numbered sources
        -> custom_outputs: route, steps, sources, sql, unsupported details

The agent answers one question at a time: earlier messages are not used yet.
"""

from __future__ import annotations

import uuid

from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse


def _text_of(content) -> str:
    """Message content is a string or a list of parts like {"type": "input_text", "text": ..}."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


def latest_user_message(request: ResponsesAgentRequest) -> str:
    for item in reversed(request.input):
        data = item if isinstance(item, dict) else item.model_dump()
        if data.get("role") == "user":
            text = _text_of(data.get("content")).strip()
            if text:
                return text
    raise ValueError("The request has no user message")


def format_answer(result: dict) -> str:
    """The answer followed by its sources as markdown links, ready for a chat window."""
    text = result.get("answer", "").strip()
    if result.get("unsupported"):
        text += ("\n\n> ⚠ Not found in the sources, check before relying on it: "
                 + ", ".join(result["unsupported"]))
    sources = [s for s in result.get("sources", []) if s.get("url")]
    if sources:
        lines = []
        for src in sources:
            label = f"[{src['n']}] " if "n" in src else ""
            where = f"{src['title']} › {src['section']}" if src.get("section") else src["title"]
            lines.append(f"- {label}[{where}]({src['url']})")
        text += "\n\n**Sources**\n" + "\n".join(lines)
    return text


class HandbookAgent(ResponsesAgent):
    """`graph` is a compiled agent; by default it is built from settings on first use, so
    loading the model (e.g. in a serving container) stays fast."""

    def __init__(self, graph=None):
        self._graph = graph

    def __getstate__(self):
        """When MLflow saves the agent it saves only the class, never a built graph (which
        holds clients and thread locks): wherever it is loaded, it builds its own."""
        return {**self.__dict__, "_graph": None}

    @property
    def graph(self):
        if self._graph is None:
            from agent.graph import build_agent

            self._graph = build_agent()
        return self._graph

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """One chat turn. ResponsesAgent traces this automatically (the trace's root span)."""
        question = latest_user_message(request)
        result = self.graph.invoke({"question": question})
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(format_answer(result), id=str(uuid.uuid4()))],
            custom_outputs={
                "route": result.get("route"),
                "steps": result.get("steps", []),
                "tools_used": result.get("tools_used", []),
                "sources": result.get("sources", []),
                "sql": result.get("sql"),
                "unsupported": result.get("unsupported", []),
            },
        )
