"""The ResponsesAgent wrapper and its MLflow trace, with a fake graph (no LLM, no network)."""

import mlflow
import pytest
from mlflow.types.responses import ResponsesAgentRequest

from agent.responses_agent import HandbookAgent, format_answer, latest_user_message
from agent.tools import search_docs

CHUNKS = [{"id": "c1", "text": "Email panic@gitlab.com", "score": 0.9,
           "metadata": {"doc_id": "handbook/a.md", "title": "Acceptable Use", "section": "Lost",
                        "url": "https://x/a#lost", "chunk_index": 3}}]


class FakeRetriever:
    def retrieve_multi(self, queries, k=10):
        return CHUNKS


class FakeGraph:
    """Stands in for the compiled LangGraph agent; searches like the real docs path does."""

    def __init__(self):
        self.questions = []

    def invoke(self, state):
        self.questions.append(state["question"])
        chunks = search_docs(FakeRetriever(), [state["question"], "lost device"])
        return {"route": "docs", "answer": "Email panic@gitlab.com [1].",
                "sources": [{"n": 1, **{k: chunks[0]["metadata"][k]
                                        for k in ("title", "section", "url")}}],
                "steps": ["route -> docs", "search_docs -> 1 chunks"],
                "tools_used": ["search_docs"], "unsupported": []}


@pytest.fixture(autouse=True)
def local_store(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'traces.db').as_posix()}")
    mlflow.set_experiment("test-traces")
    yield
    mlflow.set_tracking_uri(None)


def _request(*messages):
    return ResponsesAgentRequest(input=list(messages))


def test_latest_user_message_handles_text_parts_and_history():
    req = _request({"role": "user", "content": "first"},
                   {"role": "assistant", "content": "ok"},
                   {"role": "user", "content": [{"type": "input_text", "text": "lost laptop?"}]})
    assert latest_user_message(req) == "lost laptop?"
    with pytest.raises(ValueError):
        latest_user_message(_request({"role": "assistant", "content": "hi"}))


def test_predict_returns_answer_with_sources_and_details():
    graph = FakeGraph()
    resp = HandbookAgent(graph).predict(_request({"role": "user", "content": "Lost laptop?"}))
    assert graph.questions == ["Lost laptop?"]
    text = resp.output[0].content[0]["text"]
    assert text.startswith("Email panic@gitlab.com [1].")
    assert "- [1] [Acceptable Use › Lost](https://x/a#lost)" in text
    assert resp.custom_outputs["route"] == "docs"
    assert resp.custom_outputs["tools_used"] == ["search_docs"]


def test_format_answer_flags_unsupported_details():
    out = format_answer({"answer": "Contact SEON.", "unsupported": ["SEON"], "sources": []})
    assert "⚠" in out and "SEON" in out


def _traces():
    mlflow.flush_trace_async_logging()  # traces are written in the background
    return mlflow.search_traces(return_type="list")


def test_trace_has_agent_root_and_retriever_span_with_chunks():
    HandbookAgent(FakeGraph()).predict(_request({"role": "user", "content": "Lost laptop?"}))
    (trace,) = _traces()
    root = next(s for s in trace.data.spans if s.parent_id is None)
    retriever = next(s for s in trace.data.spans if s.name == "search_docs")
    assert root.span_type == "AGENT"
    assert retriever.span_type == "RETRIEVER"
    assert retriever.parent_id == root.span_id
    assert retriever.inputs["queries"] == ["Lost laptop?", "lost device"]
    assert retriever.outputs[0]["page_content"] == "Email panic@gitlab.com"
    assert retriever.outputs[0]["metadata"]["doc_id"] == "handbook/a.md"


def test_search_outside_a_trace_records_nothing():
    assert search_docs(FakeRetriever(), ["q"]) == CHUNKS
    assert _traces() == []



def test_pickled_agent_drops_the_built_graph():
    import pickle

    from agent.responses_agent import HandbookAgent

    restored = pickle.loads(pickle.dumps(HandbookAgent(graph="built graph")))
    assert restored._graph is None
