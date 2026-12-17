"""Streamlit UI test with a fake agent: no browser, no LLM calls."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


class FakeAgent:
    def __init__(self, result):
        self.result = result

    def invoke(self, state):
        return {**self.result, "question": state["question"]}


@pytest.fixture
def app(monkeypatch):
    def make(result):
        import streamlit as st

        import agent.graph

        st.cache_resource.clear()  # the app caches its agent; each test needs its own fake
        monkeypatch.setattr(agent.graph, "build_agent", lambda: FakeAgent(result))
        at = AppTest.from_file(APP, default_timeout=30)
        at.run()
        return at
    return make


DOCS_RESULT = {
    "answer": "You get 16 weeks of paid leave [1].",
    "sources": [{"n": 1, "title": "Benefits", "section": "Parental Leave",
                 "url": "https://handbook.gitlab.com/x/#parental-leave"}],
    "tools_used": ["search_docs"],
    "steps": ["route -> docs", "verify -> grounded"],
    "unsupported": [],
}


def test_docs_answer_shows_sources_and_steps(app):
    at = app(DOCS_RESULT)
    at.chat_input[0].set_value("baby leave?").run()
    text = " ".join(m.value for m in at.markdown)
    assert "16 weeks" in text
    assert "[Benefits › Parental Leave](https://handbook.gitlab.com/x/#parental-leave)" in text
    assert "Handbook search" in at.expander[0].label
    assert not at.exception


def test_unsupported_details_show_a_warning(app):
    at = app({**DOCS_RESULT, "unsupported": ["SEON"]})
    at.chat_input[0].set_value("incident?").run()
    assert "SEON" in at.warning[0].value


def test_example_button_asks_the_question(app):
    at = app({**DOCS_RESULT, "answer": "Clarify: what is your name?", "sources": [],
              "tools_used": ["ask_clarification"]})
    at.button[0].click().run()
    assert any("Clarify" in m.value for m in at.markdown)
