"""The LangGraph agent.

    START -> route --docs--> search_docs -> grade --enough--> answer_docs -> verify -> END
               |                  ^          |                  (revise once if unsupported)
               |                  +- rewrite <+ (not enough, max 1 retry)
               +--sql----> sql_query -> answer_sql -> END
               +--clarify-> clarify -> END
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent import prompts
from agent.hr_db import SQLITE, SQLDialect, schema_description
from agent.llm import LLM
from agent.tools import SQLError, ask_clarification, search_docs, sql_query
from agent.verify import find_unsupported

MAX_SEARCHES = 2  # first search + one retry with a rewritten query


# --- Structured LLM outputs ---------------------------------------------------------------

class RouteDecision(BaseModel):
    route: Literal["docs", "sql", "clarify"]
    search_queries: list[str] = Field(
        default_factory=list, description="2-3 rephrasings in handbook vocabulary (docs only)"
    )
    clarifying_question: str = Field(default="", description="only for the clarify route")


class Grade(BaseModel):
    sufficient: bool
    better_query: str = Field(default="", description="new search query if not sufficient")


def extract_sql(text: str) -> str:
    """Pull the query out of an LLM reply: a ```sql block if present, else the whole text.
    Models write SQL in code blocks naturally; forcing a JSON field fails more often."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


# --- State ------------------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    question: str
    route: str
    next: str  # grader's decision: answer or retry
    queries: list[str]
    chunks: list[dict]
    searches: int
    sql: str
    sql_result: dict
    sql_error: str
    answer: str
    sources: list[dict]
    tools_used: list[str]
    steps: list[str]  # human-readable trace, shown in the UI
    unsupported: list[str]  # answer details not found in the excerpts (after one revision)


def _format_excerpts(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        head = f"[{i}] {c['metadata']['title']} > {c['metadata']['section']}"
        if c.get("page_summary"):
            head += f"\n(Page intro: {c['page_summary']})"
        parts.append(f"{head}\n{c['text']}")
    return "\n\n".join(parts)


def cited_sources(answer: str, chunks: list[dict]) -> list[dict]:
    """Sources the answer actually cites, in citation order, deduplicated by URL."""
    nums = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    seen, sources = set(), []
    for n in nums:
        if 1 <= n <= len(chunks):
            m = chunks[n - 1]["metadata"]
            if m["url"] not in seen:
                seen.add(m["url"])
                sources.append({"n": n, "title": m["title"], "section": m["section"],
                                "url": m["url"]})
    return sources


SQLRunner = Callable[[str], dict]  # SQL text -> {"columns", "rows", "truncated"}


def build_graph(llm: LLM, retriever, sql: Path | SQLRunner, dialect: SQLDialect = SQLITE):
    """`sql` is the SQLite file (local) or any function that runs a validated SELECT, such as
    the Databricks SQL warehouse runner."""
    run_query: SQLRunner = sql if callable(sql) else (lambda q, p=sql: sql_query(p, q))
    schema = schema_description(dialect)
    sql_writer = prompts.SQL_WRITER.format(dialect=dialect.name, schema=schema,
                                           like_hint=dialect.like_hint)

    def route(state: AgentState) -> AgentState:
        d = llm.structured(prompts.ROUTER.format(schema=schema), state["question"], RouteDecision)
        out: AgentState = {"route": d.route, "steps": [f"route -> {d.route}"], "searches": 0,
                           "tools_used": []}
        if d.route == "docs":
            out["queries"] = [state["question"], *d.search_queries[:3]]
        if d.route == "clarify":
            out["answer"] = d.clarifying_question or "Could you give me a bit more detail?"
        return out

    def do_search(state: AgentState) -> AgentState:
        chunks = search_docs(retriever, state["queries"])
        return {
            "chunks": chunks,
            "searches": state.get("searches", 0) + 1,
            "tools_used": [*state.get("tools_used", []), "search_docs"],
            "steps": [*state["steps"], f"search_docs({state['queries']}) -> {len(chunks)} chunks"],
        }

    def grade(state: AgentState) -> AgentState:
        g = llm.structured(
            prompts.GRADER,
            f"Question: {state['question']}\n\nExcerpts:\n{_format_excerpts(state['chunks'])}",
            Grade,
        )
        steps = [*state["steps"], f"grade -> {'enough' if g.sufficient else 'not enough'}"]
        if g.sufficient or state["searches"] >= MAX_SEARCHES or not g.better_query:
            return {"steps": steps, "next": "answer"}
        return {"steps": [*steps, f"rewrite -> {g.better_query!r}"], "next": "retry",
                "queries": [*state["queries"], g.better_query]}

    def answer_docs(state: AgentState) -> AgentState:
        chunks = state["chunks"]
        text = llm.complete(
            prompts.ANSWER_DOCS,
            f"Question: {state['question']}\n\nExcerpts:\n{_format_excerpts(chunks)}",
        )
        return {"answer": text, "sources": cited_sources(text, chunks),
                "steps": [*state["steps"], "answer_docs"]}

    def verify(state: AgentState) -> AgentState:
        """Check the answer's acronyms, quotes, numbers, emails and links against the excerpts.
        If any are missing, ask for one revision, then check again."""
        chunks = state["chunks"]
        excerpts = _format_excerpts(chunks)
        issues = find_unsupported(state["answer"], excerpts)
        if not issues:
            return {"unsupported": [], "steps": [*state["steps"], "verify -> grounded"]}
        steps = [*state["steps"], f"verify -> unsupported: {', '.join(issues)}"]
        revised = llm.complete(
            prompts.ANSWER_DOCS,
            f"Question: {state['question']}\n\nExcerpts:\n{excerpts}\n\n"
            f"Previous answer:\n{state['answer']}\n\n"
            + prompts.REVISE.format(issues="\n".join(f"- {i}" for i in issues)),
        )
        remaining = find_unsupported(revised, excerpts)
        steps.append("revise -> " + (f"still unsupported: {', '.join(remaining)}"
                                     if remaining else "grounded"))
        return {"answer": revised, "sources": cited_sources(revised, chunks),
                "unsupported": remaining, "steps": steps}

    def run_sql(state: AgentState) -> AgentState:
        user = state["question"]
        steps = list(state["steps"])
        for attempt in range(2):  # one retry, feeding the error back to the LLM
            sql = extract_sql(llm.complete(sql_writer, user))
            try:
                result = run_query(sql)
                steps.append(f"sql_query -> {len(result['rows'])} rows")
                return {"sql": sql, "sql_result": result, "steps": steps,
                        "tools_used": [*state.get("tools_used", []), "sql_query"]}
            except SQLError as e:
                steps.append(f"sql_query failed (attempt {attempt + 1}): {e}")
                user = f"{state['question']}\n\nPrevious query:\n{sql}\nError: {e}"
        return {"sql_error": "Could not build a valid query.", "steps": steps,
                "tools_used": [*state.get("tools_used", []), "sql_query"]}

    def answer_sql(state: AgentState) -> AgentState:
        if state.get("sql_error"):
            text = "Sorry, I couldn't look that up in the HR database. Could you rephrase it?"
        else:
            text = llm.complete(
                prompts.ANSWER_SQL,
                f"Question: {state['question']}\nSQL: {state['sql']}\n"
                f"Result: {json.dumps(state['sql_result'], default=str)}",
            )
        return {"answer": text, "sources": [{"title": "HR database (fictional)",
                                             "section": state.get("sql", ""), "url": ""}],
                "steps": [*state["steps"], "answer_sql"]}

    def clarify(state: AgentState) -> AgentState:
        return {"answer": ask_clarification(state["answer"]), "sources": [],
                "tools_used": ["ask_clarification"], "steps": [*state["steps"], "clarify"]}

    g = StateGraph(AgentState)
    for name, fn in [("route", route), ("search_docs", do_search), ("grade", grade),
                     ("answer_docs", answer_docs), ("verify", verify), ("sql_query", run_sql),
                     ("answer_sql", answer_sql), ("clarify", clarify)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", lambda s: s["route"],
                            {"docs": "search_docs", "sql": "sql_query", "clarify": "clarify"})
    g.add_edge("search_docs", "grade")
    g.add_conditional_edges("grade", lambda s: s["next"],
                            {"answer": "answer_docs", "retry": "search_docs"})
    g.add_edge("answer_docs", "verify")
    g.add_edge("verify", END)
    g.add_edge("sql_query", "answer_sql")
    g.add_edge("answer_sql", END)
    g.add_edge("clarify", END)
    return g.compile()


def build_agent(model: str | None = None, retriever=None):
    """Wire the agent with real components from settings (optionally another LLM model)."""
    from agent.llm import get_llm
    from config import get_settings
    from retrieval.hybrid import build_retriever

    s = get_settings()
    if s.mlflow_tracing:
        from tracking import enable_tracing

        enable_tracing(s)
    retriever = retriever or build_retriever()
    if s.sql_provider == "databricks":
        from agent.hr_db import DATABRICKS
        from dbx.sql import DatabricksSQL

        return build_graph(get_llm(model), retriever, DatabricksSQL.from_settings(s), DATABRICKS)
    if not s.sqlite_path.exists():
        from agent.hr_db import create_hr_db

        create_hr_db(s.sqlite_path)
    return build_graph(get_llm(model), retriever, s.sqlite_path)


def ask(agent, question: str) -> AgentState:
    return agent.invoke({"question": question})
