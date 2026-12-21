"""Agent tests with a scripted fake LLM: no network, no Groq quota."""

import sqlite3

import pytest

from agent.graph import Grade, RouteDecision, build_graph, cited_sources, extract_sql
from agent.hr_db import create_hr_db
from agent.tools import SQLError, sql_query, validate_sql


class FakeLLM:
    """Returns scripted structured outputs in order; complete() returns a fixed answer."""

    def __init__(self, structured_outputs, answer="Answer [1].", completions=()):
        self.queue = list(structured_outputs)
        self.completions = list(completions)  # returned first by complete(), then `answer`
        self.answer = answer
        self.calls = []

    def structured(self, system, user, schema):
        out = self.queue.pop(0)
        assert isinstance(out, schema), f"expected {schema.__name__}, got {type(out).__name__}"
        self.calls.append(schema.__name__)
        return out

    def complete(self, system, user):
        self.calls.append("complete")
        return self.completions.pop(0) if self.completions else self.answer


def _chunk(n):
    return {"id": str(n), "text": f"text {n}",
            "metadata": {"title": f"Page {n}", "section": "S", "url": f"https://x/{n}"}}


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve_multi(self, queries, k=5):
        self.calls.append(list(queries))
        return [_chunk(1), _chunk(2)]


@pytest.fixture
def db(tmp_path):
    return create_hr_db(tmp_path / "hr.db", n_employees=20)


# --- HR database + SQL tool ------------------------------------------------------------

def test_hr_db_is_consistent(db):
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM employees").fetchone()[0] == 20
    # every non-head has a manager who is the head of the same department
    bad = con.execute("""SELECT COUNT(*) FROM employees e JOIN employees m ON e.manager_id = m.id
                         WHERE e.department_id != m.department_id""").fetchone()[0]
    assert bad == 0
    assert con.execute("SELECT COUNT(*) FROM pto").fetchone()[0] == 40


def test_sql_query_returns_rows(db):
    r = sql_query(db, "SELECT name FROM employees ORDER BY id LIMIT 3")
    assert r["columns"] == ["name"] and len(r["rows"]) == 3 and not r["truncated"]


@pytest.mark.parametrize("bad", [
    "DELETE FROM employees",
    "SELECT 1; DROP TABLE employees",
    "UPDATE employees SET name='x'",
    "PRAGMA table_info(employees)",
])
def test_sql_rejects_writes(bad):
    with pytest.raises(SQLError):
        validate_sql(bad)


def test_sql_database_is_read_only_even_if_validation_missed(db):
    # mode=ro: even a write that slipped through validation can't change data
    with pytest.raises(SQLError):
        sql_query(db, "WITH x AS (SELECT 1) SELECT * FROM nonexistent_table")


# --- Citations -------------------------------------------------------------------------

def test_cited_sources_follow_answer_order_and_dedupe():
    chunks = [_chunk(1), _chunk(2), _chunk(1)]  # chunk 3 has the same URL as chunk 1
    sources = cited_sources("A [2]. B [1][3]. C [9].", chunks)
    assert [s["url"] for s in sources] == ["https://x/2", "https://x/1"]


# --- Graph paths -----------------------------------------------------------------------

def test_docs_path_answers_with_citations(db):
    llm = FakeLLM([RouteDecision(route="docs", search_queries=["parental leave policy"]),
                   Grade(sufficient=True)], answer="You get leave [1].")
    retriever = FakeRetriever()
    out = build_graph(llm, retriever, db).invoke({"question": "baby is born?"})
    assert out["answer"] == "You get leave [1]."
    assert out["sources"][0]["url"] == "https://x/1"
    assert out["tools_used"] == ["search_docs"]
    assert retriever.calls == [["baby is born?", "parental leave policy"]]


def test_unsupported_details_trigger_one_revision(db):
    # FakeRetriever chunks contain only "text 1" / "text 2": "SEON" and "40" are invented
    llm = FakeLLM([RouteDecision(route="docs"), Grade(sufficient=True)],
                  completions=["Contact the SEON team within 40 days [1].",
                               "Contact the team described in [1]."])
    out = build_graph(llm, FakeRetriever(), db).invoke({"question": "Who do I contact?"})
    assert out["answer"] == "Contact the team described in [1]."
    assert out["unsupported"] == []
    assert any("unsupported: SEON, 40" in s for s in out["steps"])
    assert llm.calls.count("complete") == 2  # answer + one revision


def test_grounded_answer_is_not_revised(db):
    llm = FakeLLM([RouteDecision(route="docs"), Grade(sufficient=True)], answer="See [1].")
    out = build_graph(llm, FakeRetriever(), db).invoke({"question": "q"})
    assert llm.calls.count("complete") == 1
    assert "verify -> grounded" in out["steps"]


def test_insufficient_context_triggers_one_rewrite(db):
    llm = FakeLLM([RouteDecision(route="docs"),
                   Grade(sufficient=False, better_query="operating principles"),
                   Grade(sufficient=False, better_query="ignored: retry limit reached")])
    retriever = FakeRetriever()
    out = build_graph(llm, retriever, db).invoke({"question": "company values?"})
    assert len(retriever.calls) == 2
    assert retriever.calls[1][-1] == "operating principles"
    assert out["tools_used"] == ["search_docs", "search_docs"]
    assert "answer" in out


def test_sql_path_runs_query_and_cites_database(db):
    llm = FakeLLM([RouteDecision(route="sql")], answer="20 [HR database]",
                  completions=["```sql\nSELECT COUNT(*) AS n FROM employees\n```"])
    out = build_graph(llm, FakeRetriever(), db).invoke({"question": "How many employees?"})
    assert out["sql_result"]["rows"] == [[20]]
    assert out["tools_used"] == ["sql_query"]
    assert out["sources"][0]["title"].startswith("HR database")


def test_sql_path_can_run_on_any_backend():
    """The Databricks SQL warehouse plugs in as a function; the prompt names its dialect."""
    from agent.hr_db import DATABRICKS

    ran, prompts_seen = [], []
    llm = FakeLLM([RouteDecision(route="sql")], answer="8 people [HR database]",
                  completions=["```sql\nSELECT COUNT(*) FROM employees\n```"])
    original = llm.complete
    llm.complete = lambda system, user: prompts_seen.append(system) or original(system, user)

    def runner(sql):
        ran.append(sql)
        return {"columns": ["n"], "rows": [[8]], "truncated": False}

    out = build_graph(llm, FakeRetriever(), runner, DATABRICKS).invoke(
        {"question": "How many in Engineering?"})
    assert ran == ["SELECT COUNT(*) FROM employees"]
    assert out["sql_result"]["rows"] == [[8]]
    assert "Databricks SQL" in prompts_seen[0] and "ILIKE" in prompts_seen[0]


def test_sql_error_is_fed_back_for_one_retry(db):
    llm = FakeLLM([RouteDecision(route="sql")],
                  completions=["SELECT nme FROM employees",            # typo -> error
                               "```sql\nSELECT name FROM employees LIMIT 1;\n```"])
    out = build_graph(llm, FakeRetriever(), db).invoke({"question": "Any employee?"})
    assert len(out["sql_result"]["rows"]) == 1
    assert any("failed" in s for s in out["steps"])


def test_clarify_path_asks_instead_of_guessing(db):
    llm = FakeLLM([RouteDecision(route="clarify", clarifying_question="What is your name?")])
    out = build_graph(llm, FakeRetriever(), db).invoke({"question": "How much PTO do I have?"})
    assert out["answer"] == "What is your name?"
    assert out["tools_used"] == ["ask_clarification"]
    assert llm.calls == ["RouteDecision"]  # no search, no SQL, no answer call


def test_extract_sql_handles_code_blocks_and_plain_text():
    assert extract_sql("Here:\n```sql\nSELECT 1\n```\nDone") == "SELECT 1"
    assert extract_sql("```\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql("  SELECT 3  ") == "SELECT 3"