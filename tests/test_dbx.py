"""Databricks backends, tested offline against fakes shaped like the SDK's responses."""

import json
from types import SimpleNamespace as NS

import pytest

from agent.hr_db import DATABRICKS, create_hr_db
from agent.tools import MAX_ROWS, SQLError
from dbx.load import (
    CHUNKS_TABLE,
    chunk_records,
    expected_counts,
    load_all,
    table_statements,
)
from dbx.sql import DatabricksSQL
from dbx.vector_index import DatabricksVectorIndex, page_intro_chunks
from retrieval.hybrid import HybridRetriever
from retrieval.page_context import PageSummaries

# --- fakes ----------------------------------------------------------------------------------


def _response(state="SUCCEEDED", columns=(), rows=None, error=None, sid="s1"):
    return NS(
        statement_id=sid,
        status=NS(state=NS(value=state), error=NS(message=error) if error else None),
        manifest=NS(schema=NS(columns=[NS(name=n, type_name=NS(value=t)) for n, t in columns])),
        result=NS(data_array=rows),
    )


class FakeStatements:
    """statement_execution API: returns queued responses, records what it was asked."""

    def __init__(self, *responses, later=()):
        self.responses = list(responses)
        self.later = list(later)  # returned by get_statement (polling)
        self.calls = []
        self.polled = 0

    def execute_statement(self, statement, warehouse_id, **kw):
        self.calls.append((statement, warehouse_id, kw))
        return self.responses.pop(0) if self.responses else _response()

    def get_statement(self, statement_id):
        self.polled += 1
        return self.later.pop(0)

    def cancel_execution(self, statement_id):
        pass


def make_sql(*responses, later=()):
    api = FakeStatements(*responses, later=later)
    return DatabricksSQL(NS(statement_execution=api), "wh1", "cat", "sch", poll_seconds=0), api


# --- SQL warehouse --------------------------------------------------------------------------


def test_query_converts_types_and_uses_project_schema():
    sql, api = make_sql(_response(columns=[("name", "STRING"), ("n", "LONG"), ("d", "DOUBLE")],
                                  rows=[["Engineering", "8", "5.5"], ["People", None, None]]))
    out = sql.query("SELECT 1")
    assert out == {"columns": ["name", "n", "d"],
                   "rows": [["Engineering", 8, 5.5], ["People", None, None]]}
    _, warehouse, kw = api.calls[0]
    assert warehouse == "wh1" and kw["catalog"] == "cat" and kw["schema"] == "sch"


def test_agent_tool_rejects_writes_before_reaching_databricks():
    sql, api = make_sql()
    with pytest.raises(SQLError):
        sql("DELETE FROM employees")
    assert api.calls == []


def test_agent_tool_caps_rows():
    rows = [[str(i)] for i in range(MAX_ROWS + 1)]
    sql, api = make_sql(_response(columns=[("id", "INT")], rows=rows))
    out = sql("SELECT id FROM employees")
    assert len(out["rows"]) == MAX_ROWS and out["truncated"]
    assert api.calls[0][2]["row_limit"] == MAX_ROWS + 1


def test_waits_for_a_slow_warehouse():
    sql, api = make_sql(_response(state="PENDING"),
                        later=[_response(state="RUNNING"),
                               _response(columns=[("n", "INT")], rows=[["3"]])])
    assert sql.query("SELECT 3")["rows"] == [[3]]
    assert api.polled == 2


def test_failed_statement_raises_sql_error_with_message():
    sql, _ = make_sql(_response(state="FAILED", error="TABLE_OR_VIEW_NOT_FOUND"))
    with pytest.raises(SQLError, match="TABLE_OR_VIEW_NOT_FOUND"):
        sql("SELECT * FROM nope")


# --- Delta load -----------------------------------------------------------------------------


@pytest.fixture
def local_data(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    rows = [{"id": f"c{i}", "text": f"Page {i // 2}\n\nbody {i}",
             "metadata": {"doc_id": f"handbook/p{i // 2}.md", "title": f"Page {i // 2}",
                          "section": "S", "url": f"https://x/{i}", "chunk_index": i % 2}}
            for i in range(4)]
    chunks.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    db = create_hr_db(tmp_path / "hr.db")
    return chunks, db


def test_chunk_records_flatten_metadata(local_data):
    recs = chunk_records(local_data[0])
    assert len(recs) == 4
    assert recs[1] == {"id": "c1", "text": "Page 0\n\nbody 1", "doc_id": "handbook/p0.md",
                       "title": "Page 0", "section": "S", "url": "https://x/1",
                       "chunk_index": 1}


def test_chunks_table_has_change_data_feed_and_keeps_its_identity():
    create, insert = table_statements("cat", "sch", CHUNKS_TABLE)
    assert "delta.enableChangeDataFeed = true" in create  # required by Delta Sync indexes
    assert create.startswith("CREATE TABLE IF NOT EXISTS cat.sch.handbook_chunks")
    assert insert.startswith("INSERT OVERWRITE cat.sch.handbook_chunks")  # not CREATE OR REPLACE
    assert "read_files('/Volumes/cat/sch/raw/handbook_chunks.jsonl'" in insert
    assert "CAST(chunk_index AS INT) AS chunk_index" in insert


def test_load_all_uploads_every_table_and_matches_local_counts(local_data):
    chunks, db = local_data
    uploads = {}
    w = NS(files=NS(upload=lambda path, f, overwrite: uploads.__setitem__(path, f.read())))
    sql, api = make_sql()
    counts = load_all(w, sql, "cat", "sch", chunks, db, log=lambda _: None)
    assert counts == expected_counts(chunks, db)
    assert counts[CHUNKS_TABLE] == 4 and counts["employees"] == 60
    assert set(uploads) == {f"/Volumes/cat/sch/raw/{t}.jsonl"
                            for t in (CHUNKS_TABLE, "departments", "employees", "pto")}
    first = json.loads(uploads["/Volumes/cat/sch/raw/employees.jsonl"].splitlines()[0])
    assert {"name", "manager_id", "start_date"} <= set(first)
    statements = [c[0] for c in api.calls]
    assert statements[:2] == ["CREATE SCHEMA IF NOT EXISTS cat.sch",
                              "CREATE VOLUME IF NOT EXISTS cat.sch.raw"]


# --- Vector Search --------------------------------------------------------------------------


class FakeIndexes:
    def __init__(self, rows):
        self.rows = rows
        self.kw = None

    def query_index(self, name, columns, **kw):
        self.kw = {"name": name, "columns": columns, **kw}
        cols = [*columns, "score"]
        return NS(manifest=NS(columns=[NS(name=c) for c in cols]),
                  result=NS(data_array=self.rows))


def _vs_row(i, doc, idx, score):
    return [f"c{i}", f"Title > S\n\nchunk {i}", doc, "Title", "S", f"https://x/{i}", idx, score]


def test_vector_index_runs_hybrid_query_and_returns_chunks():
    fake = FakeIndexes([_vs_row(1, "handbook/a.md", 2.0, 0.9)])
    hits = DatabricksVectorIndex(NS(vector_search_indexes=fake), "cat.sch.idx").query("q", k=7)
    assert fake.kw["query_type"] == "HYBRID" and fake.kw["num_results"] == 7
    assert fake.kw["query_text"] == "q" and fake.kw["name"] == "cat.sch.idx"
    assert hits == [{"id": "c1", "text": "Title > S\n\nchunk 1",
                     "metadata": {"doc_id": "handbook/a.md", "title": "Title", "section": "S",
                                  "url": "https://x/1", "chunk_index": 2},
                     "score": 0.9}]


def test_databricks_retriever_keeps_rerank_and_page_context():
    """Vector Search slots into the existing retriever: multi-query search and page intros
    work the same as locally (doc_id kept, so retrieval metrics still score correctly)."""
    fake = FakeIndexes([_vs_row(1, "handbook/a.md", 3, 0.8), _vs_row(2, "handbook/b.md", 0, 0.7)])
    intro_sql, _ = make_sql(_response(
        columns=[("id", "STRING"), ("text", "STRING"), ("doc_id", "STRING"),
                 ("chunk_index", "INT")],
        rows=[["c0", "A\n\nIntro of page A", "handbook/a.md", "0"],
              ["c2", "B\n\nIntro of page B", "handbook/b.md", "0"]]))
    retriever = HybridRetriever(
        DatabricksVectorIndex(NS(vector_search_indexes=fake), "idx"), bm25=None, mode="vector",
        pages=PageSummaries(page_intro_chunks(intro_sql)),
    )
    out = retriever.retrieve_multi(["q1", "q2"], k=5)
    assert [r["metadata"]["doc_id"] for r in out] == ["handbook/a.md", "handbook/b.md"]
    assert out[0]["page_summary"] == "Intro of page A"
    assert "page_summary" not in out[1]  # c2 is page B's intro itself


def test_hybrid_retriever_needs_bm25_unless_vector_mode():
    with pytest.raises(ValueError):
        HybridRetriever(DatabricksVectorIndex(None, "idx"), bm25=None)


# --- Agent wiring ---------------------------------------------------------------------------


def test_databricks_sql_prompt_uses_ilike():
    from agent import prompts
    from agent.hr_db import schema_description

    text = prompts.SQL_WRITER.format(dialect=DATABRICKS.name,
                                     schema=schema_description(DATABRICKS),
                                     like_hint=DATABRICKS.like_hint)
    assert "Databricks SQL" in text and "ILIKE" in text and "SQLite" not in text


def test_databricks_llm_uses_serving_endpoints(monkeypatch):
    from agent.llm import get_llm
    from config import get_settings

    monkeypatch.setenv("LLM_PROVIDER", "databricks")
    monkeypatch.setenv("DATABRICKS_HOST", "https://dbc-123.cloud.databricks.com/")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-test")
    monkeypatch.setenv("LLM_MODEL", "databricks-meta-llama-3-3-70b-instruct")
    get_settings.cache_clear()
    try:
        chat = get_llm()._model
        assert str(chat.openai_api_base) == "https://dbc-123.cloud.databricks.com/serving-endpoints"
        assert chat.model_name == "databricks-meta-llama-3-3-70b-instruct"
    finally:
        get_settings.cache_clear()


def test_pick_warehouse_skips_the_mlflow_managed_one():
    from types import SimpleNamespace

    from dbx.client import pick_warehouse_id

    whs = [SimpleNamespace(id="m1", name="MLflow Managed Warehouse"),
           SimpleNamespace(id="s1", name="Serverless Starter Warehouse")]
    w = SimpleNamespace(warehouses=SimpleNamespace(list=lambda: whs))
    assert pick_warehouse_id(w) == "s1"
    assert pick_warehouse_id(w, "x9") == "x9"
    only = SimpleNamespace(warehouses=SimpleNamespace(list=lambda: whs[:1]))
    assert pick_warehouse_id(only) == "m1"
