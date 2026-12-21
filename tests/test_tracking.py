"""MLflow store selection and copying runs between stores (two local stores stand in for
local -> Databricks, so the test needs no workspace)."""

import pytest

from config import Settings
from eval.run import log_to_mlflow
from eval.sync import SYNC_TAG, local_runs, sync_runs, table_rows
from tracking import EXPERIMENT, experiment_name, use_tracking, with_store


def _settings(uri, **kw):
    return Settings(_env_file=None, mlflow_tracking_uri=uri, **kw)


def test_local_store_uses_plain_experiment_name():
    assert experiment_name(_settings("sqlite:///x.db")) == EXPERIMENT


def test_databricks_store_uses_a_workspace_path():
    s = _settings("databricks")
    assert experiment_name(s, user_name="me@example.com") == "/Users/me@example.com/" + EXPERIMENT
    assert experiment_name(_settings("databricks", mlflow_experiment="/Shared/x")) == "/Shared/x"


def test_databricks_store_needs_credentials():
    with pytest.raises(RuntimeError, match="DATABRICKS_HOST"):
        use_tracking(_settings("databricks"))


def test_trace_location_defaults_to_project_schema():
    from tracking import trace_location

    assert trace_location(_settings("databricks")) == ("workspace", "agentic_rag")
    s = _settings("databricks", mlflow_trace_location="main.traces")
    assert trace_location(s) == ("main", "traces")
    with pytest.raises(ValueError):
        trace_location(_settings("databricks", mlflow_trace_location="nodot"))


def test_with_store_switches_only_the_store():
    s = _settings("sqlite:///a.db", mlflow_experiment="custom", llm_model="m")
    t = with_store(s, "databricks")
    assert t.mlflow_tracking_uri == "databricks"
    assert t.mlflow_experiment == "" and t.llm_model == "m"


def test_table_rows_reads_mlflow_table_format():
    assert table_rows({"columns": ["id", "x"], "data": [["a", 1], ["b", 2]]}) == [
        {"id": "a", "x": 1}, {"id": "b", "x": 2}]


def test_sync_copies_runs_with_tables_once(tmp_path):
    src = f"sqlite:///{(tmp_path / 'src.db').as_posix()}"
    dst = f"sqlite:///{(tmp_path / 'dst.db').as_posix()}"
    rows = [{"id": "d01", "correctness": 1.0}, {"id": "d02", "correctness": 0.5}]
    s = _settings(src)
    log_to_mlflow(rows, {"correctness": 0.75}, {"mode": "agent"}, s, "run-a")
    log_to_mlflow([], {"retrieval_hit": 0.9}, {"mode": "retrieval-only"}, s, "run-b")

    copied, skipped = sync_runs(s, src, dst, log=lambda _: None)
    assert (copied, skipped) == (2, 0)

    synced = {r["name"]: r for r in local_runs(dst)}
    assert set(synced) == {"run-a", "run-b"}
    assert synced["run-a"]["metrics"] == {"correctness": 0.75}
    assert synced["run-a"]["params"] == {"mode": "agent"}
    assert synced["run-a"]["rows"] == rows

    import mlflow

    tags = [r.data.tags for r in mlflow.search_runs(output_format="list")]
    assert all(SYNC_TAG in t for t in tags)

    assert sync_runs(s, src, dst, log=lambda _: None) == (0, 2)  # second sync: nothing new
