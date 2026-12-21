"""Where MLflow stores runs and traces: a local file or the Databricks workspace.

MLFLOW_TRACKING_URI=sqlite:///mlflow.db   local file, browse with `mlflow ui`
MLFLOW_TRACKING_URI=databricks            the workspace's built-in MLflow (Experiments page)

Databricks requires experiments to live at a workspace path, so the experiment goes under
the token owner's folder: /Users/<you>/agentic-rag-eval.
"""

from __future__ import annotations

import os

EXPERIMENT = "agentic-rag-eval"


def is_databricks(tracking_uri: str) -> bool:
    return tracking_uri == "databricks" or tracking_uri.startswith("databricks://")


def experiment_name(s, user_name: str | None = None) -> str:
    """The experiment for this tracking store. `user_name` is looked up when not given."""
    if s.mlflow_experiment:
        return s.mlflow_experiment
    if not is_databricks(s.mlflow_tracking_uri):
        return EXPERIMENT
    if user_name is None:
        from dbx.client import workspace_client

        user_name = workspace_client(s).current_user.me().user_name
    return f"/Users/{user_name}/{EXPERIMENT}"


def trace_location(s) -> tuple[str, str]:
    """(catalog, schema) for trace tables on Databricks: MLFLOW_TRACE_LOCATION, or the
    project's own schema (workspace.agentic_rag by default)."""
    catalog, _, schema = (s.mlflow_trace_location or s.databricks_prefix).partition(".")
    if not catalog or not schema:
        raise ValueError("MLFLOW_TRACE_LOCATION must look like catalog.schema")
    return catalog, schema


def enable_tracing(s) -> str:
    """Record every agent run as an MLflow trace: one span per graph node and LLM call
    (LangGraph autologging), plus a retriever span listing the chunks each search returned.
    Returns the experiment the traces go to.

    On Databricks, traces are stored as Delta tables in a Unity Catalog schema (written
    through a SQL warehouse). Binding an experiment to a schema is permanent."""
    import mlflow

    name = use_tracking(s)
    if is_databricks(s.mlflow_tracking_uri):
        from mlflow.entities.trace_location import UnityCatalog

        from dbx.client import pick_warehouse_id, workspace_client

        catalog, schema = trace_location(s)
        os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = pick_warehouse_id(
            workspace_client(s), s.databricks_warehouse_id)
        mlflow.set_experiment(experiment_name=name, trace_location=UnityCatalog(
            catalog_name=catalog, schema_name=schema))
    mlflow.langchain.autolog()  # covers LangGraph too; there is no mlflow.langgraph.autolog
    return name


def with_store(s, tracking_uri: str):
    """A copy of the settings pointed at another MLflow store (e.g. to copy runs there)."""
    return s.model_copy(update={"mlflow_tracking_uri": tracking_uri, "mlflow_experiment": ""})


def use_tracking(s) -> str:
    """Point MLflow at the configured store and experiment; returns the experiment name.

    MLflow reads Databricks credentials from environment variables, while our settings come
    from .env, so they are passed on here (only to this process)."""
    import mlflow

    if is_databricks(s.mlflow_tracking_uri):
        if not s.databricks_host or not s.databricks_token:
            raise RuntimeError("Set DATABRICKS_HOST and DATABRICKS_TOKEN in .env")
        os.environ["DATABRICKS_HOST"] = s.databricks_host
        os.environ["DATABRICKS_TOKEN"] = s.databricks_token
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    name = experiment_name(s)
    mlflow.set_experiment(name)
    return name
