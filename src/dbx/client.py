"""Connecting to the Databricks workspace."""

from __future__ import annotations


def workspace_client(settings, timeout_seconds: int | None = None):
    """A WorkspaceClient from DATABRICKS_HOST / DATABRICKS_TOKEN in .env.

    Without a token, the SDK's default login is used: inside a Model Serving endpoint that
    is the endpoint's own credentials for the resources the model declared."""
    from databricks.sdk import WorkspaceClient

    extra = {"http_timeout_seconds": timeout_seconds} if timeout_seconds else {}
    if settings.databricks_host and settings.databricks_token:
        return WorkspaceClient(host=settings.databricks_host, token=settings.databricks_token,
                               **extra)
    try:
        return WorkspaceClient(**extra)
    except Exception as e:
        raise RuntimeError("Set DATABRICKS_HOST and DATABRICKS_TOKEN in .env") from e


def pick_warehouse_id(w, configured: str = "") -> str:
    """The configured SQL warehouse, or else one of the workspace's own (a trial workspace
    comes with a serverless starter warehouse). The warehouse Databricks creates for MLflow
    trace storage is only used when there is no other."""
    if configured:
        return configured
    warehouses = list(w.warehouses.list())
    if not warehouses:
        raise RuntimeError("No SQL warehouse found. Create one, or set DATABRICKS_WAREHOUSE_ID")
    own = [wh for wh in warehouses if not (wh.name or "").startswith("MLflow")]
    return (own or warehouses)[0].id
