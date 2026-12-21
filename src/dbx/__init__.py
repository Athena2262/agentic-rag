"""Databricks backends (Phase 6): Delta tables, Vector Search, SQL warehouse, model endpoints.

Named `dbx`, not `databricks`, so it doesn't shadow the `databricks` SDK namespace package.
Everything here sits behind the same interfaces as the local versions, so the agent and the
evaluation don't change; .env switches pick local or Databricks per component.
"""
