"""Run SQL on a Databricks SQL warehouse (Statement Execution API).

Used three ways: the agent's sql_query tool (read-only, validated, like the SQLite version),
the data load (DDL), and the validation checks (row counts).
"""

from __future__ import annotations

import time

from agent.tools import MAX_ROWS, SQLError, validate_sql

_INT_TYPES = {"BYTE", "SHORT", "INT", "LONG"}
_FLOAT_TYPES = {"FLOAT", "DOUBLE", "DECIMAL"}
_DONE = {"SUCCEEDED", "FAILED", "CANCELED", "CLOSED"}


def _state(resp) -> str:
    state = resp.status.state
    return getattr(state, "value", state)


def _convert(value, type_name: str):
    """The API returns every value as a string; turn numbers back into numbers."""
    if value is None:
        return None
    if type_name in _INT_TYPES:
        return int(value)
    if type_name in _FLOAT_TYPES:
        return float(value)
    return value


class DatabricksSQL:
    def __init__(self, w, warehouse_id: str, catalog: str, schema: str,
                 poll_seconds: float = 2.0, timeout_seconds: float = 600):
        self._w = w
        self.warehouse_id = warehouse_id
        self.catalog = catalog
        self.schema = schema
        self._poll = poll_seconds
        self._timeout = timeout_seconds  # a stopped serverless warehouse takes a while to start

    @classmethod
    def from_settings(cls, s) -> DatabricksSQL:
        from dbx.client import pick_warehouse_id, workspace_client

        w = workspace_client(s)
        return cls(w, pick_warehouse_id(w, s.databricks_warehouse_id), s.databricks_catalog,
                   s.databricks_schema)

    def execute(self, statement: str, row_limit: int | None = None):
        """Run one statement and wait for it. Unqualified table names resolve to the
        project's catalog.schema."""
        api = self._w.statement_execution
        resp = api.execute_statement(
            statement, self.warehouse_id, catalog=self.catalog, schema=self.schema,
            wait_timeout="50s", row_limit=row_limit,
        )
        deadline = time.monotonic() + self._timeout
        while _state(resp) not in _DONE:
            if time.monotonic() > deadline:
                api.cancel_execution(resp.statement_id)
                raise SQLError(f"Statement timed out after {self._timeout:.0f}s")
            time.sleep(self._poll)
            resp = api.get_statement(resp.statement_id)
        if _state(resp) != "SUCCEEDED":
            err = resp.status.error
            raise SQLError(getattr(err, "message", None) or f"Statement {_state(resp)}")
        return resp

    def query(self, statement: str, row_limit: int | None = None) -> dict:
        """Run a statement and return {"columns": [...], "rows": [[...], ...]}."""
        resp = self.execute(statement, row_limit=row_limit)
        cols = resp.manifest.schema.columns if resp.manifest and resp.manifest.schema else []
        names = [c.name for c in cols]
        types = [str(getattr(c.type_name, "value", c.type_name)).upper() for c in cols]
        data = (resp.result.data_array if resp.result else None) or []
        rows = [[_convert(v, t) for v, t in zip(row, types, strict=True)] for row in data]
        return {"columns": names, "rows": rows}

    def __call__(self, sql: str) -> dict:
        """The agent's sql_query tool: one validated SELECT, at most MAX_ROWS rows."""
        result = self.query(validate_sql(sql), row_limit=MAX_ROWS + 1)
        rows = result["rows"]
        return {"columns": result["columns"], "rows": rows[:MAX_ROWS],
                "truncated": len(rows) > MAX_ROWS}
