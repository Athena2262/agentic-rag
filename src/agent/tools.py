"""The agent's three tools: search_docs, sql_query, ask_clarification."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

MAX_ROWS = 50
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b", re.I
)


class SQLError(ValueError):
    pass


TOP_K = 10  # chunks given to the LLM per search


def search_docs(retriever, queries: list[str], k: int = TOP_K) -> list[dict]:
    """Hybrid search with the question and its rewrites; each chunk keeps its best rerank
    score across all phrasings."""
    return retriever.retrieve_multi(queries, k=k)


def validate_sql(sql: str) -> str:
    """Allow exactly one read-only SELECT (or WITH ... SELECT) statement."""
    sql = sql.strip().rstrip(";").strip()
    if ";" in sql:
        raise SQLError("Only one SQL statement is allowed.")
    if not re.match(r"^(select|with)\b", sql, re.I):
        raise SQLError("Only SELECT queries are allowed.")
    if _FORBIDDEN.search(sql):
        raise SQLError("Query contains a forbidden keyword.")
    return sql


def sql_query(db_path: Path, sql: str) -> dict:
    """Run a validated SELECT against the HR database opened in read-only mode."""
    sql = validate_sql(sql)
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as e:
        raise SQLError(str(e)) from e
    finally:
        con.close()
    return {
        "columns": columns,
        "rows": [list(r) for r in rows[:MAX_ROWS]],
        "truncated": len(rows) > MAX_ROWS,
    }


def ask_clarification(question: str) -> str:
    """Hand a clarifying question back to the user instead of guessing."""
    return question.strip()
