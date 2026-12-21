"""Load the handbook chunks and the HR tables into Delta tables in Unity Catalog.

    data/chunks.jsonl ─┐                        ┌─> handbook_chunks (Change Data Feed on,
    data/hr.db ────────┴─> JSONL files in a ──> │    source of the Vector Search index)
                          Unity Catalog volume  └─> departments, employees, pto

Reuses the local ingestion output, so local and Databricks search the exact same chunks and
the two can be compared fairly.
"""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

from agent.hr_db import TABLES

VOLUME = "raw"
CHUNKS_TABLE = "handbook_chunks"
CHUNK_COLUMNS = ["id", "text", "doc_id", "title", "section", "url", "chunk_index"]

# Delta column types. Dates stay strings ('YYYY-MM-DD'), as in SQLite, so the same SQL works.
TABLE_COLUMNS = {
    CHUNKS_TABLE: {"id": "STRING NOT NULL", "text": "STRING", "doc_id": "STRING",
                   "title": "STRING", "section": "STRING", "url": "STRING",
                   "chunk_index": "INT"},
    "departments": {"id": "INT", "name": "STRING"},
    "employees": {"id": "INT", "name": "STRING", "email": "STRING", "title": "STRING",
                  "department_id": "INT", "manager_id": "INT", "country": "STRING",
                  "start_date": "STRING"},
    "pto": {"employee_id": "INT", "year": "INT", "days_taken": "DOUBLE",
            "days_planned": "DOUBLE"},
}


def chunk_records(chunks_jsonl: Path) -> list[dict]:
    """Flatten {"id", "text", "metadata": {...}} into one row per chunk."""
    rows = []
    with Path(chunks_jsonl).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            m = c["metadata"]
            rows.append({"id": c["id"], "text": c["text"], "doc_id": m["doc_id"],
                         "title": m["title"], "section": m["section"], "url": m["url"],
                         "chunk_index": m["chunk_index"]})
    return rows


def hr_records(db_path: Path) -> dict[str, list[dict]]:
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return {t: [dict(r) for r in con.execute(f"SELECT * FROM {t}")] for t in TABLES}
    finally:
        con.close()


def to_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def volume_path(catalog: str, schema: str, table: str) -> str:
    return f"/Volumes/{catalog}/{schema}/{VOLUME}/{table}.jsonl"


def setup_statements(catalog: str, schema: str) -> list[str]:
    """Schema and volume for the raw files (run before uploading)."""
    return [
        f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}",
        f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{VOLUME}",
    ]


def table_statements(catalog: str, schema: str, table: str) -> list[str]:
    """Create the table once, then overwrite its rows from the uploaded JSONL.

    INSERT OVERWRITE (not CREATE OR REPLACE) keeps the table's identity, so the Vector
    Search index that syncs from it stays attached."""
    cols = TABLE_COLUMNS[table]
    fq = f"{catalog}.{schema}.{table}"
    ddl = ", ".join(f"{name} {typ}" for name, typ in cols.items())
    props = (" TBLPROPERTIES (delta.enableChangeDataFeed = true)"
             if table == CHUNKS_TABLE else "")
    select = ", ".join(f"CAST({name} AS {typ.split()[0]}) AS {name}" for name, typ in cols.items())
    src = volume_path(catalog, schema, table)
    return [
        f"CREATE TABLE IF NOT EXISTS {fq} ({ddl}){props}",
        f"INSERT OVERWRITE {fq} SELECT {select} FROM read_files('{src}', format => 'json')",
    ]


def load_all(w, sql, catalog: str, schema: str, chunks_jsonl: Path, db_path: Path,
             log: Callable[[str], None] = print) -> dict[str, int]:
    """Upload and load every table. Returns the row count uploaded per table."""
    for stmt in setup_statements(catalog, schema):
        sql.execute(stmt)
    tables = {CHUNKS_TABLE: chunk_records(chunks_jsonl), **hr_records(db_path)}
    counts = {}
    for table, rows in tables.items():
        w.files.upload(volume_path(catalog, schema, table), io.BytesIO(to_jsonl(rows)),
                       overwrite=True)
        for stmt in table_statements(catalog, schema, table):
            sql.execute(stmt)
        counts[table] = len(rows)
        log(f"  {catalog}.{schema}.{table}: {len(rows)} rows")
    return counts


def expected_counts(chunks_jsonl: Path, db_path: Path) -> dict[str, int]:
    """Row counts of the local data: what the Delta tables must match."""
    counts = {CHUNKS_TABLE: len(chunk_records(chunks_jsonl))}
    counts.update({t: len(rows) for t, rows in hr_records(db_path).items()})
    return counts
