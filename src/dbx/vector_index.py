"""Databricks Vector Search: the index over handbook_chunks, and a retriever that uses it.

The index is a Delta Sync index with managed embeddings: Databricks embeds the `text` column
with a hosted model and keeps the index in sync with the Delta table. Queries use
query_type="HYBRID" (vector + keyword, fused by Databricks), which replaces our local
Chroma + BM25 + RRF. Our cross-encoder reranking, multi-query search and page context are
kept on top, so the agent sees the same kind of results as locally.
"""

from __future__ import annotations

from dbx.load import CHUNK_COLUMNS, CHUNKS_TABLE

INDEX_SUFFIX = "_index"


def index_name(s) -> str:
    return f"{s.databricks_prefix}.{CHUNKS_TABLE}{INDEX_SUFFIX}"


def _is_not_found(e: Exception) -> bool:
    from databricks.sdk.errors import NotFound

    return isinstance(e, NotFound)


def ensure_endpoint(w, name: str, log=print) -> None:
    """Create the Vector Search endpoint if it doesn't exist (takes a few minutes)."""
    from databricks.sdk.service.vectorsearch import EndpointType

    try:
        w.vector_search_endpoints.get_endpoint(name)
        log(f"  endpoint {name}: exists")
    except Exception as e:
        if not _is_not_found(e):
            raise
        log(f"  endpoint {name}: creating (a few minutes)...")
        w.vector_search_endpoints.create_endpoint_and_wait(name, EndpointType.STANDARD)
        log(f"  endpoint {name}: ready")


def ensure_index(w, s, log=print) -> None:
    """Create the Delta Sync index, or trigger a sync if it already exists."""
    from databricks.sdk.service.vectorsearch import (
        DeltaSyncVectorIndexSpecRequest,
        EmbeddingSourceColumn,
        PipelineType,
        VectorIndexType,
    )

    name = index_name(s)
    try:
        w.vector_search_indexes.get_index(name)
    except Exception as e:
        if not _is_not_found(e):
            raise
        log(f"  index {name}: creating (embedding {CHUNKS_TABLE} takes a while)...")
        w.vector_search_indexes.create_index(
            name, s.databricks_vs_endpoint, "id", VectorIndexType.DELTA_SYNC,
            delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
                source_table=f"{s.databricks_prefix}.{CHUNKS_TABLE}",
                pipeline_type=PipelineType.TRIGGERED,  # sync on demand: cheaper than continuous
                embedding_source_columns=[EmbeddingSourceColumn(
                    name="text", embedding_model_endpoint_name=s.databricks_embedding_endpoint)],
                columns_to_sync=CHUNK_COLUMNS,
            ),
        )
        return
    log(f"  index {name}: exists, syncing with the table")
    w.vector_search_indexes.sync_index(name)


def index_status(w, s) -> dict:
    st = w.vector_search_indexes.get_index(index_name(s)).status
    return {"ready": bool(st and st.ready),
            "indexed_rows": (st.indexed_row_count if st else None) or 0,
            "message": (st.message if st else "") or ""}


class DatabricksVectorIndex:
    """Implements the retriever's VectorSearch interface: query(text, k) -> list of chunks."""

    def __init__(self, w, name: str, query_type: str = "HYBRID"):
        self._w = w
        self.name = name
        self.query_type = query_type

    def query(self, text: str, k: int = 5) -> list[dict]:
        resp = self._w.vector_search_indexes.query_index(
            self.name, CHUNK_COLUMNS, query_text=text, num_results=k,
            query_type=self.query_type,
        )
        names = [c.name for c in resp.manifest.columns]  # CHUNK_COLUMNS + "score"
        out = []
        for row in (resp.result.data_array if resp.result else None) or []:
            r = dict(zip(names, row, strict=True))
            out.append({
                "id": r["id"],
                "text": r["text"],
                "metadata": {"doc_id": r["doc_id"], "title": r["title"],
                             "section": r["section"], "url": r["url"],
                             "chunk_index": int(float(r["chunk_index"]))},
                "score": float(r.get("score", 0.0)),
            })
        return out


def page_intro_chunks(sql) -> list[dict]:
    """The first chunk of every page, for page context (one small query, done once)."""
    res = sql.query(f"SELECT id, text, doc_id, chunk_index FROM {CHUNKS_TABLE} "
                    "WHERE chunk_index = 0")
    return [{"id": i, "text": t, "metadata": {"doc_id": d, "chunk_index": int(ci)}}
            for i, t, d, ci in res["rows"]]


def build_databricks_retriever(s, reranker):
    from dbx.client import workspace_client
    from dbx.sql import DatabricksSQL
    from retrieval.hybrid import HybridRetriever
    from retrieval.page_context import PageSummaries

    w = workspace_client(s)
    sql = DatabricksSQL.from_settings(s)
    return HybridRetriever(
        DatabricksVectorIndex(w, index_name(s)), bm25=None, reranker=reranker, mode="vector",
        pages=PageSummaries(page_intro_chunks(sql)),
    )
