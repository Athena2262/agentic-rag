"""Hybrid retriever: vector + BM25 -> RRF -> rerank -> top k.

    question -+-> BM25   (top 20) --+
              +-> vector (top 20) --+-> RRF -> reranker -> top 5

The agent (Phase 4) only depends on the Retriever protocol, so this whole pipeline can be
swapped for Databricks Vector Search hybrid queries in Phase 6.
"""

from __future__ import annotations

from typing import Protocol

from retrieval.bm25 import BM25Index
from retrieval.fusion import rrf
from retrieval.rerank import NoopReranker, Reranker


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[dict]: ...


class VectorSearch(Protocol):
    def query(self, text: str, k: int = 5) -> list[dict]: ...


class HybridRetriever:
    def __init__(
        self,
        vector: VectorSearch,
        bm25: BM25Index,
        reranker: Reranker | None = None,
        candidates: int = 20,
        mode: str = "hybrid",  # "hybrid" | "vector" | "bm25": handy for comparisons
    ):
        self.vector = vector
        self.bm25 = bm25
        self.reranker = reranker or NoopReranker()
        self.candidates = candidates
        self.mode = mode

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        lists = []
        if self.mode in ("hybrid", "vector"):
            lists.append(self.vector.query(query, k=self.candidates))
        if self.mode in ("hybrid", "bm25"):
            lists.append(self.bm25.search(query, k=self.candidates))
        fused = rrf(lists, top_n=self.candidates)
        return self.reranker.rerank(query, fused, k)


def build_retriever(reranker: str = "cross-encoder", mode: str = "hybrid") -> HybridRetriever:
    """Wire up the retriever from settings: Chroma + a BM25 index built from the same chunks."""
    from config import get_settings
    from ingest.embed import ChromaStore, get_embedder
    from retrieval.rerank import get_reranker

    s = get_settings()
    store = ChromaStore(s.chroma_dir, get_embedder(s.embedding_provider))
    return HybridRetriever(
        store, BM25Index(store.all_chunks()), get_reranker(reranker), mode=mode
    )
