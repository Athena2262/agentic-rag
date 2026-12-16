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
from retrieval.page_context import PageSummaries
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
        self.pages = PageSummaries(bm25.chunks)

    def _ranked_lists(self, query: str) -> list[list[dict]]:
        lists = []
        if self.mode in ("hybrid", "vector"):
            lists.append(self.vector.query(query, k=self.candidates))
        if self.mode in ("hybrid", "bm25"):
            lists.append(self.bm25.search(query, k=self.candidates))
        return lists

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        fused = rrf(self._ranked_lists(query), top_n=self.candidates)
        return self.reranker.rerank(query, fused, k)

    def retrieve_multi(self, queries: list[str], k: int = 5) -> list[dict]:
        """Search with several phrasings (the question plus LLM rewrites), fuse every list with
        RRF, then rerank each candidate against EVERY phrasing and keep its best score.

        Reranking only against the original question would undo the rewrites: a chunk found
        via "operating principles" scores low against "company values" if it never uses the
        word "values". Taking the max lets a chunk win on whichever phrasing fits it best.
        """
        queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
        lists = [lst for q in queries for lst in self._ranked_lists(q)]
        fused = rrf(lists, top_n=self.candidates * 2)
        best: dict[str, dict] = {}
        for q in queries:
            for item in self.reranker.rerank(q, fused, len(fused)):
                if item["id"] not in best or item["score"] > best[item["id"]]["score"]:
                    best[item["id"]] = item
        top = sorted(best.values(), key=lambda x: x["score"], reverse=True)[:k]
        return self.pages.attach(top)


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
