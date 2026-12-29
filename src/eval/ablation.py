"""Ablation study: change ONE retrieval setting at a time and re-score search on the golden set.

Everything is built in memory from data/raw, so the real chroma/ index is never touched.
No LLM calls: each experiment is the free, deterministic retrieval-only eval.

What can be varied (the baseline is what the project ships):
    chunk size   max_chars of a chunk (baseline 1500, overlap 200)
    embedder     "minilm" (Chroma's all-MiniLM-L6-v2, the baseline) or a fastembed model name
    mode         "hybrid" (vector + BM25), "vector" or "bm25"
    reranker     "cross-encoder" or "none"
    rrf_k        RRF's constant (baseline 60)

Embeddings are cached in data/ablation/ so a re-run only embeds what is new.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Experiment:
    name: str
    group: str
    max_chars: int = 1500
    overlap: int = 200
    embedder: str = "minilm"
    mode: str = "hybrid"
    reranker: str = "cross-encoder"
    rrf_k: int = 60


BASELINE = Experiment("baseline", "baseline")


def _vary(group: str, name: str, **changes) -> Experiment:
    return replace(BASELINE, name=name, group=group, **changes)


EXPERIMENTS: list[Experiment] = [
    BASELINE,
    # Which component helps? Switch BM25 and the reranker on and off separately.
    _vary("components", "vector only, no reranker", mode="vector", reranker="none"),
    _vary("components", "vector only + reranker", mode="vector"),
    _vary("components", "BM25 only, no reranker", mode="bm25", reranker="none"),
    _vary("components", "BM25 only + reranker", mode="bm25"),
    _vary("components", "hybrid, no reranker", reranker="none"),
    # RRF k. With the reranker on, every fused candidate reaches the reranker, which re-orders
    # them by its own score, so k should make no difference. Without it, k decides the order.
    _vary("rrf_k", "k=10, no reranker", reranker="none", rrf_k=10),
    _vary("rrf_k", "k=30, no reranker", reranker="none", rrf_k=30),
    _vary("rrf_k", "k=100, no reranker", reranker="none", rrf_k=100),
    _vary("rrf_k", "k=10 + reranker", rrf_k=10),
    _vary("rrf_k", "k=100 + reranker", rrf_k=100),
    # Chunk size (characters).
    _vary("chunk size", "500 chars", max_chars=500, overlap=100),
    _vary("chunk size", "1000 chars", max_chars=1000),
    _vary("chunk size", "2500 chars", max_chars=2500),
    # Embedding model (fastembed, ONNX on CPU, free).
    _vary("embedder", "bge-small-en-v1.5", embedder="BAAI/bge-small-en-v1.5"),
    _vary("embedder", "bge-base-en-v1.5", embedder="BAAI/bge-base-en-v1.5"),
]


# --- embedders -------------------------------------------------------------------------------

class MiniLMEmbedder:
    """The baseline: the same model Chroma uses for the real index."""

    def __init__(self) -> None:
        from ingest.embed import LocalEmbedder

        self._e = LocalEmbedder()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self._e.embed(list(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class FastEmbedEmbedder:
    """Any fastembed text model. query_embed adds the model's query prefix (BGE needs one)."""

    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model, cache_dir=cache_dir)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(list(self._m.passage_embed(list(texts))), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._m.query_embed([text]))), dtype=np.float32)


def make_embedder(name: str, cache_dir: str | None = None):
    return MiniLMEmbedder() if name == "minilm" else FastEmbedEmbedder(name, cache_dir)


# --- in-memory vector store ------------------------------------------------------------------

def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class InMemoryVectorStore:
    """Exact cosine search over a matrix: plenty fast for a few thousand chunks."""

    def __init__(self, chunks: list[dict], vectors: np.ndarray,
                 embed_query: Callable[[str], np.ndarray]):
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk")
        self.chunks = chunks
        self._m = _normalise(np.asarray(vectors, dtype=np.float32))
        self._embed_query = embed_query

    def query(self, text: str, k: int = 5) -> list[dict]:
        sims = self._m @ _normalise(self._embed_query(text))
        top = np.argsort(-sims)[:k]
        return [{**self.chunks[i], "score": float(sims[i])} for i in top]


def cached_vectors(texts: list[str], embedder, cache_path: Path) -> np.ndarray:
    """Embed once; the cache file name includes a hash of the texts, so a change re-embeds."""
    digest = hashlib.sha1("\x00".join(texts).encode("utf-8")).hexdigest()[:12]
    path = cache_path.with_name(f"{cache_path.stem}-{digest}.npy")
    if path.exists():
        return np.load(path)
    vectors = embedder.embed_documents(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


# --- running ---------------------------------------------------------------------------------

def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-." else "_" for c in name)


class AblationRunner:
    """Builds and caches chunks, embedders and vectors shared by several experiments."""

    def __init__(self, raw_dir: Path, cache_dir: Path, model_cache: str | None = None,
                 log: Callable[[str], None] = print):
        self.raw_dir, self.cache_dir, self.model_cache, self.log = (
            raw_dir, cache_dir, model_cache, log)
        self._chunks: dict[tuple[int, int], list[dict]] = {}
        self._embedders: dict[str, object] = {}
        self._rerankers: dict[str, object] = {}

    def chunks(self, max_chars: int, overlap: int) -> list[dict]:
        key = (max_chars, overlap)
        if key not in self._chunks:
            from ingest.download import load_manifest
            from ingest.pipeline import build_chunks

            built = build_chunks(self.raw_dir, load_manifest(self.raw_dir), max_chars, overlap)
            self._chunks[key] = [asdict(c) for c in built]
        return self._chunks[key]

    def embedder(self, name: str):
        if name not in self._embedders:
            self._embedders[name] = make_embedder(name, self.model_cache)
        return self._embedders[name]

    def reranker(self, name: str):
        if name not in self._rerankers:
            from retrieval.rerank import get_reranker

            self._rerankers[name] = get_reranker(name)
        return self._rerankers[name]

    def retriever(self, exp: Experiment):
        from retrieval.bm25 import BM25Index
        from retrieval.hybrid import HybridRetriever

        chunks = self.chunks(exp.max_chars, exp.overlap)
        emb = self.embedder(exp.embedder)
        cache = self.cache_dir / f"{_safe(exp.embedder)}-{exp.max_chars}-{exp.overlap}"
        self.log(f"  {len(chunks)} chunks, embedding with {exp.embedder} (cached after once)")
        vectors = cached_vectors([c["text"] for c in chunks], emb, cache)
        store = InMemoryVectorStore(chunks, vectors, emb.embed_query)
        return HybridRetriever(store, BM25Index(chunks), self.reranker(exp.reranker),
                               mode=exp.mode, rrf_k=exp.rrf_k), len(chunks)

    def run(self, exp: Experiment, items: list[dict], k: int) -> dict:
        from eval.run import retrieval_only

        retriever, n_chunks = self.retriever(exp)
        _, summary = retrieval_only(retriever, items, k)
        return {"experiment": exp, "n_chunks": n_chunks, **summary}


def format_table(results: list[dict]) -> str:
    """Plain-text results table, with each metric's change from the baseline."""
    base = next((r for r in results if r["experiment"].name == "baseline"), None)
    lines = [f"{'group':<11} {'experiment':<26} {'chunks':>6}  {'hit':>14}  {'recall':>14}"
             f"  {'mrr':>14}"]

    def cell(r, key):
        v = r[f"retrieval_{key}"]
        if base is None or r is base:
            return f"{v:.3f}".rjust(14)
        d = v - base[f"retrieval_{key}"]
        return (f"{v:.3f} ({d:+.3f})" if abs(d) >= 0.0005 else f"{v:.3f}  (same)").rjust(14)

    for r in results:
        e = r["experiment"]
        lines.append(f"{e.group:<11} {e.name:<26} {r['n_chunks']:>6}  {cell(r, 'hit')}  "
                     f"{cell(r, 'recall')}  {cell(r, 'mrr')}")
    return "\n".join(lines)
