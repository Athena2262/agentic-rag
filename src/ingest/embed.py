"""Embedding providers and the vector store, each behind a small interface.

Swapping to Databricks later means adding a new Embedder / VectorStore implementation,
not changing the pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from ingest.chunk import Chunk


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class LocalEmbedder:
    """all-MiniLM-L6-v2 via Chroma's bundled ONNX runtime: free, CPU-only, no API key."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(list(texts))]


def get_embedder(provider: str) -> Embedder:
    if provider == "local":
        return LocalEmbedder()
    raise ValueError(f"Unknown embedding provider: {provider!r}")


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk]) -> None: ...
    def query(self, text: str, k: int = 5) -> list[dict]: ...
    def count(self) -> int: ...


class ChromaStore:
    def __init__(self, persist_dir: Path, embedder: Embedder, collection: str = "handbook"):
        import chromadb

        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._embedder = embedder
        self._col = self._client.get_or_create_collection(
            collection, configuration={"hnsw": {"space": "cosine"}}
        )

    def reset(self) -> None:
        name = self._col.name
        self._client.delete_collection(name)
        self._col = self._client.get_or_create_collection(
            name, configuration={"hnsw": {"space": "cosine"}}
        )

    def upsert(self, chunks: Sequence[Chunk], batch_size: int = 128) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._col.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
                embeddings=self._embedder.embed([c.text for c in batch]),
            )

    def query(self, text: str, k: int = 5) -> list[dict]:
        res = self._col.query(query_embeddings=self._embedder.embed([text]), n_results=k)
        return [
            {"id": i, "text": d, "metadata": m, "score": 1 - dist}
            for i, d, m, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0],
                strict=True,
            )
        ]

    def all_chunks(self) -> list[dict]:
        """Every stored chunk, for building the BM25 index in Phase 3."""
        res = self._col.get(include=["documents", "metadatas"])
        return [
            {"id": i, "text": d, "metadata": m}
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
        ]

    def count(self) -> int:
        return self._col.count()
