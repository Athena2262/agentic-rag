"""End-to-end ingestion: download -> clean -> chunk -> embed -> store."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from ingest.chunk import Chunk, chunk_document
from ingest.clean import clean_markdown
from ingest.download import DownloadedPage, download_handbook, load_manifest
from ingest.embed import ChromaStore, Embedder

log = logging.getLogger(__name__)


@dataclass
class IngestStats:
    pages: int
    chunks: int
    stored: int


def build_chunks(
    raw_dir: Path, pages: list[DownloadedPage], max_chars: int = 1500, overlap: int = 200
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        raw = (raw_dir / page.local_path).read_text(encoding="utf-8", errors="replace")
        fallback = Path(page.local_path).parent.name if page.local_path.endswith("_index.md") \
            else Path(page.local_path).stem
        doc = clean_markdown(raw, fallback_title=fallback.replace("-", " ").title())
        chunks += chunk_document(doc.body, title=doc.title, url=page.url, doc_id=page.local_path,
                                 max_chars=max_chars, overlap=overlap)
    return chunks


def run_ingest(
    data_dir: Path,
    store: ChromaStore,
    *,
    download: bool = True,
    limit: int | None = None,
) -> IngestStats:
    raw_dir = data_dir / "raw"
    if download:
        pages = download_handbook(raw_dir, limit=limit)
    else:
        pages = load_manifest(raw_dir)
        if limit is not None:
            pages = pages[:limit]

    chunks = build_chunks(raw_dir, pages)
    # Also save chunks as JSONL: handy for inspection and for the Databricks Delta load later.
    with (data_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    store.reset()
    store.upsert(chunks)
    return IngestStats(pages=len(pages), chunks=len(chunks), stored=store.count())


def make_store(chroma_dir: Path, embedder: Embedder) -> ChromaStore:
    return ChromaStore(chroma_dir, embedder)
