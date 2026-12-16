"""Pipeline + Chroma store test with a fake embedder (no model download, no network)."""

import hashlib
import json

from ingest.download import DownloadedPage
from ingest.embed import ChromaStore
from ingest.pipeline import run_ingest


class FakeEmbedder:
    """Bag-of-words hashing embedder: deterministic, and similar texts get similar vectors."""

    dim = 64

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


def _write_corpus(raw_dir):
    docs = {
        "handbook/pto.md": "---\ntitle: Paid Time Off\n---\n## Vacation\n"
        + "vacation holiday leave rest " * 30,
        "handbook/security.md": "---\ntitle: Security\n---\n## Passwords\n"
        + "password manager 1password credentials " * 30,
    }
    pages = []
    for rel, text in docs.items():
        p = raw_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        pages.append(DownloadedPage("content/" + rel, rel, f"https://x/{rel}"))
    (raw_dir / "manifest.json").write_text(json.dumps([p.__dict__ for p in pages]))


def test_ingest_end_to_end(tmp_path):
    data_dir = tmp_path / "data"
    _write_corpus(data_dir / "raw")
    store = ChromaStore(tmp_path / "chroma", FakeEmbedder())

    stats = run_ingest(data_dir, store, download=False)
    assert stats.pages == 2
    assert stats.chunks == stats.stored >= 2
    assert (data_dir / "chunks.jsonl").exists()

    top = store.query("password manager", k=1)[0]
    assert top["metadata"]["title"] == "Security"
    assert top["metadata"]["url"].endswith("#passwords")
    assert len(store.all_chunks()) == stats.stored

    # Re-running replaces the collection rather than duplicating it.
    assert run_ingest(data_dir, store, download=False).stored == stats.stored
