"""Split cleaned markdown into heading-based chunks with overlap and citation metadata."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")


@dataclass
class Chunk:
    id: str
    text: str  # what gets embedded and shown to the LLM
    metadata: dict = field(default_factory=dict)


def slugify(heading: str) -> str:
    """Approximate Hugo's heading anchor ids."""
    s = re.sub(r"[^\w\s-]", "", heading.lower())
    return re.sub(r"\s+", "-", s.strip())


def _split_sections(body: str) -> list[tuple[list[str], str]]:
    """Return (heading breadcrumb, section text) pairs in document order."""
    sections: list[tuple[list[str], str]] = []
    crumbs: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            sections.append(([h for _, h in crumbs], text))
        buf.clear()

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            crumbs = [c for c in crumbs if c[0] < level] + [(level, m.group(2).strip())]
        else:
            buf.append(line)
    flush()
    return sections


def _window(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split long text on paragraph boundaries, carrying `overlap` chars into the next piece."""
    if len(text) <= max_chars:
        return [text]
    paras = [p for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    cur = ""
    for p in paras:
        while len(p) > max_chars:  # a single huge paragraph: hard split
            head, p = p[:max_chars], p[max_chars - overlap:]
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(head)
        if cur and len(cur) + len(p) + 2 > max_chars:
            pieces.append(cur)
            cur = cur[-overlap:] + "\n\n" + p if overlap else p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        pieces.append(cur)
    return pieces


def chunk_document(
    body: str,
    *,
    title: str,
    url: str,
    doc_id: str,
    max_chars: int = 1500,
    overlap: int = 200,
    min_chars: int = 200,
) -> list[Chunk]:
    """Chunk by heading; split long sections with overlap; fold tiny sections into the next."""
    chunks: list[Chunk] = []
    carry = ""
    for crumbs, text in _split_sections(body):
        text = f"{carry}\n\n{text}".strip() if carry else text
        if len(text) < min_chars:
            carry = text
            continue
        carry = ""
        section = " > ".join(crumbs)
        anchor = f"#{slugify(crumbs[-1])}" if crumbs else ""
        for piece in _window(text, max_chars, overlap):
            header = f"{title} > {section}" if section else title
            idx = len(chunks)
            chunks.append(
                Chunk(
                    id=hashlib.sha1(f"{doc_id}:{idx}".encode()).hexdigest()[:16],
                    text=f"{header}\n\n{piece}",
                    metadata={
                        "doc_id": doc_id,
                        "title": title,
                        "section": section,
                        "url": url + anchor,
                        "chunk_index": idx,
                    },
                )
            )
    if carry and chunks:  # trailing tiny section: append to the last chunk
        chunks[-1].text += f"\n\n{carry}"
    elif carry:  # whole doc is tiny: keep it as one chunk
        chunks.append(
            Chunk(
                id=hashlib.sha1(f"{doc_id}:0".encode()).hexdigest()[:16],
                text=f"{title}\n\n{carry}",
                metadata={"doc_id": doc_id, "title": title, "section": "", "url": url,
                          "chunk_index": 0},
            )
        )
    return chunks
