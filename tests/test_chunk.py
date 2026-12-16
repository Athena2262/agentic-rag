from ingest.chunk import chunk_document, slugify

URL = "https://handbook.gitlab.com/handbook/x/"


def _para(n: int, word: str = "lorem") -> str:
    return " ".join([word] * n)


def test_slugify():
    assert slugify("Long-Term Relocation Definition") == "long-term-relocation-definition"
    assert slugify("What's new? (2024)") == "whats-new-2024"


def test_chunks_follow_headings_with_metadata():
    body = f"## Leave\n{_para(60)}\n\n### Sick leave\n{_para(60, 'ipsum')}"
    chunks = chunk_document(body, title="Time Off", url=URL, doc_id="x.md")
    assert len(chunks) == 2
    assert chunks[0].metadata["section"] == "Leave"
    assert chunks[1].metadata["section"] == "Leave > Sick leave"
    assert chunks[1].metadata["url"] == URL + "#sick-leave"
    assert chunks[1].text.startswith("Time Off > Leave > Sick leave")
    assert len({c.id for c in chunks}) == 2


def test_long_section_split_with_overlap():
    paras = "\n\n".join(f"para{i} " + _para(40) for i in range(12))
    chunks = chunk_document(f"## Big\n{paras}", title="T", url=URL, doc_id="d",
                            max_chars=800, overlap=100)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 800 + 100 + 50  # body + overlap + header
    # overlap: the end of one piece reappears at the start of the next
    first_tail = chunks[0].text[-60:]
    assert first_tail in chunks[1].text


def test_tiny_sections_are_merged():
    body = f"## A\nshort\n\n## B\n{_para(60)}"
    chunks = chunk_document(body, title="T", url=URL, doc_id="d")
    assert len(chunks) == 1
    assert "short" in chunks[0].text


def test_headings_inside_code_blocks_ignored():
    body = f"## Real\n{_para(50)}\n```\n# not a heading\n```\n{_para(20)}"
    chunks = chunk_document(body, title="T", url=URL, doc_id="d")
    assert all("not a heading" not in c.metadata["section"] for c in chunks)


def test_tiny_document_kept():
    chunks = chunk_document("just a line", title="T", url=URL, doc_id="d")
    assert len(chunks) == 1
