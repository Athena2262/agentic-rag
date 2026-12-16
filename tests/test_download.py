import json

import httpx

from ingest.download import download_handbook, load_manifest, repo_path_to_url

PAGE = "---\ntitle: A\n---\n" + "word " * 300


def test_repo_path_to_url():
    assert repo_path_to_url("content/handbook/people-group/relocation.md") == (
        "https://handbook.gitlab.com/handbook/people-group/relocation/"
    )
    assert repo_path_to_url("content/handbook/people-group/_index.md") == (
        "https://handbook.gitlab.com/handbook/people-group/"
    )


def _mock_client() -> httpx.Client:
    tree = [
        {"type": "blob", "path": "content/handbook/hr/deep/b.md"},
        {"type": "blob", "path": "content/handbook/hr/a.md"},
        {"type": "blob", "path": "content/handbook/hr/stub.md"},
        {"type": "blob", "path": "content/handbook/hr/image.png"},
        {"type": "tree", "path": "content/handbook/hr/deep"},
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        if "/repository/tree" in req.url.path:
            return httpx.Response(200, json=tree)
        if req.url.path.endswith("stub.md"):
            return httpx.Response(200, text="tiny")
        return httpx.Response(200, text=PAGE)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_filters_orders_and_writes_manifest(tmp_path):
    pages = download_handbook(
        tmp_path, sections={"handbook/hr": 10}, client=_mock_client(), must_include=[]
    )
    assert [p.local_path for p in pages] == ["handbook/hr/a.md", "handbook/hr/deep/b.md"]
    assert (tmp_path / "handbook/hr/a.md").read_text() == PAGE
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest) == 2
    assert load_manifest(tmp_path)[0].url.endswith("/handbook/hr/a/")


def test_timeouts_are_retried_then_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr("ingest.download.time.sleep", lambda s: None)
    tree = [{"type": "blob", "path": "content/handbook/hr/flaky.md"},
            {"type": "blob", "path": "content/handbook/hr/dead.md"}]
    calls = {"flaky": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if "/repository/tree" in req.url.path:
            return httpx.Response(200, json=tree)
        if req.url.path.endswith("dead.md"):
            raise httpx.ReadTimeout("slow", request=req)
        calls["flaky"] += 1
        if calls["flaky"] == 1:
            raise httpx.ReadTimeout("slow", request=req)
        return httpx.Response(200, text=PAGE)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pages = download_handbook(
        tmp_path, sections={"handbook/hr": 10}, client=client, must_include=[]
    )
    assert [p.local_path for p in pages] == ["handbook/hr/flaky.md"]


def test_download_respects_caps(tmp_path):
    pages = download_handbook(
        tmp_path, sections={"handbook/hr": 1}, client=_mock_client(), must_include=[]
    )
    assert len(pages) == 1
    pages = download_handbook(tmp_path, sections={"handbook/hr": 10}, limit=1,
                              client=_mock_client(), must_include=[])
    assert len(pages) == 1


def test_must_include_pages_bypass_caps_and_are_not_duplicated(tmp_path):
    # Section cap is 1, but the must-include page (deep, so normally ranked last) still comes in
    pages = download_handbook(
        tmp_path,
        sections={"handbook/hr": 1},
        client=_mock_client(),
        must_include=["content/handbook/hr/deep/b.md"],
    )
    assert [p.local_path for p in pages] == ["handbook/hr/deep/b.md", "handbook/hr/a.md"]
    assert len({p.repo_path for p in pages}) == len(pages)


def test_missing_must_include_is_skipped(tmp_path):
    pages = download_handbook(
        tmp_path, sections={}, client=_mock_client(),
        must_include=["content/handbook/hr/stub.md"],  # too small -> skipped, not a crash
    )
    assert pages == []


def test_existing_files_are_reused_without_network(tmp_path):
    download_handbook(tmp_path, sections={"handbook/hr": 10}, client=_mock_client(),
                      must_include=[])

    def tree_only(req: httpx.Request) -> httpx.Response:
        if "/repository/tree" in req.url.path:
            return httpx.Response(200, json=[{"type": "blob", "path": "content/handbook/hr/a.md"}])
        raise AssertionError(f"should not refetch {req.url}")

    client = httpx.Client(transport=httpx.MockTransport(tree_only))
    pages = download_handbook(tmp_path, sections={"handbook/hr": 10}, client=client,
                              must_include=[])
    assert [p.local_path for p in pages] == ["handbook/hr/a.md"]
