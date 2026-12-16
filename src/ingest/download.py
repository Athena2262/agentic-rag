"""Download a curated subset of the GitLab handbook as raw markdown.

The handbook lives at gitlab.com/gitlab-com/content-sites/handbook. We list files per
section with the GitLab REST API, then fetch each file's raw markdown. Files are saved to
data/raw/<repo path> with a manifest.json describing what was downloaded.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

PROJECT = "gitlab-com/content-sites/handbook"
BRANCH = "main"
CONTENT_ROOT = "content"
API_BASE = "https://gitlab.com/api/v4"
RAW_BASE = f"https://gitlab.com/{PROJECT}/-/raw/{BRANCH}"
SITE_BASE = "https://handbook.gitlab.com"

# Sections weighted toward what employees typically ask about. Values are page caps.
DEFAULT_SECTIONS: dict[str, int] = {
    "handbook/people-group": 40,
    "handbook/total-rewards": 30,
    "handbook/people-policies": 15,
    "handbook/company": 25,
    "handbook/communication": 15,
    "handbook/leadership": 15,
    "handbook/hiring": 15,
    "handbook/security": 15,
    "handbook/finance": 10,
    "handbook/tools-and-tips": 10,
}

# Key pages that are always downloaded, whatever the section caps. Section caps take the
# shallowest pages first, so important pages one folder deeper can be missed otherwise.
MUST_INCLUDE: list[str] = [
    # GitLab's values were renamed "Operating Principles" (handbook/values redirects here)
    "content/handbook/company/operating-principles/_index.md",
    "content/handbook/company/operating-principles/ownership-mindset.md",
    "content/handbook/security/password-guidelines.md",
]

MIN_BYTES = 800  # skip stub pages that are mostly front matter or links
MAX_LIST_PAGES = 5  # tree listing pages (100 entries each) per section


@dataclass
class DownloadedPage:
    repo_path: str  # e.g. content/handbook/people-group/relocation.md
    local_path: str  # path relative to the raw directory
    url: str  # public handbook URL


def repo_path_to_url(repo_path: str) -> str:
    """Map a repo path to its public handbook URL.

    content/handbook/people-group/relocation.md -> https://handbook.gitlab.com/handbook/people-group/relocation/
    content/handbook/people-group/_index.md     -> https://handbook.gitlab.com/handbook/people-group/
    """
    rel = repo_path.removeprefix(f"{CONTENT_ROOT}/").removesuffix(".md")
    if rel.endswith("/_index") or rel == "_index":
        rel = rel.removesuffix("_index").rstrip("/")
    return f"{SITE_BASE}/{rel}/" if rel else f"{SITE_BASE}/"


def _list_markdown(client: httpx.Client, section: str) -> list[str]:
    """List markdown file paths under a section, shallow pages first."""
    paths: list[str] = []
    page = 1
    project = quote(PROJECT, safe="")
    while page and page <= MAX_LIST_PAGES:
        resp = _get_with_retry(
            client,
            f"{API_BASE}/projects/{project}/repository/tree?"
            + str(httpx.QueryParams(
                {
                    "path": f"{CONTENT_ROOT}/{section}",
                    "ref": BRANCH,
                    "recursive": "true",
                    "per_page": 100,
                    "page": page,
                }
            )),
        )
        if resp is None:
            break
        resp.raise_for_status()
        paths += [
            e["path"] for e in resp.json() if e["type"] == "blob" and e["path"].endswith(".md")
        ]
        nxt = resp.headers.get("x-next-page", "")
        page = int(nxt) if nxt else 0
    # Overview pages (shallow) first, then alphabetical: deterministic and broad.
    return sorted(paths, key=lambda p: (p.count("/"), p))


def _fetch_page(
    client: httpx.Client, repo_path: str, out_dir: Path, reuse_existing: bool
) -> DownloadedPage | None:
    """Save one page under out_dir; None if it is missing, unreachable or a stub."""
    local = repo_path.removeprefix(f"{CONTENT_ROOT}/")
    dest = out_dir / local
    if reuse_existing and dest.exists() and dest.stat().st_size >= MIN_BYTES:
        return DownloadedPage(repo_path, local, repo_path_to_url(repo_path))
    resp = _get_with_retry(client, f"{RAW_BASE}/{quote(repo_path)}")
    if resp is None or resp.status_code != 200 or len(resp.content) < MIN_BYTES:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return DownloadedPage(repo_path, local, repo_path_to_url(repo_path))


def download_handbook(
    out_dir: Path,
    sections: dict[str, int] | None = None,
    limit: int | None = None,
    client: httpx.Client | None = None,
    must_include: list[str] | None = None,
    reuse_existing: bool = True,
) -> list[DownloadedPage]:
    """Download must-include pages, then up to `limit` pages across `sections`.

    Pages already on disk are reused unless reuse_existing=False. Returns the manifest.
    """
    sections = DEFAULT_SECTIONS if sections is None else sections
    must_include = MUST_INCLUDE if must_include is None else must_include
    own_client = client is None
    client = client or httpx.Client(
        timeout=30, follow_redirects=True, headers={"User-Agent": "agentic-rag-ingest"}
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pages: list[DownloadedPage] = []
    seen: set[str] = set()
    try:
        for repo_path in must_include:
            page = _fetch_page(client, repo_path, out_dir, reuse_existing)
            if page:
                pages.append(page)
                seen.add(repo_path)
            else:
                log.warning("must-include page unavailable: %s", repo_path)

        for section, cap in sections.items():
            got = 0
            for repo_path in _candidates(client, section):
                if got >= cap or (limit is not None and len(pages) >= limit):
                    break
                if repo_path in seen:
                    continue
                page = _fetch_page(client, repo_path, out_dir, reuse_existing)
                if page:
                    pages.append(page)
                    seen.add(repo_path)
                    got += 1
            log.info("section %s: %d pages", section, got)
    finally:
        if own_client:
            client.close()

    (out_dir / "manifest.json").write_text(
        json.dumps([asdict(p) for p in pages], indent=2), encoding="utf-8"
    )
    return pages


def _get_with_retry(client: httpx.Client, url: str, attempts: int = 3) -> httpx.Response | None:
    """GET with simple backoff; returns None (skip the file) if every attempt fails."""
    for i in range(attempts):
        try:
            resp = client.get(url)
            if resp.status_code not in (429, 500, 502, 503, 504):
                return resp
        except httpx.TransportError as e:
            log.debug("attempt %d failed for %s: %s", i + 1, url, e)
        time.sleep(2**i)
    log.warning("giving up on %s", url)
    return None


def _candidates(client: httpx.Client, section: str) -> Iterable[str]:
    try:
        return _list_markdown(client, section)
    except httpx.HTTPError as e:
        log.warning("could not list %s: %s", section, e)
        return []


def load_manifest(raw_dir: Path) -> list[DownloadedPage]:
    data = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    return [DownloadedPage(**d) for d in data]
