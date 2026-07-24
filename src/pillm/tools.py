"""Tool implementations: web_search (SearXNG) and fetch_url (trafilatura)."""
from __future__ import annotations

from typing import List, TypedDict

import httpx
import trafilatura

from .config import SearchCfg


class SearchResult(TypedDict):
    title: str
    url: str
    content: str


def web_search(cfg: SearchCfg, query: str) -> List[SearchResult]:
    """Query a SearXNG instance's JSON API and return the top results.

    Requires SearXNG to have the JSON format enabled in its settings.yml:
        search:
          formats: [html, json]
    """
    resp = httpx.get(
        f"{cfg.searxng_url}/search",
        params={"q": query, "format": "json"},
        timeout=cfg.timeout,
        follow_redirects=True,
        headers={"User-Agent": "pillm/0.1"},
    )
    resp.raise_for_status()
    data = resp.json()
    results: List[SearchResult] = []
    for r in data.get("results", [])[: cfg.max_results]:
        results.append(
            {
                "title": (r.get("title") or "").strip(),
                "url": (r.get("url") or "").strip(),
                "content": (r.get("content") or "").strip(),
            }
        )
    return results


def fetch_url(cfg: SearchCfg, url: str) -> str:
    """Download a page and extract its main readable text.

    Fetches with httpx (honours cfg.timeout — trafilatura's own fetcher does
    not) and uses trafilatura only for extraction."""
    if not url.lower().startswith(("http://", "https://")):
        return "(Refusing to fetch a non-http(s) URL.)"

    resp = httpx.get(
        url,
        timeout=cfg.timeout,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (compatible; pillm/0.1)"},
    )
    resp.raise_for_status()
    downloaded = resp.text

    text = trafilatura.extract(
        downloaded,
        include_comments=False,
        include_tables=True,
        favor_precision=True,
    )
    if not text:
        return "(Could not extract readable content from this page.)"

    if len(text) > cfg.fetch_char_limit:
        text = text[: cfg.fetch_char_limit] + "\n…[truncated]"
    return text
