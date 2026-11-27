"""Independent Crossref Works API connector (public, optional polite-pool email)."""
from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from app.research.connectors.base import (
    SHARED_CACHE,
    DiscoveredPaper,
    ProviderSearchResult,
    TTLCache,
    clean_whitespace,
    fetch_with_retry,
    infer_peer_reviewed,
    normalize_arxiv_id,
    normalize_doi,
    strip_jats,
)

logger = logging.getLogger(__name__)

CROSSREF_API_URL = "https://api.crossref.org/works"

CROSSREF_TYPE_MAP = {
    "journal-article": "journal-article",
    "proceedings-article": "conference-paper",
    "book-chapter": "book-chapter",
    "book": "book",
    "monograph": "book",
    "posted-content": "preprint",
    "dataset": "dataset",
    "reference-entry": "book-chapter",
}


def parse_crossref_response(payload: dict[str, Any]) -> list[DiscoveredPaper]:
    items = (payload.get("message") or {}).get("items") or []
    out: list[DiscoveredPaper] = []
    for item in items:
        titles = item.get("title") or []
        title = strip_jats(titles[0]) if titles else None
        if not title:
            continue
        # Guard against doubled Crossref titles ("Title Title")
        if len(title) >= 20 and len(title) % 2 == 1 and title[len(title) // 2] == " ":
            half = len(title) // 2
            if title[:half].strip().lower() == title[half + 1 :].strip().lower():
                title = title[:half].strip()

        authors: list[str] = []
        for a in item.get("author") or []:
            name = " ".join(p for p in [a.get("given"), a.get("family")] if p).strip()
            if not name and a.get("name"):
                name = str(a["name"]).strip()
            if name:
                authors.append(name)

        year: int | None = None
        for date_key in ("published-print", "published-online", "issued", "created"):
            parts = ((item.get(date_key) or {}).get("date-parts") or [[]])[0]
            if parts and isinstance(parts[0], int):
                year = parts[0]
                break

        doi = normalize_doi(item.get("DOI"))
        arxiv_id = normalize_arxiv_id(doi) if doi and "arxiv." in doi.lower() else None

        pdf_url = None
        for link in item.get("link") or []:
            if link.get("content-type") == "application/pdf" and link.get("URL"):
                pdf_url = str(link["URL"])
                break

        containers = item.get("container-title") or []
        venue = clean_whitespace(containers[0]) if containers else None
        if not venue:
            institution = item.get("institution") or []
            if institution and isinstance(institution[0], dict):
                venue = clean_whitespace(institution[0].get("name"))

        raw_type = str(item.get("type") or "").lower().strip()
        pub_type = CROSSREF_TYPE_MAP.get(raw_type, raw_type or "unknown")
        is_peer_reviewed = infer_peer_reviewed(pub_type, "crossref", venue)

        paper_url = item.get("URL") or (f"https://doi.org/{doi}" if doi else None)
        out.append(
            DiscoveredPaper(
                title=title,
                authors=authors,
                abstract=strip_jats(item.get("abstract")),
                publication_year=year,
                source="crossref",
                external_id=doi or title[:60],
                paper_url=paper_url,
                pdf_url=pdf_url,
                doi=doi,
                arxiv_id=arxiv_id,
                citation_count=item.get("is-referenced-by-count"),
                venue=venue,
                publication_type=pub_type,
                is_peer_reviewed=is_peer_reviewed,
            )
        )
    return out


async def search_crossref_detailed(
    query: str,
    max_results: int = 8,
    contact_email: str = "",
    retries: int = 3,
    cache: TTLCache | None = SHARED_CACHE,
    cache_ttl: float = 900.0,
    client: httpx.AsyncClient | None = None,
) -> ProviderSearchResult:
    t0 = time.perf_counter()
    cache_key = ("crossref", query.strip().lower(), max_results)
    if cache is not None:
        cached_val = cache.get(cache_key)
        if cached_val is not None:
            return ProviderSearchResult(
                provider="crossref",
                query=query,
                papers=list(cached_val),
                status="ok",
                cached=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    headers = (
        {"User-Agent": f"OmniAgent/1.0 (mailto:{contact_email})"}
        if contact_email
        else {"User-Agent": "OmniAgent/1.0 (Academic Literature Discovery)"}
    )
    params = {
        "query": query[:300],
        "rows": max_results,
    }

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        resp, err, http_status, status_label = await fetch_with_retry(
            http_client,
            provider="crossref",
            url=CROSSREF_API_URL,
            params=params,
            headers=headers,
            retries=retries,
        )
        papers: list[DiscoveredPaper] = []
        if resp is not None:
            try:
                papers = parse_crossref_response(resp.json())
            except Exception as exc:
                err = f"Crossref JSON parse error: {exc}"
                status_label = "error"
                logger.warning(err)

        if status_label == "ok" and cache is not None:
            cache.set(cache_key, papers, ttl=cache_ttl)

        return ProviderSearchResult(
            provider="crossref",
            query=query,
            papers=papers,
            status=status_label,
            error=err,
            http_status=http_status,
            cached=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    finally:
        if owns_client:
            await http_client.aclose()


async def search_crossref(
    query: str,
    max_results: int = 8,
    contact_email: str = "",
    retries: int = 3,
) -> list[DiscoveredPaper]:
    res = await search_crossref_detailed(
        query=query,
        max_results=max_results,
        contact_email=contact_email,
        retries=retries,
    )
    return res.papers
