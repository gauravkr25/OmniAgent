"""Independent Semantic Scholar Graph API connector (public, optional API key)."""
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
)

logger = logging.getLogger(__name__)

S2_API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = "paperId,title,abstract,year,authors,url,openAccessPdf,citationCount,venue,publicationTypes,externalIds"


def _classify_s2_type(pub_types: list[str] | None, venue: str | None, arxiv_id: str | None) -> str:
    lowered = {str(t).lower() for t in (pub_types or [])}
    if "conference" in lowered:
        return "conference-paper"
    if "journalarticle" in lowered:
        return "journal-article"
    if "review" in lowered:
        return "review"
    if "book" in lowered or "booksection" in lowered:
        return "book-chapter"
    if venue and "arxiv" in venue.lower():
        return "preprint"
    if arxiv_id and not venue:
        return "preprint"
    return "unknown"


def parse_semantic_scholar_response(payload: dict[str, Any]) -> list[DiscoveredPaper]:
    out: list[DiscoveredPaper] = []
    for item in payload.get("data") or []:
        title = clean_whitespace(item.get("title"))
        if not title:
            continue

        ext_ids = item.get("externalIds") or {}
        doi = normalize_doi(ext_ids.get("DOI"))
        arxiv_id = normalize_arxiv_id(ext_ids.get("ArXiv"))
        if not arxiv_id and doi and "arxiv." in doi.lower():
            arxiv_id = normalize_arxiv_id(doi)

        oa_pdf = (item.get("openAccessPdf") or {}).get("url")
        if not oa_pdf and arxiv_id:
            oa_pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        venue = clean_whitespace(item.get("venue"))
        pub_type = _classify_s2_type(item.get("publicationTypes"), venue, arxiv_id)
        is_peer_reviewed = infer_peer_reviewed(pub_type, "semantic_scholar", venue)

        paper_id = str(item.get("paperId") or title[:40])
        paper_url = item.get("url") or (
            f"https://www.semanticscholar.org/paper/{paper_id}" if item.get("paperId") else None
        )

        out.append(
            DiscoveredPaper(
                title=title,
                authors=[a.get("name", "").strip() for a in (item.get("authors") or []) if a.get("name")],
                abstract=clean_whitespace(item.get("abstract")),
                publication_year=item.get("year") if isinstance(item.get("year"), int) else None,
                source="semantic_scholar",
                external_id=paper_id,
                paper_url=paper_url,
                pdf_url=oa_pdf,
                doi=doi,
                arxiv_id=arxiv_id,
                citation_count=item.get("citationCount") if isinstance(item.get("citationCount"), int) else None,
                venue=venue,
                publication_type=pub_type,
                is_peer_reviewed=is_peer_reviewed,
            )
        )
    return out


async def search_semantic_scholar_detailed(
    query: str,
    max_results: int = 8,
    api_key: str = "",
    retries: int = 3,
    cache: TTLCache | None = SHARED_CACHE,
    cache_ttl: float = 900.0,
    client: httpx.AsyncClient | None = None,
) -> ProviderSearchResult:
    t0 = time.perf_counter()
    cache_key = ("semantic_scholar", query.strip().lower(), max_results)
    if cache is not None:
        cached_val = cache.get(cache_key)
        if cached_val is not None:
            return ProviderSearchResult(
                provider="semantic_scholar",
                query=query,
                papers=list(cached_val),
                status="ok",
                cached=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    headers = {"User-Agent": "OmniAgent/1.0 (Academic Literature Discovery)"}
    if api_key:
        headers["x-api-key"] = api_key

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        resp, err, http_status, status_label = await fetch_with_retry(
            http_client,
            provider="semantic_scholar",
            url=S2_API_URL,
            params={"query": query[:300], "limit": max_results, "fields": S2_FIELDS},
            headers=headers,
            retries=retries,
        )
        papers: list[DiscoveredPaper] = []
        if resp is not None:
            try:
                papers = parse_semantic_scholar_response(resp.json())
            except Exception as exc:
                err = f"Semantic Scholar JSON parse error: {exc}"
                status_label = "error"
                logger.warning(err)

        if status_label == "ok" and cache is not None:
            cache.set(cache_key, papers, ttl=cache_ttl)

        return ProviderSearchResult(
            provider="semantic_scholar",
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


async def search_semantic_scholar(
    query: str,
    max_results: int = 8,
    api_key: str = "",
    retries: int = 3,
) -> list[DiscoveredPaper]:
    res = await search_semantic_scholar_detailed(
        query=query,
        max_results=max_results,
        api_key=api_key,
        retries=retries,
    )
    return res.papers
