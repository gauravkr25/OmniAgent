"""Independent OpenAlex Works API connector (public, optional API key or polite email)."""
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
    reconstruct_openalex_abstract,
)

logger = logging.getLogger(__name__)

OPENALEX_API_URL = "https://api.openalex.org/works"

OPENALEX_TYPE_MAP = {
    "article": "journal-article",
    "journal-article": "journal-article",
    "proceedings-article": "conference-paper",
    "preprint": "preprint",
    "book-chapter": "book-chapter",
    "book": "book",
    "review": "review",
    "dataset": "dataset",
}


def _extract_arxiv_from_openalex(item: dict[str, Any]) -> str | None:
    doi = normalize_doi(item.get("doi") or (item.get("ids") or {}).get("doi"))
    if doi and "arxiv." in doi.lower():
        return normalize_arxiv_id(doi)
    for loc in item.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        for url_key in ("landing_page_url", "pdf_url"):
            u = str(loc.get(url_key) or "")
            if "arxiv.org" in u.lower():
                aid = normalize_arxiv_id(u)
                if aid:
                    return aid
    return None


def parse_openalex_response(payload: dict[str, Any]) -> list[DiscoveredPaper]:
    results = payload.get("results") or []
    out: list[DiscoveredPaper] = []

    for item in results:
        title = clean_whitespace(item.get("display_name") or item.get("title"))
        if not title:
            continue

        authors: list[str] = []
        for authorship in item.get("authorships") or []:
            author_obj = authorship.get("author") or {}
            name = clean_whitespace(author_obj.get("display_name") or authorship.get("raw_author_name"))
            if name:
                authors.append(name)

        year = item.get("publication_year")
        if not isinstance(year, int):
            year = None

        ids = item.get("ids") or {}
        openalex_id = str(item.get("id") or ids.get("openalex") or title[:60])
        ext_id = openalex_id.rstrip("/").split("/")[-1] if openalex_id.startswith("http") else openalex_id
        doi = normalize_doi(item.get("doi") or ids.get("doi"))
        arxiv_id = _extract_arxiv_from_openalex(item)

        primary_loc = item.get("primary_location") or {}
        source_obj = primary_loc.get("source") or {}
        venue = clean_whitespace(source_obj.get("display_name"))
        source_type = str(source_obj.get("type") or "").lower()

        raw_type = str(item.get("type") or "").lower().strip()
        pub_type = OPENALEX_TYPE_MAP.get(raw_type, raw_type or "unknown")
        if source_type == "conference" and pub_type == "journal-article":
            pub_type = "conference-paper"
        elif source_type == "repository" and pub_type in ("article", "journal-article", "unknown"):
            pub_type = "preprint"

        is_peer_reviewed = infer_peer_reviewed(pub_type, "openalex", venue)

        oa = item.get("open_access") or {}
        best_oa = item.get("best_oa_location") or {}
        pdf_url = best_oa.get("pdf_url") or primary_loc.get("pdf_url") or oa.get("oa_url")
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        paper_url = (
            primary_loc.get("landing_page_url")
            or (f"https://doi.org/{doi}" if doi else None)
            or (openalex_id if openalex_id.startswith("http") else f"https://openalex.org/{ext_id}")
        )

        abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        cites = item.get("cited_by_count")
        citation_count = cites if isinstance(cites, int) else None

        out.append(
            DiscoveredPaper(
                title=title,
                authors=authors,
                abstract=abstract,
                publication_year=year,
                source="openalex",
                external_id=ext_id,
                paper_url=paper_url,
                pdf_url=pdf_url,
                doi=doi,
                arxiv_id=arxiv_id,
                citation_count=citation_count,
                venue=venue,
                publication_type=pub_type,
                is_peer_reviewed=is_peer_reviewed,
            )
        )
    return out


async def search_openalex_detailed(
    query: str,
    max_results: int = 8,
    api_key: str = "",
    contact_email: str = "",
    retries: int = 3,
    cache: TTLCache | None = SHARED_CACHE,
    cache_ttl: float = 900.0,
    client: httpx.AsyncClient | None = None,
) -> ProviderSearchResult:
    t0 = time.perf_counter()
    cache_key = ("openalex", query.strip().lower(), max_results)
    if cache is not None:
        cached_val = cache.get(cache_key)
        if cached_val is not None:
            return ProviderSearchResult(
                provider="openalex",
                query=query,
                papers=list(cached_val),
                status="ok",
                cached=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    params: dict[str, Any] = {
        "search": query[:300],
        "per-page": max_results,
        "select": "id,doi,ids,display_name,publication_year,type,cited_by_count,authorships,primary_location,best_oa_location,locations,open_access,abstract_inverted_index",
    }
    if contact_email:
        params["mailto"] = contact_email
    if api_key:
        params["api_key"] = api_key

    headers = (
        {"User-Agent": f"OmniAgent/1.0 (mailto:{contact_email})"}
        if contact_email
        else {"User-Agent": "OmniAgent/1.0 (Academic Literature Discovery)"}
    )

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        resp, err, http_status, status_label = await fetch_with_retry(
            http_client,
            provider="openalex",
            url=OPENALEX_API_URL,
            params=params,
            headers=headers,
            retries=retries,
        )
        papers: list[DiscoveredPaper] = []
        if resp is not None:
            try:
                papers = parse_openalex_response(resp.json())
            except Exception as exc:
                err = f"OpenAlex JSON parse error: {exc}"
                status_label = "error"
                logger.warning(err)

        if status_label == "ok" and cache is not None:
            cache.set(cache_key, papers, ttl=cache_ttl)

        return ProviderSearchResult(
            provider="openalex",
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


async def search_openalex(
    query: str,
    max_results: int = 8,
    api_key: str = "",
    contact_email: str = "",
    retries: int = 3,
) -> list[DiscoveredPaper]:
    res = await search_openalex_detailed(
        query=query,
        max_results=max_results,
        api_key=api_key,
        contact_email=contact_email,
        retries=retries,
    )
    return res.papers
