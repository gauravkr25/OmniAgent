"""Independent arXiv Atom API connector (public, no API key required)."""
from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET

import httpx

from app.research.connectors.base import (
    SHARED_CACHE,
    DiscoveredPaper,
    ProviderSearchResult,
    TTLCache,
    clean_whitespace,
    fetch_with_retry,
    normalize_arxiv_id,
    normalize_doi,
)

logger = logging.getLogger(__name__)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

ARXIV_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "compare", "developments",
    "explain", "for", "from", "how", "identify", "in", "into", "is", "its", "latest",
    "major", "of", "on", "or", "recent", "survey", "the", "their", "these", "this",
    "to", "using", "what", "which", "with",
}


def parse_arxiv_feed(xml_text: str) -> list[DiscoveredPaper]:
    root = ET.fromstring(xml_text)
    papers: list[DiscoveredPaper] = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ARXIV_NS) or "").strip()
        arxiv_id = normalize_arxiv_id(raw_id)
        ext_id = arxiv_id or raw_id
        title = clean_whitespace(entry.findtext("atom:title", default="", namespaces=ARXIV_NS)) or ""
        if not title:
            continue

        abstract = clean_whitespace(entry.findtext("atom:summary", default="", namespaces=ARXIV_NS))
        authors = [
            clean_whitespace(a.findtext("atom:name", default="", namespaces=ARXIV_NS)) or ""
            for a in entry.findall("atom:author", ARXIV_NS)
        ]
        authors = [a for a in authors if a]

        published = entry.findtext("atom:published", default="", namespaces=ARXIV_NS) or ""
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

        doi_el = entry.find("arxiv:doi", ARXIV_NS)
        doi = normalize_doi(doi_el.text if doi_el is not None and doi_el.text else None)

        journal_ref_el = entry.find("arxiv:journal_ref", ARXIV_NS)
        journal_ref = clean_whitespace(journal_ref_el.text if journal_ref_el is not None else None)

        primary_cat_el = entry.find("arxiv:primary_category", ARXIV_NS)
        primary_cat = primary_cat_el.attrib.get("term") if primary_cat_el is not None else None
        venue = journal_ref or (f"arXiv ({primary_cat})" if primary_cat else "arXiv")

        pdf_url = None
        paper_url = raw_id or None
        for link in entry.findall("atom:link", ARXIV_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
            elif link.attrib.get("rel") == "alternate":
                paper_url = link.attrib.get("href") or paper_url
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        if not paper_url and arxiv_id:
            paper_url = f"https://arxiv.org/abs/{arxiv_id}"

        papers.append(
            DiscoveredPaper(
                title=title,
                authors=authors,
                abstract=abstract,
                publication_year=year,
                source="arxiv",
                external_id=ext_id,
                paper_url=paper_url,
                pdf_url=pdf_url,
                doi=doi,
                arxiv_id=arxiv_id,
                venue=venue,
                publication_type="preprint",
                is_peer_reviewed=False,
            )
        )
    return papers


def _build_arxiv_terms(query: str) -> list[str]:
    raw_terms = [t for t in re.findall(r"[A-Za-z0-9-]+", query) if len(t) > 1]
    return [t for t in raw_terms if t.lower() not in ARXIV_STOPWORDS][:5] or raw_terms[:5]


async def search_arxiv_detailed(
    query: str,
    max_results: int = 8,
    retries: int = 3,
    cache: TTLCache | None = SHARED_CACHE,
    cache_ttl: float = 900.0,
    client: httpx.AsyncClient | None = None,
) -> ProviderSearchResult:
    t0 = time.perf_counter()
    cache_key = ("arxiv", query.strip().lower(), max_results)
    if cache is not None:
        cached_val = cache.get(cache_key)
        if cached_val is not None:
            return ProviderSearchResult(
                provider="arxiv",
                query=query,
                papers=list(cached_val),
                status="ok",
                cached=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    terms = _build_arxiv_terms(query)
    if not terms:
        return ProviderSearchResult(provider="arxiv", query=query, papers=[], status="ok")

    search_query = " AND ".join(f"all:{t}" for t in terms[:4])
    headers = {"User-Agent": "OmniAgent/1.0 (Academic Literature Discovery)"}

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        resp, err, http_status, status_label = await fetch_with_retry(
            http_client,
            provider="arxiv",
            url=ARXIV_API_URL,
            params={"search_query": search_query, "start": 0, "max_results": max_results, "sortBy": "relevance"},
            headers=headers,
            retries=retries,
        )
        papers: list[DiscoveredPaper] = []
        if resp is not None:
            try:
                papers = parse_arxiv_feed(resp.text)
            except ET.ParseError as exc:
                err = f"arXiv XML parse error: {exc}"
                status_label = "error"
                logger.warning(err)

        # Broaden query with top-3 AND / OR fallback if overly restrictive AND returned too few results
        if status_label == "ok" and len(papers) < 2 and len(terms) > 2:
            fallback_q = " OR ".join(f"all:{t}" for t in terms[:3])
            resp2, err2, status2, label2 = await fetch_with_retry(
                http_client,
                provider="arxiv",
                url=ARXIV_API_URL,
                params={"search_query": fallback_q, "start": 0, "max_results": max_results, "sortBy": "relevance"},
                headers=headers,
                retries=retries,
            )
            if resp2 is not None:
                try:
                    extra = parse_arxiv_feed(resp2.text)
                    seen = {p.external_id for p in papers}
                    for p in extra:
                        if p.external_id not in seen:
                            papers.append(p)
                            seen.add(p.external_id)
                except ET.ParseError:
                    pass
            elif not papers and err2:
                err, http_status, status_label = err2, status2, label2

        if status_label == "ok" and cache is not None:
            cache.set(cache_key, papers, ttl=cache_ttl)

        return ProviderSearchResult(
            provider="arxiv",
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


async def search_arxiv(query: str, max_results: int = 8, retries: int = 3) -> list[DiscoveredPaper]:
    res = await search_arxiv_detailed(query=query, max_results=max_results, retries=retries)
    return res.papers
