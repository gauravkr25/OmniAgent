"""Unified academic literature discovery across arXiv, Crossref, OpenAlex, and Semantic Scholar."""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.rag.embeddings import cosine_similarity, local_embed_texts
from app.research.connectors import (
    PEER_REVIEWED_TYPES,
    PREPRINT_TYPES,
    SHARED_CACHE,
    DiscoveredPaper,
    ProviderSearchResult,
    TTLCache,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
    parse_arxiv_feed,
    parse_crossref_response,
    parse_openalex_response,
    parse_semantic_scholar_response,
    search_arxiv,
    search_arxiv_detailed,
    search_crossref,
    search_crossref_detailed,
    search_openalex,
    search_openalex_detailed,
    search_semantic_scholar,
    search_semantic_scholar_detailed,
)
from app.research.validation import (
    validate_and_verify_bibliography,
    validate_paper_record,
)

logger = logging.getLogger(__name__)

# Backward-compatible helper alias
_normalize_arxiv_id = normalize_arxiv_id


@dataclass
class DiscoveryReport:
    query: str
    papers: list[DiscoveredPaper] = field(default_factory=list)
    provider_results: list[ProviderSearchResult] = field(default_factory=list)
    rejected_papers: list[dict[str, Any]] = field(default_factory=list)
    total_raw: int = 0
    total_deduped: int = 0

    @property
    def provider_statuses(self) -> list[dict[str, Any]]:
        return [r.to_summary() for r in self.provider_results]


def _merge_paper_metadata(existing: DiscoveredPaper, incoming: DiscoveredPaper) -> None:
    """Merge non-empty fields from incoming duplicate into existing without fabricating metadata."""
    for src in incoming.all_sources:
        if src not in existing.all_sources:
            existing.all_sources.append(src)
    for src, url in incoming.source_urls.items():
        if url and src not in existing.source_urls:
            existing.source_urls[src] = url
    if incoming.paper_url and incoming.source not in existing.source_urls:
        existing.source_urls[incoming.source] = incoming.paper_url

    # Prefer longer authentic abstract
    if not existing.abstract and incoming.abstract:
        existing.abstract = incoming.abstract
    elif incoming.abstract and existing.abstract and len(incoming.abstract) > len(existing.abstract) + 40:
        existing.abstract = incoming.abstract

    if not existing.pdf_url and incoming.pdf_url:
        existing.pdf_url = incoming.pdf_url
    if not existing.paper_url and incoming.paper_url:
        existing.paper_url = incoming.paper_url
    if not existing.doi and incoming.doi:
        existing.doi = incoming.doi
    if not existing.arxiv_id and incoming.arxiv_id:
        existing.arxiv_id = incoming.arxiv_id
    if (not existing.authors and incoming.authors) or (
        incoming.authors and len(incoming.authors) > len(existing.authors)
    ):
        existing.authors = incoming.authors
    if not existing.publication_year and incoming.publication_year:
        existing.publication_year = incoming.publication_year

    if incoming.citation_count is not None and (
        existing.citation_count is None or incoming.citation_count > existing.citation_count
    ):
        existing.citation_count = incoming.citation_count

    # Upgrade publication status/venue if incoming is a verified peer-reviewed match for a preprint
    if existing.is_peer_reviewed is not True and incoming.is_peer_reviewed is True:
        existing.is_peer_reviewed = True
        if incoming.publication_type in PEER_REVIEWED_TYPES:
            existing.publication_type = incoming.publication_type
        if incoming.venue:
            existing.venue = incoming.venue
    else:
        if (not existing.venue or existing.venue.lower().startswith("arxiv")) and incoming.venue:
            existing.venue = incoming.venue
        if existing.publication_type in ("unknown", "other") and incoming.publication_type not in ("unknown", "other"):
            existing.publication_type = incoming.publication_type
        if existing.is_peer_reviewed is None and incoming.is_peer_reviewed is not None:
            existing.is_peer_reviewed = incoming.is_peer_reviewed


def deduplicate_papers(papers: list[DiscoveredPaper]) -> list[DiscoveredPaper]:
    """Deduplicate papers by DOI, normalized arXiv ID (across all providers), or normalized title."""
    by_key: dict[str, DiscoveredPaper] = {}
    ordered: list[DiscoveredPaper] = []

    for p in papers:
        keys: list[str] = []
        norm_doi = normalize_doi(p.doi)
        if norm_doi:
            keys.append(f"doi:{norm_doi.lower()}")
        aid = p.arxiv_id or (normalize_arxiv_id(p.external_id) if p.source == "arxiv" else None)
        if aid:
            keys.append(f"arxiv:{aid.lower()}")
        norm_t = normalize_title(p.title)
        if norm_t:
            keys.append(f"title:{norm_t}")

        existing: DiscoveredPaper | None = None
        for k in keys:
            if k in by_key:
                existing = by_key[k]
                break

        if existing is None:
            ordered.append(p)
            for k in keys:
                by_key[k] = p
        else:
            _merge_paper_metadata(existing, p)
            # Also register any newly merged keys (e.g. DOI or arXiv ID discovered from incoming)
            extra_keys = list(keys)
            if existing.doi:
                extra_keys.append(f"doi:{existing.doi.lower()}")
            if existing.arxiv_id:
                extra_keys.append(f"arxiv:{existing.arxiv_id.lower()}")
            for k in extra_keys:
                by_key[k] = existing

    return ordered


def rank_papers(query: str, papers: list[DiscoveredPaper]) -> list[DiscoveredPaper]:
    """Rank papers by semantic similarity, lexical overlap, recency, citations, and metadata richness."""
    if not papers:
        return []

    texts = [query] + [f"{p.title}. {p.abstract or ''}" for p in papers]
    vectors = local_embed_texts(texts)
    q_vec = vectors[0]
    p_vecs = vectors[1:]

    q_terms = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 1}

    for p, p_vec in zip(papers, p_vecs):
        sem = max(0.0, cosine_similarity(q_vec, p_vec))

        t_terms = {t for t in re.findall(r"[a-z0-9]+", p.title.lower()) if len(t) > 1}
        a_terms = {t for t in re.findall(r"[a-z0-9]+", (p.abstract or "").lower()) if len(t) > 1}
        title_overlap = len(q_terms & t_terms) / max(1, len(q_terms))
        body_overlap = len(q_terms & (t_terms | a_terms)) / max(1, len(q_terms))

        recency = 0.0
        if p.publication_year:
            recency = max(0.0, min(1.0, (p.publication_year - 2016) / 10.0))

        cites = 0.0
        if p.citation_count and p.citation_count > 0:
            cites = min(1.0, (p.citation_count ** 0.5) / 25.0)

        pdf_bonus = 0.04 if p.pdf_url else 0.0
        abs_bonus = 0.07 if p.abstract else 0.0
        peer_bonus = 0.03 if p.is_peer_reviewed is True else 0.0

        score = (
            0.46 * sem
            + 0.18 * title_overlap
            + 0.10 * body_overlap
            + 0.06 * recency
            + 0.06 * cites
            + pdf_bonus
            + abs_bonus
            + peer_bonus
        )
        p.relevance_score = round(min(1.0, score), 4)

    return sorted(papers, key=lambda x: x.relevance_score, reverse=True)


async def discover_papers(
    query: str,
    expanded_queries: list[str] | None = None,
    settings: Settings | None = None,
    providers: list[str] | None = None,
    max_results_per_provider: int = 8,
    max_papers: int = 12,
    cache: TTLCache | None = SHARED_CACHE,
    verify_dois_online: bool = False,
    min_relevance: float | None = None,
) -> DiscoveryReport:
    """
    Query arXiv, Crossref, OpenAlex, and Semantic Scholar concurrently, deduplicate, and rank results.
    Never fails the entire discovery pass if one provider errors or is rate-limited.
    """
    s = settings or Settings()
    active_providers = providers or [
        p.strip().lower() for p in (s.research_providers or "arxiv,crossref,openalex,semantic_scholar").split(",") if p.strip()
    ]
    search_queries: list[str] = []
    for q in [query] + list(expanded_queries or []):
        q_clean = (q or "").strip()
        if q_clean and q_clean not in search_queries:
            search_queries.append(q_clean)
    if not search_queries:
        return DiscoveryReport(query=query)

    # Use primary query across all 4 providers, plus secondary expanded query on arXiv & OpenAlex for breadth
    tasks: list[asyncio.Future | Any] = []
    ttl = float(getattr(s, "research_cache_ttl_seconds", 900))
    retries = int(getattr(s, "http_retries", 3))

    primary_q = search_queries[0]
    secondary_q = search_queries[1] if len(search_queries) > 1 else None

    if "arxiv" in active_providers:
        tasks.append(search_arxiv_detailed(primary_q, max_results=max_results_per_provider, retries=retries, cache=cache, cache_ttl=ttl))
        if secondary_q:
            tasks.append(search_arxiv_detailed(secondary_q, max_results=max(4, max_results_per_provider // 2), retries=retries, cache=cache, cache_ttl=ttl))

    if "crossref" in active_providers:
        tasks.append(
            search_crossref_detailed(
                primary_q,
                max_results=max_results_per_provider,
                contact_email=s.contact_email,
                retries=retries,
                cache=cache,
                cache_ttl=ttl,
            )
        )

    if "openalex" in active_providers:
        tasks.append(
            search_openalex_detailed(
                primary_q,
                max_results=max_results_per_provider,
                api_key=s.openalex_api_key,
                contact_email=s.contact_email,
                retries=retries,
                cache=cache,
                cache_ttl=ttl,
            )
        )
        if secondary_q:
            tasks.append(
                search_openalex_detailed(
                    secondary_q,
                    max_results=max(4, max_results_per_provider // 2),
                    api_key=s.openalex_api_key,
                    contact_email=s.contact_email,
                    retries=retries,
                    cache=cache,
                    cache_ttl=ttl,
                )
            )

    if "semantic_scholar" in active_providers:
        tasks.append(
            search_semantic_scholar_detailed(
                primary_q,
                max_results=max_results_per_provider,
                api_key=s.semantic_scholar_api_key,
                retries=retries,
                cache=cache,
                cache_ttl=ttl,
            )
        )

    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    provider_results: list[ProviderSearchResult] = []
    raw_papers: list[DiscoveredPaper] = []
    for item in raw_results:
        if isinstance(item, ProviderSearchResult):
            provider_results.append(item)
            raw_papers.extend(item.papers)
        elif isinstance(item, Exception):
            logger.warning("Unexpected discovery connector error: %s", item)
            provider_results.append(
                ProviderSearchResult(provider="unknown", query=primary_q, status="error", error=str(item))
            )

    deduped = deduplicate_papers(raw_papers)
    ranked = rank_papers(query, deduped)
    validation_report = await validate_and_verify_bibliography(
        ranked[: max(max_papers * 2, max_papers + 4)],
        contact_email=s.contact_email,
        verify_online=verify_dois_online,
        min_relevance=min_relevance,
    )
    approved = validation_report.approved[:max_papers]

    return DiscoveryReport(
        query=query,
        papers=approved,
        provider_results=provider_results,
        rejected_papers=validation_report.rejected,
        total_raw=len(raw_papers),
        total_deduped=len(deduped),
    )


__all__ = [
    "DiscoveredPaper",
    "ProviderSearchResult",
    "DiscoveryReport",
    "SHARED_CACHE",
    "PEER_REVIEWED_TYPES",
    "PREPRINT_TYPES",
    "normalize_title",
    "normalize_doi",
    "normalize_arxiv_id",
    "_normalize_arxiv_id",
    "parse_arxiv_feed",
    "parse_crossref_response",
    "parse_openalex_response",
    "parse_semantic_scholar_response",
    "search_arxiv",
    "search_arxiv_detailed",
    "search_crossref",
    "search_crossref_detailed",
    "search_openalex",
    "search_openalex_detailed",
    "search_semantic_scholar",
    "search_semantic_scholar_detailed",
    "deduplicate_papers",
    "rank_papers",
    "discover_papers",
    "validate_paper_record",
    "validate_and_verify_bibliography",
]
