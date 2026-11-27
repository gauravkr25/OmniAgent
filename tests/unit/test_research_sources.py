"""Unit tests for arXiv, Crossref, OpenAlex, Semantic Scholar connectors, dedup, ranking, caching, and errors."""
from __future__ import annotations

import httpx
import pytest

from app.core.config import Settings
from app.research.connectors.base import TTLCache, reconstruct_openalex_abstract
from app.research.sources import (
    DiscoveredPaper,
    deduplicate_papers,
    discover_papers,
    parse_arxiv_feed,
    parse_crossref_response,
    parse_openalex_response,
    parse_semantic_scholar_response,
    rank_papers,
    search_arxiv_detailed,
    search_crossref_detailed,
    search_openalex_detailed,
    search_semantic_scholar_detailed,
)

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <published>2024-01-22T00:00:00Z</published>
    <title>Retrieval-Augmented Generation for Knowledge-Intensive Tasks</title>
    <summary>We study retrieval-augmented generation models combining dense passage retrieval with seq2seq generation.</summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Roe</name></author>
    <arxiv:primary_category term="cs.CL"/>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2401.12345v1"/>
    <link title="pdf" rel="related" type="application/pdf" href="https://arxiv.org/pdf/2401.12345v1"/>
    <arxiv:doi>10.1000/rag.2024</arxiv:doi>
  </entry>
</feed>
"""

SAMPLE_CROSSREF_JSON = {
    "message": {
        "items": [
            {
                "DOI": "10.1145/3613904.3642108",
                "title": ["Corrective RAG and <i>Hybrid</i> Retrieval for Education"],
                "author": [{"given": "Ada", "family": "Lovelace"}, {"given": "Alan", "family": "Turing"}],
                "abstract": "<jats:p>A peer-reviewed evaluation of hybrid retrieval in educational tutoring.</jats:p>",
                "published-print": {"date-parts": [[2025, 4]]},
                "URL": "https://dx.doi.org/10.1145/3613904.3642108",
                "container-title": ["Proceedings of the ACM CHI Conference"],
                "type": "proceedings-article",
                "is-referenced-by-count": 29,
                "link": [{"URL": "https://dl.acm.org/doi/pdf/10.1145/3613904.3642108", "content-type": "application/pdf"}],
            },
            {
                "DOI": "10.48550/arXiv.2401.15884",
                "title": ["Corrective Retrieval Augmented Generation"],
                "author": [{"given": "Shi-Qi", "family": "Yan"}],
                "issued": {"date-parts": [[2024]]},
                "URL": "https://doi.org/10.48550/arXiv.2401.15884",
                "type": "posted-content",
            },
        ]
    }
}

SAMPLE_OPENALEX_JSON = {
    "results": [
        {
            "id": "https://openalex.org/W4391234567",
            "doi": "https://doi.org/10.1007/s40593-024-00412-1",
            "display_name": "Personalized AI Tutoring Systems Using Large Language Models",
            "publication_year": 2024,
            "type": "article",
            "cited_by_count": 64,
            "authorships": [
                {"author": {"display_name": "Grace Hopper"}},
                {"author": {"display_name": "Donald Knuth"}},
            ],
            "primary_location": {
                "landing_page_url": "https://link.springer.com/article/10.1007/s40593-024-00412-1",
                "pdf_url": "https://link.springer.com/content/pdf/10.1007/s40593-024-00412-1.pdf",
                "source": {"display_name": "International Journal of Artificial Intelligence in Education", "type": "journal"},
            },
            "open_access": {"oa_url": "https://link.springer.com/content/pdf/10.1007/s40593-024-00412-1.pdf"},
            "abstract_inverted_index": {
                "Personalized": [0],
                "AI": [1],
                "tutoring": [2],
                "improves": [3],
                "student": [4],
                "mastery.": [5],
            },
        }
    ]
}

SAMPLE_S2_JSON = {
    "data": [
        {
            "paperId": "abc123def",
            "title": "Repository-Level Code Understanding with Large Language Models",
            "abstract": "We benchmark LLM-based code repository understanding across multi-file patches.",
            "year": 2024,
            "authors": [{"name": "Linus Dev"}, {"name": "Ken Code"}],
            "url": "https://www.semanticscholar.org/paper/abc123def",
            "openAccessPdf": {"url": "https://arxiv.org/pdf/2402.09999.pdf"},
            "citationCount": 115,
            "venue": "ICSE",
            "publicationTypes": ["Conference"],
            "externalIds": {"DOI": "10.1145/3597503.3639100", "ArXiv": "2402.09999"},
        }
    ]
}


def test_parse_arxiv_feed():
    papers = parse_arxiv_feed(SAMPLE_ARXIV_XML)
    assert len(papers) == 1
    p = papers[0]
    assert p.external_id == "2401.12345"
    assert p.arxiv_id == "2401.12345"
    assert p.publication_year == 2024
    assert p.authors == ["Jane Doe", "John Roe"]
    assert p.doi == "10.1000/rag.2024"
    assert p.publication_type == "preprint"
    assert p.is_peer_reviewed is False
    assert p.source == "arxiv"
    assert "pdf" in (p.pdf_url or "")


def test_parse_crossref_peer_reviewed_and_preprint():
    papers = parse_crossref_response(SAMPLE_CROSSREF_JSON)
    assert len(papers) == 2

    conf = papers[0]
    assert conf.source == "crossref"
    assert conf.title == "Corrective RAG and Hybrid Retrieval for Education"
    assert conf.authors == ["Ada Lovelace", "Alan Turing"]
    assert conf.publication_year == 2025
    assert conf.doi == "10.1145/3613904.3642108"
    assert conf.venue == "Proceedings of the ACM CHI Conference"
    assert conf.publication_type == "conference-paper"
    assert conf.is_peer_reviewed is True
    assert conf.abstract == "A peer-reviewed evaluation of hybrid retrieval in educational tutoring."

    preprint = papers[1]
    assert preprint.arxiv_id == "2401.15884"
    assert preprint.publication_type == "preprint"
    assert preprint.is_peer_reviewed is False
    # Never fabricate missing abstracts
    assert preprint.abstract is None


def test_parse_openalex_reconstructs_abstract_and_peer_review():
    assert reconstruct_openalex_abstract({"Hello": [0], "world.": [1]}) == "Hello world."
    assert reconstruct_openalex_abstract(None) is None

    papers = parse_openalex_response(SAMPLE_OPENALEX_JSON)
    assert len(papers) == 1
    p = papers[0]
    assert p.source == "openalex"
    assert p.doi == "10.1007/s40593-024-00412-1"
    assert p.publication_year == 2024
    assert p.authors == ["Grace Hopper", "Donald Knuth"]
    assert p.venue == "International Journal of Artificial Intelligence in Education"
    assert p.publication_type == "journal-article"
    assert p.is_peer_reviewed is True
    assert p.abstract == "Personalized AI tutoring improves student mastery."
    assert p.citation_count == 64


def test_parse_semantic_scholar_extracts_arxiv_doi_and_type():
    papers = parse_semantic_scholar_response(SAMPLE_S2_JSON)
    assert len(papers) == 1
    p = papers[0]
    assert p.source == "semantic_scholar"
    assert p.arxiv_id == "2402.09999"
    assert p.doi == "10.1145/3597503.3639100"
    assert p.venue == "ICSE"
    assert p.publication_type == "conference-paper"
    assert p.is_peer_reviewed is True
    assert p.paper_url == "https://www.semanticscholar.org/paper/abc123def"


def test_deduplicate_by_doi_arxiv_id_and_title_with_preprint_upgrade():
    # 1. Duplicate by DOI
    p1 = DiscoveredPaper(
        title="Retrieval-Augmented Generation Survey",
        authors=["Alice"],
        abstract=None,
        publication_year=2024,
        source="crossref",
        external_id="10.1000/xyz",
        doi="10.1000/xyz",
        paper_url="https://doi.org/10.1000/xyz",
        publication_type="journal-article",
        is_peer_reviewed=True,
        venue="IEEE TKDE",
    )
    p2 = DiscoveredPaper(
        title="Retrieval-Augmented Generation Survey!",
        authors=["Alice", "Bob"],
        abstract="A comprehensive survey of RAG architectures and benchmarks.",
        publication_year=2024,
        source="semantic_scholar",
        external_id="s2-123",
        doi="https://doi.org/10.1000/XYZ",
        paper_url="https://www.semanticscholar.org/paper/s2-123",
        pdf_url="https://example.org/rag.pdf",
        citation_count=42,
    )
    deduped = deduplicate_papers([p1, p2])
    assert len(deduped) == 1
    merged = deduped[0]
    assert set(merged.all_sources) == {"crossref", "semantic_scholar"}
    assert merged.source == "crossref"
    assert merged.paper_url == "https://doi.org/10.1000/xyz"
    assert merged.source_urls["semantic_scholar"] == "https://www.semanticscholar.org/paper/s2-123"
    assert merged.abstract is not None
    assert merged.pdf_url == "https://example.org/rag.pdf"
    assert merged.citation_count == 42

    # 2. Duplicate by arXiv ID across arXiv preprint + peer-reviewed Semantic Scholar conference version
    arxiv_pre = DiscoveredPaper(
        title="Corrective Retrieval Augmented Generation (Preprint)",
        authors=["Shi-Qi Yan"],
        abstract="CRAG evaluates retrieved documents with a lightweight evaluator.",
        publication_year=2024,
        source="arxiv",
        external_id="2401.15884",
        arxiv_id="2401.15884",
        paper_url="https://arxiv.org/abs/2401.15884",
        publication_type="preprint",
        is_peer_reviewed=False,
    )
    s2_conf = DiscoveredPaper(
        title="Corrective Retrieval Augmented Generation",
        authors=["Shi-Qi Yan", "Jia-Chen Gu"],
        abstract=None,
        publication_year=2025,
        source="semantic_scholar",
        external_id="s2-crag",
        arxiv_id="2401.15884v2",
        paper_url="https://www.semanticscholar.org/paper/s2-crag",
        venue="ACL 2025",
        publication_type="conference-paper",
        is_peer_reviewed=True,
    )
    deduped_crag = deduplicate_papers([arxiv_pre, s2_conf])
    assert len(deduped_crag) == 1
    assert deduped_crag[0].is_peer_reviewed is True
    assert deduped_crag[0].venue == "ACL 2025"
    assert deduped_crag[0].arxiv_id == "2401.15884"
    assert set(deduped_crag[0].all_sources) == {"arxiv", "semantic_scholar"}


def test_rank_papers_prefers_relevant_paper():
    relevant = DiscoveredPaper(
        title="Advances in Retrieval-Augmented Generation",
        authors=["A"],
        abstract="Retrieval-augmented generation improves factual accuracy in LLMs.",
        publication_year=2025,
        source="arxiv",
        external_id="2501.00001",
        pdf_url="https://arxiv.org/pdf/2501.00001.pdf",
        citation_count=100,
    )
    unrelated = DiscoveredPaper(
        title="Quantum Chromodynamics on a Lattice",
        authors=["B"],
        abstract="Numerical simulation of quark-gluon plasma.",
        publication_year=2018,
        source="arxiv",
        external_id="1801.00001",
    )
    ranked = rank_papers("latest advancements in retrieval augmented generation", [unrelated, relevant])
    assert ranked[0].external_id == "2501.00001"
    assert ranked[0].relevance_score > ranked[1].relevance_score


@pytest.mark.asyncio
async def test_connectors_caching_rate_limit_retry_and_error_reporting():
    cache = TTLCache()
    call_counts = {"openalex": 0, "s2": 0, "crossref": 0, "arxiv": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "openalex.org" in host:
            call_counts["openalex"] += 1
            return httpx.Response(200, json=SAMPLE_OPENALEX_JSON)
        if "semanticscholar.org" in host:
            call_counts["s2"] += 1
            if call_counts["s2"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.1"}, text="Rate limited")
            return httpx.Response(200, json=SAMPLE_S2_JSON)
        if "crossref.org" in host:
            call_counts["crossref"] += 1
            return httpx.Response(503, text="Service temporarily unavailable")
        if "arxiv.org" in host:
            call_counts["arxiv"] += 1
            return httpx.Response(200, text=SAMPLE_ARXIV_XML)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        # OpenAlex succeeds and populates cache
        oa1 = await search_openalex_detailed("Personalized AI tutoring", max_results=5, cache=cache, client=client)
        assert oa1.status == "ok" and oa1.cached is False and len(oa1.papers) == 1
        oa2 = await search_openalex_detailed("Personalized AI tutoring", max_results=5, cache=cache, client=client)
        assert oa2.status == "ok" and oa2.cached is True and len(oa2.papers) == 1
        assert call_counts["openalex"] == 1  # second call served strictly from cache

        # Semantic Scholar recovers after HTTP 429 Retry-After
        s2 = await search_semantic_scholar_detailed("LLM code repository", max_results=5, retries=2, cache=cache, client=client)
        assert s2.status == "ok" and len(s2.papers) == 1
        assert call_counts["s2"] == 2

        # Crossref 503 reports provider-specific error cleanly instead of crashing
        cr = await search_crossref_detailed("Educational RAG", max_results=5, retries=2, cache=cache, client=client)
        assert cr.status == "error"
        assert cr.http_status == 503
        assert cr.error and "503" in cr.error
        assert cr.papers == []

        # arXiv parses XML cleanly
        ax = await search_arxiv_detailed("Retrieval-Augmented Generation", max_results=5, cache=cache, client=client)
        assert ax.status == "ok" and len(ax.papers) == 1


@pytest.mark.asyncio
async def test_discover_papers_aggregates_all_providers_with_partial_failure(monkeypatch: pytest.MonkeyPatch):
    from app.research import sources
    from app.research.connectors.base import ProviderSearchResult

    async def fake_arxiv(*args, **kwargs):
        return ProviderSearchResult(provider="arxiv", query="q", papers=parse_arxiv_feed(SAMPLE_ARXIV_XML), status="ok")

    async def fake_crossref(*args, **kwargs):
        return ProviderSearchResult(provider="crossref", query="q", papers=parse_crossref_response(SAMPLE_CROSSREF_JSON), status="ok")

    async def fake_openalex(*args, **kwargs):
        return ProviderSearchResult(provider="openalex", query="q", papers=parse_openalex_response(SAMPLE_OPENALEX_JSON), status="ok")

    async def fake_s2(*args, **kwargs):
        return ProviderSearchResult(
            provider="semantic_scholar", query="q", papers=[], status="rate_limited", http_status=429, error="HTTP 429"
        )

    monkeypatch.setattr(sources, "search_arxiv_detailed", fake_arxiv)
    monkeypatch.setattr(sources, "search_crossref_detailed", fake_crossref)
    monkeypatch.setattr(sources, "search_openalex_detailed", fake_openalex)
    monkeypatch.setattr(sources, "search_semantic_scholar_detailed", fake_s2)

    report = await discover_papers(
        query="Corrective RAG and hybrid retrieval",
        settings=Settings(research_providers="arxiv,crossref,openalex,semantic_scholar"),
        max_papers=10,
        cache=TTLCache(),
    )
    assert len(report.papers) == 4
    statuses = {s["provider"]: s for s in report.provider_statuses}
    assert statuses["arxiv"]["status"] == "ok"
    assert statuses["crossref"]["status"] == "ok"
    assert statuses["openalex"]["status"] == "ok"
    assert statuses["semantic_scholar"]["status"] == "rate_limited"
    assert statuses["semantic_scholar"]["http_status"] == 429
