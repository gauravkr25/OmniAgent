"""Comprehensive Phase 5 tests: strict validation, DOI/metadata mismatches, 7-agent gate, and IEEE PDF/LaTeX/BibTeX export."""
from __future__ import annotations

import uuid

import fitz
import httpx
import pytest

from app.core.config import Settings
from app.database.session import make_engine, make_session_factory
from app.models import ResearchSession, User
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_uploaded_pdf
from app.rag.vector_store import MemoryVectorStore
from app.research.connectors import DiscoveredPaper
from app.research.sources import deduplicate_papers
from app.research.validation import (
    clean_authors,
    clean_doubled_title,
    is_placeholder_doi,
    is_valid_doi_syntax,
    validate_and_verify_bibliography,
    validate_paper_record,
    verify_arxiv_record,
    verify_doi_with_crossref,
)
from app.services.llm import LLMClient, LLMConfig
from app.services.report_generator import (
    build_ieee_bibtex,
    build_ieee_latex,
    build_ieee_pdf,
)
from app.workflows import research_graph
from app.workflows.research_graph import ResearchOrchestrator
from tests.conftest import make_sample_pdf


# ---------------------------------------------------------------------------
# 1. Valid vs. Deliberately Invalid Bibliography Hygiene & Rejection Tests
# ---------------------------------------------------------------------------

def test_doi_syntax_and_placeholder_rejection():
    assert is_valid_doi_syntax("10.1145/3589334.3645562") is True
    assert is_valid_doi_syntax("10.48550/arXiv.2401.15884") is True
    assert is_valid_doi_syntax("10.0000/fake-doi-123") is False
    assert is_valid_doi_syntax("10.1234/placeholder.99") is False
    assert is_valid_doi_syntax("10.9999/dummy") is False
    assert is_valid_doi_syntax("not-a-doi") is False

    assert is_placeholder_doi("10.0000/fake") is True
    assert is_placeholder_doi("10.1234/example.doi") is True
    assert is_placeholder_doi("10.1145/3589334.3645562") is False
    assert is_placeholder_doi(None) is False


def test_placeholder_authors_doubled_titles_and_null_missing_fields():
    assert clean_doubled_title("Corrective RAG Corrective RAG") == "Corrective RAG"
    assert clean_doubled_title("Hybrid Retrieval") == "Hybrid Retrieval"

    cleaned, removed = clean_authors(["Alice Smith", "Unknown Author", "Anonymous", "et al.", "Bob Jones"])
    assert cleaned == ["Alice Smith", "Bob Jones"]
    assert len(removed) == 3

    # Fake DOI record -> rejected
    fake_doi_paper = DiscoveredPaper(
        title="Fabricated Survey on AI",
        authors=["Test Author"],
        abstract="Some text",
        publication_year=2025,
        source="crossref",
        external_id="10.0000/fake.paper",
        doi="10.0000/fake.paper",
        paper_url="https://doi.org/10.0000/fake.paper",
    )
    out_fake = validate_paper_record(fake_doi_paper)
    assert out_fake.approved is False
    assert out_fake.status == "rejected"

    # Untraceable record (no URL, DOI, or arXiv ID) -> rejected
    untraceable = DiscoveredPaper(
        title="Unverifiable Ghost Paper",
        authors=["Ghost Researcher"],
        abstract="No URL or DOI.",
        publication_year=2024,
        source="semantic_scholar",
        external_id="ghost-1",
    )
    assert validate_paper_record(untraceable).approved is False

    # Valid paper with implausible year & placeholder author -> year set to None, placeholder stripped (never fabricated)
    messy_valid = DiscoveredPaper(
        title="Educational RAG Systems Educational RAG Systems",
        authors=["Unknown Author", "Jane Doe"],
        abstract="Real abstract.",
        publication_year=2099,
        source="arxiv",
        external_id="2405.12345",
        arxiv_id="2405.12345",
        paper_url="https://arxiv.org/abs/2405.12345",
        publication_type="preprint",
        is_peer_reviewed=False,
        relevance_score=0.72,
    )
    out_messy = validate_paper_record(messy_valid, min_relevance=0.25)
    assert out_messy.approved is True
    assert messy_valid.title == "Educational RAG Systems"
    assert messy_valid.authors == ["Jane Doe"]
    assert messy_valid.publication_year is None
    assert messy_valid.is_peer_reviewed is False

    # Unrelated reference below threshold -> rejected
    unrelated = DiscoveredPaper(
        title="Marine Algae Photosynthesis",
        authors=["C. Biologist"],
        abstract="Biology paper.",
        publication_year=2023,
        source="openalex",
        external_id="W999",
        paper_url="https://openalex.org/W999",
        relevance_score=0.08,
    )
    assert validate_paper_record(unrelated, min_relevance=0.25).approved is False


# ---------------------------------------------------------------------------
# 2. Crossref DOI & arXiv Authoritative Verification (Match vs Mismatch vs 404)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_crossref_doi_verification_match_mismatch_and_404():
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "10.1145/valid.paper" in path:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1145/valid.paper",
                        "title": ["Retrieval-Augmented Generation for Educational Systems"],
                        "author": [{"given": "Ada", "family": "Lovelace"}, {"given": "Alan", "family": "Turing"}],
                        "container-title": ["Proceedings of ACM SIGCSE"],
                        "type": "proceedings-article",
                        "issued": {"date-parts": [[2024]]},
                        "URL": "https://doi.org/10.1145/valid.paper",
                    }
                },
            )
        if "10.1145/mismatched.doi" in path:
            # HTTP 200, but points to a completely unrelated publication!
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1145/mismatched.doi",
                        "title": ["Quantum Spin Dynamics in Superconducting Alloys"],
                        "author": [{"given": "Max", "family": "Planck"}],
                        "container-title": ["Physical Review B"],
                        "type": "journal-article",
                        "issued": {"date-parts": [[2022]]},
                        "URL": "https://doi.org/10.1145/mismatched.doi",
                    }
                },
            )
        return httpx.Response(404, text="Resource not found.")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        ok = await verify_doi_with_crossref(
            "10.1145/valid.paper",
            expected_title="Retrieval-Augmented Generation for Educational Systems",
            expected_authors=["Ada Lovelace"],
            client=client,
            retries=1,
        )
        assert ok.verified is True
        assert ok.status == "verified"
        assert ok.is_peer_reviewed is True
        assert ok.authoritative_venue == "Proceedings of ACM SIGCSE"

        # HTTP 200 with mismatched title/authors MUST be rejected (not treated as valid!)
        mismatch = await verify_doi_with_crossref(
            "10.1145/mismatched.doi",
            expected_title="Retrieval-Augmented Generation for Educational Systems",
            expected_authors=["Ada Lovelace"],
            client=client,
            retries=1,
        )
        assert mismatch.verified is False
        assert mismatch.status == "mismatch"
        assert any("title mismatch" in i.lower() for i in mismatch.issues)
        assert any("author mismatch" in i.lower() for i in mismatch.issues)

        # HTTP 404 -> not_found
        missing = await verify_doi_with_crossref("10.1145/does.not.exist", client=client, retries=1)
        assert missing.verified is False
        assert missing.status == "not_found"


@pytest.mark.asyncio
async def test_arxiv_verification_and_full_bibliography_batch():
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.15884v2</id>
        <title>Corrective Retrieval Augmented Generation</title>
        <summary>Evaluates retrieval quality and corrective web fallback.</summary>
        <published>2024-01-29T00:00:00Z</published>
        <author><name>Shi-Qi Yan</name></author>
        <link href="http://arxiv.org/abs/2401.15884v2" rel="alternate" type="text/html"/>
      </entry>
    </feed>"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if "export.arxiv.org" in str(request.url):
            return httpx.Response(200, text=arxiv_xml)
        if "10.1145/good.2024" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1145/good.2024",
                        "title": ["Hybrid RAG for Academic Search"],
                        "author": [{"given": "Grace", "family": "Hopper"}],
                        "container-title": ["IEEE Access"],
                        "type": "journal-article",
                        "issued": {"date-parts": [[2024]]},
                    }
                },
            )
        return httpx.Response(404, text="Not found")

    candidates = [
        DiscoveredPaper(
            title="Hybrid RAG for Academic Search",
            authors=["Grace Hopper"],
            abstract="Peer-reviewed hybrid RAG study.",
            publication_year=2024,
            source="crossref",
            external_id="10.1145/good.2024",
            doi="10.1145/good.2024",
            paper_url="https://doi.org/10.1145/good.2024",
            publication_type="journal_article",
            is_peer_reviewed=True,
        ),
        DiscoveredPaper(
            title="Corrective Retrieval Augmented Generation",
            authors=["Shi-Qi Yan"],
            abstract="Preprint on CRAG.",
            publication_year=2024,
            source="arxiv",
            external_id="2401.15884",
            arxiv_id="2401.15884",
            paper_url="https://arxiv.org/abs/2401.15884",
            publication_type="preprint",
            is_peer_reviewed=False,
        ),
        # Deliberately invalid bibliography entry: mismatched title for arXiv ID
        DiscoveredPaper(
            title="Completely Fabricated Paper Claiming CRAG ID",
            authors=["Fake Person"],
            abstract="Hallucinated.",
            publication_year=2025,
            source="arxiv",
            external_id="2401.15884",
            arxiv_id="2401.15884",
            paper_url="https://arxiv.org/abs/2401.15884",
        ),
        # Deliberately invalid bibliography entry: fake DOI
        DiscoveredPaper(
            title="Bogus Paper",
            authors=["Anonymous"],
            abstract="Bogus.",
            publication_year=2025,
            source="crossref",
            external_id="10.0000/fake-999",
            doi="10.0000/fake-999",
            paper_url="https://doi.org/10.0000/fake-999",
        ),
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        arx_ok = await verify_arxiv_record(
            "2401.15884",
            expected_title="Corrective Retrieval Augmented Generation",
            expected_authors=["Shi-Qi Yan"],
            client=client,
            retries=1,
        )
        assert arx_ok.verified is True
        assert arx_ok.is_peer_reviewed is False

        report = await validate_and_verify_bibliography(candidates, verify_online=True, client=client)
        assert len(report.approved) == 2
        assert len(report.rejected) == 2
        statuses = {p.title: p.validation_status for p in report.approved}
        assert statuses["Hybrid RAG for Academic Search"] == "verified_crossref"
        assert statuses["Corrective Retrieval Augmented Generation"] == "verified_arxiv"


def test_deduplication_across_doi_arxiv_and_title_upgrades_peer_review():
    p_preprint = DiscoveredPaper(
        title="Adaptive Retrieval for Tutoring",
        authors=["J. Lee"],
        abstract="Short.",
        publication_year=2024,
        source="arxiv",
        external_id="2403.11111v1",
        arxiv_id="2403.11111",
        paper_url="https://arxiv.org/abs/2403.11111",
        publication_type="preprint",
        is_peer_reviewed=False,
    )
    p_published = DiscoveredPaper(
        title="Adaptive Retrieval for Tutoring!",
        authors=["J. Lee", "K. Patel"],
        abstract="A much longer peer-reviewed abstract describing adaptive educational retrieval and evaluation.",
        publication_year=2025,
        source="crossref",
        external_id="10.1109/TLT.2025.12345",
        doi="10.1109/TLT.2025.12345",
        venue="IEEE Transactions on Learning Technologies",
        paper_url="https://doi.org/10.1109/TLT.2025.12345",
        publication_type="journal_article",
        is_peer_reviewed=True,
    )
    deduped = deduplicate_papers([p_preprint, p_published])
    assert len(deduped) == 1
    merged = deduped[0]
    assert merged.doi == "10.1109/TLT.2025.12345"
    assert merged.arxiv_id == "2403.11111"
    assert merged.is_peer_reviewed is True
    assert merged.venue == "IEEE Transactions on Learning Technologies"
    assert set(merged.all_sources) == {"arxiv", "crossref"}


# ---------------------------------------------------------------------------
# 3. Seven-Agent Reliability & Verification Gate Blocking Report Generation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_verification_blocks_report_generation_when_all_citations_fabricated(tmp_path):
    """When Synthesis only emits fabricated/out-of-range citations, Verification MUST block Report Generation."""
    class HallucinatingLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "critical analysis agent" in sp:
                return '{"common_conclusions":["Hybrid retrieval helps."],"conflicting_findings":[],"research_gaps":[],"limitations":[],"comparison":[]}'
            if "synthesis agent" in sp:
                # Only cites nonexistent [99] and [42] — zero valid citations!
                return (
                    '{"executive_summary":"Quantum telepathy yields 99.9% accuracy [99].",'
                    '"final_answer":"Unrelated fabricated claim [99] and another fake source [42].",'
                    '"key_findings":["Fabricated claim [99]."],'
                    '"research_gaps":[],"limitations":[],"cited_numbers":[99, 42]}'
                )
            if "verification agent" in sp:
                return (
                    '{"passed":false,"status":"needs_revision",'
                    '"unsupported_claims":["All citations [99] and [42] are fabricated."],'
                    '"feedback":"Remove fabricated citations [99], [42] and cite [1]."}'
                )
            return '{"queries":["RAG"]}'

    settings = Settings(
        database_url="sqlite:///:memory:",
        upload_dir=str(tmp_path / "uploads"),
        llm_api_key="k",
        max_verification_retries=1,
    )
    sf = make_session_factory(make_engine(settings.database_url))
    vs = MemoryVectorStore()
    emb = EmbeddingService(provider="local")
    orch = ResearchOrchestrator(sf, settings, HallucinatingLLM(), emb, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="block@example.com", password_hash="x"))
        db.commit()
        doc = await ingest_uploaded_pdf(
            db, settings, emb, vs, uid, "grounded.pdf", make_sample_pdf(["BM25 plus dense vectors improve recall."], title="Grounded PDF")
        )
        sess = ResearchSession(user_id=uid, query="Hybrid retrieval", research_mode="documents", document_ids=[str(doc.id)])
        db.add(sess)
        db.commit()
        sid = sess.id

    await orch.execute_session(sid)

    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "failed"
        assert done.result is None
        assert done.error_message and "blocked report generation" in done.error_message.lower()
        executed_agents = [e.agent_name for e in done.executions]
        assert "verification" in executed_agents
        assert "report_generation" not in executed_agents


@pytest.mark.asyncio
async def test_seven_agent_pipeline_filters_fake_doi_and_preserves_provenance(monkeypatch, tmp_path):
    """End-to-end 7-agent test: fake DOI rejected in Discovery; valid paper flows cleanly to Report Generation."""
    class GroundedLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "research discovery agent" in sp:
                return '{"queries":["corrective RAG hybrid retrieval"],"keywords":["RAG","hybrid"]}'
            if "critical analysis agent" in sp:
                return (
                    '{"common_conclusions":["Corrective retrieval checks document relevance before generation [1]."],'
                    '"conflicting_findings":[],"research_gaps":["Limited cross-domain benchmarks."],'
                    '"limitations":["Abstract-level evidence only."],'
                    '"comparison":[{"source":"Yan et al. [1]","methodology":"Retrieval evaluator with corrective fallback",'
                    '"results":"Not reported in retrieved excerpt","limitations":"Preprint evaluation"}]}'
                )
            if "synthesis agent" in sp:
                return (
                    '{"executive_summary":"Corrective RAG evaluates retrieved passage quality before synthesis [1].",'
                    '"final_answer":"Corrective RAG evaluates retrieved passage quality and triggers fallback search when relevance is low [1].",'
                    '"key_findings":["Retrieval quality gating reduces irrelevant context [1]."],'
                    '"research_gaps":["Benchmark standardization remains open."],'
                    '"limitations":["Empirical results pending in this review."],"cited_numbers":[1]}'
                )
            if "verification agent" in sp:
                return '{"passed":true,"status":"verified","unsupported_claims":[],"feedback":"Grounded."}'
            return "{}"

    async def _fake_arxiv(query, max_results=6, retries=2):
        return [
            DiscoveredPaper(
                title="Corrective Retrieval Augmented Generation",
                authors=["Shi-Qi Yan", "Jia-Chen Gu"],
                abstract="A lightweight retrieval evaluator assesses document relevance and triggers corrective actions.",
                publication_year=2024,
                source="arxiv",
                external_id="2401.15884",
                arxiv_id="2401.15884",
                paper_url="https://arxiv.org/abs/2401.15884",
                publication_type="preprint",
                is_peer_reviewed=False,
            )
        ]

    async def _fake_crossref(query, max_results=5, contact_email="", retries=2):
        # Deliberately inject a fake-DOI record that Agent 1 MUST reject
        return [
            DiscoveredPaper(
                title="Fabricated Fake-DOI Paper",
                authors=["Unknown Author"],
                abstract="Should never reach report.",
                publication_year=2025,
                source="crossref",
                external_id="10.0000/fake-9999",
                doi="10.0000/fake-9999",
                paper_url="https://doi.org/10.0000/fake-9999",
            )
        ]

    async def _fake_s2(query, max_results=6, api_key="", retries=2):
        return []

    monkeypatch.setattr(research_graph, "search_arxiv", _fake_arxiv)
    monkeypatch.setattr(research_graph, "search_crossref", _fake_crossref)
    monkeypatch.setattr(research_graph, "search_semantic_scholar", _fake_s2)

    settings = Settings(database_url="sqlite:///:memory:", upload_dir=str(tmp_path / "u"), llm_api_key="k")
    sf = make_session_factory(make_engine(settings.database_url))
    orch = ResearchOrchestrator(sf, settings, GroundedLLM(), EmbeddingService(provider="local"), MemoryVectorStore())

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="seven@example.com", password_hash="x"))
        db.commit()
        sess = ResearchSession(user_id=uid, query="Corrective RAG hybrid retrieval", research_mode="autonomous")
        db.add(sess)
        db.commit()
        sid = sess.id

    await orch.execute_session(sid)

    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "completed"
        agents = [e.agent_name for e in done.executions]
        assert agents == [
            "research_discovery",
            "document_analysis",
            "knowledge_retrieval",
            "critical_analysis",
            "synthesis",
            "verification",
            "report_generation",
        ]
        # Fake DOI paper must have been rejected at discovery
        disc_exec = next(e for e in done.executions if e.agent_name == "research_discovery")
        assert disc_exec.detail.get("rejected_count") == 1
        assert len(done.paper_links) == 1
        assert "Fabricated Fake-DOI Paper" not in done.result.report_markdown
        assert "Corrective Retrieval Augmented Generation" in done.result.report_markdown


# ---------------------------------------------------------------------------
# 4. IEEE Two-Column PDF, LaTeX (.tex), BibTeX (.bib), and API Export Tests
# ---------------------------------------------------------------------------

def test_ieee_two_column_pdf_latex_and_bibtex_generation():
    citations = [
        {
            "number": 1,
            "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "authors": ["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus"],
            "year": 2020,
            "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
            "doi": "10.48550/arXiv.2005.11401",
            "arxiv_id": "2005.11401",
            "publication_type": "conference_paper",
            "is_peer_reviewed": True,
            "url": "https://arxiv.org/abs/2005.11401",
            "verified": True,
            "page_number": 2,
        },
        {
            "number": 2,
            "title": "Corrective Retrieval Augmented Generation",
            "authors": ["Shi-Qi Yan", "Jia-Chen Gu", "Yun Zhu"],
            "year": 2024,
            "venue": None,
            "doi": None,
            "arxiv_id": "2401.15884",
            "source": "arxiv",
            "external_id": "2401.15884",
            "publication_type": "preprint",
            "is_peer_reviewed": False,
            "url": "https://arxiv.org/abs/2401.15884",
            "verified": False,
            "page_number": None,
        },
    ]
    papers = [
        {
            "title": citations[0]["title"],
            "authors": citations[0]["authors"],
            "publication_year": 2020,
            "is_peer_reviewed": True,
            "source": "crossref",
        },
        {
            "title": citations[1]["title"],
            "authors": citations[1]["authors"],
            "publication_year": 2024,
            "is_peer_reviewed": False,
            "source": "arxiv",
        },
    ]
    sf = {
        "key_findings": [
            "Combining parametric language models with dense passage retrieval improves factual grounding [1].",
            "Lightweight retrieval evaluators detect low-relevance passages before generation [2].",
        ],
        "common_conclusions": ["Grounded retrieval mitigates unsupported assertions [1], [2]."],
        "conflicting_findings": [],
        "comparison": [
            {
                "source": "Lewis et al. [1]",
                "methodology": "Dense Passage Retrieval + seq2seq marginalization",
                "results": "Not reported in retrieved excerpt",
                "limitations": "Static index staleness",
            },
            {
                "source": "Yan et al. [2]",
                "methodology": "Retrieval confidence evaluator with corrective fallback",
                "results": "Not reported in retrieved excerpt",
                "limitations": "Preprint awaiting peer review",
            },
        ],
        "research_gaps": ["Standardized educational RAG evaluation datasets remain scarce."],
        "limitations": ["No empirical experiments executed in this automated review."],
    }

    pdf_bytes = build_ieee_pdf(
        query="Corrective Retrieval-Augmented Generation & Hybrid Retrieval",
        research_mode="autonomous",
        executive_summary="Hybrid and corrective RAG architectures improve factual grounding [1], [2].",
        final_answer=(
            "Retrieval-Augmented Generation combines dense document indices with sequence generation [1].\n\n"
            "Corrective RAG introduces a retrieval evaluator to guard against noisy context passages [2]."
        ),
        structured_findings=sf,
        citations=citations,
        papers=papers,
        verification_status="verified",
    )
    assert pdf_bytes.startswith(b"%PDF-")

    # Inspect actual rendered PDF layout & text with PyMuPDF
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    assert doc.page_count >= 1
    all_text = " ".join("\n".join(page.get_text("text") for page in doc).split())
    for expected in [
        "Abstract",
        "Index Terms",
        "I. INTRODUCTION",
        "II. SYNTHESIS OF VERIFIED LITERATURE",
        "III. METHODOLOGY AND PROVENANCE VERIFICATION",
        "IV. COMPARATIVE ANALYSIS AND EVALUATION STATUS",
        "TABLE I",
        "Fig. 1.",
        "Experimental Results Pending",
        "REFERENCES",
        "[1]",
        "[2]",
        "2401.15884",
    ]:
        assert expected in all_text, f"Missing expected IEEE PDF element: {expected}"

    # Verify true two-column geometry on Page 1: text blocks exist in both left (x0 < 120) and right (x0 > 290) columns
    p1_blocks = doc[0].get_text("blocks")
    body_blocks = [b for b in p1_blocks if b[1] > 170]  # below title banner
    has_left_col = any(b[0] < 120 for b in body_blocks)
    has_right_col = any(b[0] > 290 for b in body_blocks)
    assert has_left_col and has_right_col, f"Expected two-column layout on page 1, got x0s: {[round(b[0], 1) for b in body_blocks]}"
    doc.close()

    # Editable IEEEtran LaTeX (.tex)
    tex = build_ieee_latex(
        query="Corrective Retrieval-Augmented Generation & Hybrid Retrieval",
        research_mode="autonomous",
        executive_summary="Hybrid RAG improves grounding [1], [2].",
        final_answer="Dense retrieval grounds answers [1] and corrective gating filters noise [2].",
        structured_findings=sf,
        citations=citations,
        papers=papers,
        verification_status="verified",
    )
    assert r"\documentclass[conference]{IEEEtran}" in tex
    assert r"\begin{abstract}" in tex
    assert r"\begin{IEEEkeywords}" in tex
    assert r"\cite{ref1}" in tex and r"\cite{ref2}" in tex
    assert r"\begin{equation}" in tex
    assert r"\begin{table}[t]" in tex
    assert r"\begin{thebibliography}{99}" in tex
    assert r"\bibitem{ref1}" in tex and r"\bibitem{ref2}" in tex
    assert r"\&" in tex  # proper LaTeX escaping of '&'
    assert "Experimental Results Pending" in tex

    # Authentic BibTeX (.bib)
    bib = build_ieee_bibtex(citations)
    assert "@inproceedings{ref1," in bib
    assert "@misc{ref2," in bib
    assert "archivePrefix = {arXiv}" in bib
    assert "eprint = {2401.15884}" in bib
    assert "doi = {10.48550/arXiv.2005.11401}" in bib
    # Ensure missing venue on ref2 was NOT fabricated
    ref2_block = bib.split("@misc{ref2,")[1]
    assert "booktitle" not in ref2_block and "journal" not in ref2_block


def test_api_ieee_pdf_latex_and_bibtex_export_endpoints(client):
    reg = client.post(
        "/api/auth/register",
        json={"name": "IEEE Author", "email": "ieee_author@omni.ai", "password": "Password123!"},
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    pdf = make_sample_pdf(
        ["Dense retrieval paired with cross-encoder reranking reduces unsupported claims in educational RAG."],
        title="Educational RAG Grounding Study",
    )
    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("edu_rag.pdf", pdf, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()[0]["id"]

    res = client.post(
        "/api/research/query?sync=true",
        headers=headers,
        json={"query": "Educational RAG grounding", "research_mode": "documents", "document_ids": [doc_id]},
    )
    assert res.status_code == 201
    sid = res.json()["id"]

    for endpoint in (f"/api/research/{sid}/report", f"/api/reports/{sid}/download"):
        r_pdf = client.get(f"{endpoint}?format=ieee_pdf", headers=headers)
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"].startswith("application/pdf")
        assert r_pdf.content.startswith(b"%PDF-")

        r_tex = client.get(f"{endpoint}?format=latex", headers=headers)
        assert r_tex.status_code == 200
        assert r"\documentclass[conference]{IEEEtran}" in r_tex.text

        r_bib = client.get(f"{endpoint}?format=bibtex", headers=headers)
        assert r_bib.status_code == 200
        assert "@misc{ref1," in r_bib.text
