import uuid

import pytest

from app.core.config import Settings
from app.database.session import make_engine, make_session_factory
from app.models import ResearchPaper, ResearchSession, SessionPaper, User
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_paper_content, ingest_uploaded_pdf
from app.rag.vector_store import MemoryVectorStore
from app.services.llm import LLMClient, LLMConfig
from app.services.report_generator import build_markdown_report, build_pdf_report
from app.workflows.research_graph import ResearchOrchestrator, repair_unambiguous_citations
from tests.conftest import make_sample_pdf


@pytest.mark.asyncio
async def test_repair_unambiguous_citations_never_invents_unrelated_refs():
    evidence = [
        {
            "title": "Hybrid RAG",
            "text": "Cross-encoder reranking improves Recall@5 by 14% while adding 45ms median latency on MS-MARCO.",
        },
        {
            "title": "Unrelated Biology",
            "text": "Mitochondrial ATP synthase rotates during oxidative phosphorylation in eukaryotic cells.",
        },
    ]
    text = (
        "Cross-encoder reranking improves Recall@5 by 14% with 45ms latency on MS-MARCO. "
        "Quantum teleportation could revolutionize interstellar communication."
    )
    repaired = await repair_unambiguous_citations(text, evidence, embedder=None)
    assert "[1]" in repaired
    # Unrelated sentence must remain uncited (no invented [1] or [2])
    assert "Quantum teleportation could revolutionize interstellar communication." in repaired
    assert "[2]" not in repaired


@pytest.mark.asyncio
async def test_verification_strips_invalid_indices_and_flags_unsupported_claims(tmp_path):
    class BadCitationLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "critical analysis agent" in sp:
                return '{"common_conclusions":["Dense retrieval helps."],"conflicting_findings":[],"research_gaps":[],"limitations":[],"comparison":[]}'
            if "synthesis agent" in sp:
                return (
                    '{"executive_summary":"Dense retrieval helps [1].",'
                    '"final_answer":"Dense retrieval helps [1] and reduces hallucinations [99].",'
                    '"key_findings":["Dense retrieval helps [1]."],'
                    '"research_gaps":[],"limitations":[],"cited_numbers":[1, 99]}'
                )
            if "verification agent" in sp:
                return (
                    '{"passed":false,"status":"partially_verified",'
                    '"unsupported_claims":["Claim citing [99] is not in evidence."],'
                    '"feedback":"Remove invalid citation [99]."}'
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
    orch = ResearchOrchestrator(sf, settings, BadCitationLLM(), emb, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="cit@example.com", password_hash="x"))
        db.commit()
        doc = await ingest_uploaded_pdf(
            db, settings, emb, vs, uid, "p.pdf", make_sample_pdf(["Dense retrieval helps."], title="Doc 1")
        )
        sess = ResearchSession(user_id=uid, query="Test", research_mode="documents", document_ids=[str(doc.id)])
        db.add(sess)
        db.commit()
        sid = sess.id

    await orch.execute_session(sid)
    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "completed"
        assert done.result.verification_status == "partially_verified"
        assert "[99]" not in done.result.final_answer
        assert "[1]" in done.result.final_answer
        assert len(done.result.citations) == 1
        assert done.result.structured_findings.get("unsupported_claims")
        assert "Flagged Unsupported" in done.result.report_markdown


@pytest.mark.asyncio
async def test_metadata_only_citations_marked_partially_verified(tmp_path):
    class AbstractOnlyLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "critical analysis agent" in sp:
                return '{"common_conclusions":["Abstract summary."],"conflicting_findings":[],"research_gaps":[],"limitations":[],"comparison":[]}'
            if "synthesis agent" in sp:
                return (
                    '{"executive_summary":"Abstract summary [1].",'
                    '"final_answer":"Abstract summary [1].",'
                    '"key_findings":["Abstract summary [1]."],'
                    '"research_gaps":[],"limitations":[],"cited_numbers":[1]}'
                )
            if "verification agent" in sp:
                return '{"passed":true,"status":"verified","unsupported_claims":[],"feedback":"OK"}'
            return '{"queries":["RAG"]}'

    settings = Settings(database_url="sqlite:///:memory:", upload_dir=str(tmp_path / "uploads"), llm_api_key="k")
    sf = make_session_factory(make_engine(settings.database_url))
    vs = MemoryVectorStore()
    emb = EmbeddingService(provider="local")
    orch = ResearchOrchestrator(sf, settings, AbstractOnlyLLM(), emb, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="meta@example.com", password_hash="x"))
        paper = ResearchPaper(
            title="Metadata Paper",
            authors=["A. Researcher"],
            abstract="Abstract summary of RAG.",
            publication_year=2025,
            source="arxiv",
            external_id="2501.00001",
            doi="10.48550/arXiv.2501.00001",
            paper_url="https://arxiv.org/abs/2501.00001",
        )
        db.add(paper)
        db.commit()
        await ingest_paper_content(db, settings, emb, vs, paper, pdf_bytes=None)
        sess = ResearchSession(user_id=uid, query="Test", research_mode="documents")
        db.add(sess)
        db.commit()
        db.add(SessionPaper(session_id=sess.id, paper_id=paper.id, relevance_score=0.9, content_level="abstract"))
        db.commit()
        sid = sess.id

    # Run from knowledge_retrieval directly with paper_ids in checkpoint
    orch._save_checkpoint(
        str(sid),
        {"session_id": str(sid), "user_id": str(uid), "query": "Test", "research_mode": "autonomous", "paper_ids": [str(paper.id)], "document_ids": [], "retry_count": 0},
        failed_node="knowledge_retrieval",
    )
    await orch.execute_session(sid, resume=True)

    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "completed"
        assert done.result.verification_status == "partially_verified"
        assert len(done.result.citations) == 1
        assert done.result.citations[0].verified is False
        assert "DOI: 10.48550/arXiv.2501.00001" in done.result.report_markdown
        pdf_bytes = build_pdf_report(done.result.report_markdown)
        assert pdf_bytes.startswith(b"%PDF-")


def test_markdown_report_includes_doi_and_arxiv_ids():
    md = build_markdown_report(
        query="Q",
        research_mode="autonomous",
        executive_summary="Exec [1].",
        final_answer="Ans [1].",
        structured_findings={},
        citations=[
            {
                "number": 1,
                "title": "Paper A",
                "authors": ["Alice"],
                "year": 2025,
                "page_number": 3,
                "doi": "10.1000/test",
                "source": "arxiv",
                "external_id": "2501.12345",
                "url": "https://arxiv.org/abs/2501.12345",
                "verified": True,
            }
        ],
        papers=[],
        verification_status="verified",
    )
    assert "DOI: 10.1000/test" in md
    assert "p. 3" in md
    assert "[Page-Verified]" in md
