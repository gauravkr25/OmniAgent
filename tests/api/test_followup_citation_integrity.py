import uuid

from app.core.config import Settings
from app.main import create_app
from app.models import ChatMessage, ResearchPaper, ResearchResult, ResearchSession, SessionPaper, User
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_paper_content
from app.rag.vector_store import MemoryVectorStore
from app.services.citation_integrity import find_unsupported_numerical_claims, strip_stale_citation_markers
from app.services.llm import LLMClient, LLMConfig
from fastapi.testclient import TestClient


def test_strip_stale_citation_markers():
    raw = "Dense retrieval reduces hallucination [2], while reranking helps [11]."
    assert strip_stale_citation_markers(raw) == "Dense retrieval reduces hallucination, while reranking helps."


def test_rocketqa_hybrank_numerical_mismatch_flagged():
    evidence = [
        {
            "paper_id": "p1",
            "title": "RocketQAv2: A Joint Training Method",
            "page_number": 2,
            "text": "RocketQAv2 jointly trains the dense retriever and cross-encoder via listwise distillation.",
        },
        {
            "paper_id": "p2",
            "title": "HybRank: Hybrid Reranking",
            "page_number": 5,
            "text": "HybRank combines lexical BM25 and dense scores for passage reranking.",
        },
    ]
    hallucinated = (
        "RocketQAv2 achieves MSMARCO MRR@10 = 37.4% and R@50 = 84.9%, "
        "while HybRank adds a re-ranking improvement of 0.9 percentage points [1]."
    )
    flags = find_unsupported_numerical_claims(hallucinated, evidence)
    assert len(flags) == 1
    assert "37.4%" in flags[0]
    assert "84.9%" in flags[0]
    assert "0.9" in flags[0]


def test_followup_citation_integrity_isolation_and_audit(tmp_path):
    class AuditTestLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))
            self.seen_prompts: list[str] = []
            self.mode = "hallucinate"

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            self.seen_prompts.append(user_prompt)
            sp = system_prompt.lower()
            if "citation verification auditor" in sp:
                if self.mode == "hallucinate":
                    return '{"passed":false,"unsupported_claims":["MRR@10 = 37.4% is not in source [1]."]}'
                return '{"passed":true,"unsupported_claims":[]}'
            if self.mode == "hallucinate":
                return "RocketQAv2 achieves MSMARCO MRR@10 = 37.4% and R@50 = 84.9% [1] [99]."
            return "HybRank combines lexical BM25 and dense scores for passage reranking [1]."

    llm = AuditTestLLM()
    settings = Settings(
        database_url="sqlite:///:memory:",
        jwt_secret="test-secret-key-32-chars-minimum!!",
        upload_dir=str(tmp_path / "uploads"),
        llm_provider="openai",
        llm_api_key="k",
        rate_limit_per_minute=1000,
    )
    vs = MemoryVectorStore()
    app = create_app(settings=settings, vector_store=vs, llm_client=llm)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"name": "Auditor", "email": "aud@example.com", "password": "Password123!"},
        )
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        uid = uuid.UUID(reg.json()["user"]["id"])

        emb = EmbeddingService(provider="local")
        with app.state.session_factory() as db:
            # Session A paper (must never leak into Session B)
            p_other = ResearchPaper(
                title="Unrelated Quantum Paper",
                authors=["Q. Physicist"],
                abstract="Quantum entanglement in ion traps.",
                publication_year=2025,
                source="arxiv",
                external_id="2501.11111",
            )
            # Session B papers with similar titles / distinct IDs
            p1 = ResearchPaper(
                title="RAG Retrieval Survey 2025",
                authors=["Alice"],
                abstract="RocketQAv2 uses listwise distillation.",
                publication_year=2025,
                source="arxiv",
                external_id="2501.22222",
                doi="10.48550/arXiv.2501.22222",
            )
            p2 = ResearchPaper(
                title="RAG Retrieval Survey 2025: Extended",
                authors=["Bob"],
                abstract="HybRank combines lexical BM25 and dense scores for passage reranking.",
                publication_year=2025,
                source="arxiv",
                external_id="2501.33333",
                doi="10.48550/arXiv.2501.33333",
            )
            db.add_all([p_other, p1, p2])
            db.commit()

            import asyncio
            from app.document_processing.pdf_processor import PageText
            from tests.conftest import make_sample_pdf

            asyncio.run(ingest_paper_content(db, settings, emb, vs, p_other, pdf_bytes=None))
            asyncio.run(ingest_paper_content(db, settings, emb, vs, p1, pdf_bytes=None))
            asyncio.run(
                ingest_paper_content(
                    db,
                    settings,
                    emb,
                    vs,
                    p2,
                    pdf_bytes=make_sample_pdf(
                        ["HybRank combines lexical BM25 and dense scores for passage reranking."],
                        title="RAG Retrieval Survey 2025: Extended",
                    ),
                )
            )

            sess_a = ResearchSession(user_id=uid, query="Quantum", research_mode="autonomous", status="completed")
            sess_b = ResearchSession(user_id=uid, query="RAG ranking", research_mode="autonomous", status="completed")
            db.add_all([sess_a, sess_b])
            db.commit()
            db.add(SessionPaper(session_id=sess_a.id, paper_id=p_other.id, relevance_score=0.9))
            db.add(SessionPaper(session_id=sess_b.id, paper_id=p1.id, relevance_score=0.8))
            db.add(SessionPaper(session_id=sess_b.id, paper_id=p2.id, relevance_score=0.95, content_level="full_text"))
            db.add(
                ResearchResult(
                    research_session_id=sess_b.id,
                    executive_summary="Prior summary cited [2] and [11].",
                    final_answer="Prior answer [2].",
                    verification_status="verified",
                )
            )
            db.commit()
            sid_b = str(sess_b.id)
            p2_id = str(p2.id)

        # 1. Hallucinated metrics + invalid [99] -> flagged, [99] stripped, stale [2]/[11] not passed
        r1 = client.post("/api/chat/message", headers=headers, json={"session_id": sid_b, "message": "Compare metrics"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert "[99]" not in d1["content"]
        assert "Verification Notice" in d1["content"]
        assert d1["meta"]["verification_status"] == "partially_verified"
        assert len(d1["meta"]["unsupported_claims"]) >= 1
        assert "[2]" not in llm.seen_prompts[0] and "[11]" not in llm.seen_prompts[0]

        # 2. Grounded answer -> verified, exact paper_id, page_number=1, matching excerpt
        llm.mode = "grounded"
        r2 = client.post(
            "/api/chat/message",
            headers=headers,
            json={"session_id": sid_b, "message": "How does HybRank combine BM25 and dense scores?"},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["meta"]["verification_status"] == "verified"
        assert len(d2["meta"]["sources"]) == 1
        src = d2["meta"]["sources"][0]
        assert src["paper_id"] == p2_id
        assert src["page_number"] == 1
        assert src["verified"] is True
        assert "BM25" in src["supporting_text"]
        assert "Unrelated Quantum Paper" not in str(d2)
