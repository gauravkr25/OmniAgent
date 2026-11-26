import uuid

import pytest

from app.core.config import Settings
from app.database.session import make_engine, make_session_factory
from app.models import ResearchPaper, ResearchSession, SessionPaper, User
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_paper_content
from app.rag.vector_store import MemoryVectorStore
from app.services.llm import LLMClient, LLMConfig
from app.workflows.research_graph import (
    ResearchOrchestrator,
    collect_report_citation_numbers,
    remap_citations_in_text,
)


def test_collect_and_remap_contiguous_across_all_sections():
    sf = {
        "key_findings": ["Finding A [2]."],
        "research_gaps": ["Gap from [4] and [8]."],
        "limitations": ["Limit [12]."],
        "comparison": [{"source": "Paper [5]", "methodology": "M [1]", "results": "R [12]", "limitations": "L [99]"}],
    }
    nums = collect_report_citation_numbers("Exec [1].", "Ans [3, 8].", sf)
    assert nums == [1, 2, 3, 4, 5, 8, 12, 99]

    mapping = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 8: 6, 12: 7}
    assert remap_citations_in_text("Ans [3, 8] and [99].", mapping) == "Ans [3], [6] and ." or "Ans [3], [6]" in remap_citations_in_text("Ans [3, 8] and [99].", mapping)
    assert remap_citations_in_text("Gap from [4] and [8].", mapping) == "Gap from [4] and [6]."


@pytest.mark.asyncio
async def test_sparse_citations_comparison_matrix_and_unverified_metric_audit(tmp_path):
    class SparseAndMetricLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "critical analysis agent" in sp:
                return (
                    '{"common_conclusions":["Planning improves tool use [1]."],'
                    '"conflicting_findings":[],'
                    '"research_gaps":["Cross-domain generalization [3]."],'
                    '"limitations":["Abstract-only evaluation [2]."],'
                    '"comparison":[{"source":"MATPO [2]","methodology":"Multi-agent planning [2]","results":"18.38% relative improvement [2]","limitations":"No full text [2]"}]}'
                )
            if "synthesis agent" in sp:
                return (
                    '{"executive_summary":"MATPO achieves 18.38% relative improvement [2].",'
                    '"final_answer":"Tool use benefits from planning [1], and MATPO reports 18.38% improvement [2].",'
                    '"key_findings":["Planning improves tool use [1]."],'
                    '"research_gaps":["Cross-domain generalization [3]."],'
                    '"limitations":["Abstract-only evaluation [2]."],'
                    '"cited_numbers":[1, 2, 3]}'
                )
            if "verification agent" in sp:
                return '{"passed":true,"status":"verified","unsupported_claims":[],"feedback":"OK"}'
            return '{"queries":["agentic tool use"]}'

    settings = Settings(
        database_url="sqlite:///:memory:",
        upload_dir=str(tmp_path / "uploads"),
        llm_api_key="k",
        max_verification_retries=0,
    )
    sf = make_session_factory(make_engine(settings.database_url))
    vs = MemoryVectorStore()
    emb = EmbeddingService(provider="local")
    orch = ResearchOrchestrator(sf, settings, SparseAndMetricLLM(), emb, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="cons@example.com", password_hash="x"))
        papers = [
            ResearchPaper(title="Tool Use Paper", authors=["A"], abstract="Planning improves tool use.", publication_year=2025, source="arxiv", external_id="2501.0001"),
            ResearchPaper(title="MATPO Paper", authors=["B"], abstract="MATPO introduces multi-agent tree planning.", publication_year=2025, source="arxiv", external_id="2501.0002"),
            ResearchPaper(title="Generalization Study", authors=["C"], abstract="Cross-domain generalization remains open.", publication_year=2025, source="arxiv", external_id="2501.0003"),
        ]
        db.add_all(papers)
        db.commit()
        for p in papers:
            await ingest_paper_content(db, settings, emb, vs, p, pdf_bytes=None)
        sess = ResearchSession(user_id=uid, query="Compare planning", research_mode="autonomous")
        db.add(sess)
        db.commit()
        for p in papers:
            db.add(SessionPaper(session_id=sess.id, paper_id=p.id, relevance_score=0.9, content_level="abstract"))
        db.commit()
        sid = sess.id
        pids = [str(p.id) for p in papers]

    orch._save_checkpoint(
        str(sid),
        {"session_id": str(sid), "user_id": str(uid), "query": "Compare planning", "research_mode": "autonomous", "paper_ids": pids, "document_ids": [], "retry_count": 0},
        failed_node="knowledge_retrieval",
    )
    await orch.execute_session(sid, resume=True)

    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "completed"
        res = done.result
        # 1. All 3 citations (including [3] from research_gaps & [2] from comparison) have contiguous Evidence Cards 1..3
        cit_nums = [c.number for c in res.citations]
        assert cit_nums == list(range(1, len(res.citations) + 1))
        all_used = collect_report_citation_numbers(res.executive_summary, res.final_answer, res.structured_findings)
        assert set(all_used).issubset(set(cit_nums))
        # 2. Ungrounded 18.38% metric is flagged and status is partially_verified (and abstract-only citations are NOT page-verified)
        assert res.verification_status == "partially_verified"
        assert any("18.38%" in u for u in res.structured_findings.get("unsupported_claims", []))
        assert all(c.verified is False for c in res.citations)
