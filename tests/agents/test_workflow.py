import uuid
from unittest.mock import AsyncMock, patch

import pytest

from app.core.config import Settings
from app.database.session import make_engine, make_session_factory
from app.models import ResearchSession, User
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_uploaded_pdf
from app.rag.vector_store import MemoryVectorStore
from app.research.sources import DiscoveredPaper
from app.services.llm import LLMClient, LLMConfig
from app.workflows.research_graph import ResearchOrchestrator
from tests.conftest import FakeLLMClient, make_sample_pdf


@pytest.mark.asyncio
async def test_document_mode_skips_discovery_and_verifies(tmp_path):
    settings = Settings(
        database_url="sqlite:///:memory:",
        upload_dir=str(tmp_path / "uploads"),
        llm_provider="openai",
        llm_api_key="test-key",
    )
    engine = make_engine(settings.database_url)
    sf = make_session_factory(engine)
    vs = MemoryVectorStore()
    embedder = EmbeddingService(provider="local")
    llm = FakeLLMClient(fail_verification_once=True)
    orch = ResearchOrchestrator(sf, settings, llm, embedder, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="Researcher", email="r@test.com", password_hash="x"))
        db.commit()
        doc = await ingest_uploaded_pdf(
            db,
            settings,
            embedder,
            vs,
            uid,
            "paper.pdf",
            make_sample_pdf(["Dense retrieval paired with generation reduces hallucinations."], title="Dense RAG"),
        )
        sess = ResearchSession(
            user_id=uid,
            query="Compare dense retrieval findings",
            research_mode="documents",
            document_ids=[str(doc.id)],
        )
        db.add(sess)
        db.commit()
        sid = sess.id

    events = []

    async def collect(ev):
        events.append(ev)

    await orch.execute_session(sid, emit=collect)

    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "completed"
        assert done.result is not None
        assert done.result.verification_status == "verified"
        assert len(done.result.citations) == 1
        assert done.result.citations[0].page_number == 1
        agent_names = [e.agent_name for e in done.executions]
        assert "research_discovery" not in agent_names
        assert "synthesis" in agent_names
        # Synthesis ran twice because verification failed once
        assert agent_names.count("synthesis") == 2
        assert any(ev["type"] == "session_completed" for ev in events)


@pytest.mark.asyncio
async def test_autonomous_mode_discovers_and_fails_cleanly_without_llm(tmp_path):
    settings = Settings(
        database_url="sqlite:///:memory:",
        upload_dir=str(tmp_path / "uploads"),
        llm_provider="none",
        llm_api_key="",
    )
    engine = make_engine(settings.database_url)
    sf = make_session_factory(engine)
    vs = MemoryVectorStore()
    embedder = EmbeddingService(provider="local")
    llm = LLMClient(LLMConfig(provider="none", api_key="", base_url="", model=""))
    orch = ResearchOrchestrator(sf, settings, llm, embedder, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="u@test.com", password_hash="x"))
        db.commit()
        sess = ResearchSession(user_id=uid, query="Latest RAG papers", research_mode="autonomous")
        db.add(sess)
        db.commit()
        sid = sess.id

    await orch.execute_session(sid)
    with sf() as db:
        failed = db.get(ResearchSession, sid)
        assert failed.status == "failed"
        assert "not configured" in (failed.error_message or "").lower()


@pytest.mark.asyncio
async def test_autonomous_mode_with_mocked_repositories(tmp_path):
    settings = Settings(
        database_url="sqlite:///:memory:",
        upload_dir=str(tmp_path / "uploads"),
        llm_provider="openai",
        llm_api_key="test-key",
    )
    engine = make_engine(settings.database_url)
    sf = make_session_factory(engine)
    vs = MemoryVectorStore()
    embedder = EmbeddingService(provider="local")
    llm = FakeLLMClient()
    orch = ResearchOrchestrator(sf, settings, llm, embedder, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="u2@test.com", password_hash="x"))
        db.commit()
        sess = ResearchSession(user_id=uid, query="Retrieval augmented generation", research_mode="autonomous")
        db.add(sess)
        db.commit()
        sid = sess.id

    mock_paper = DiscoveredPaper(
        title="Retrieval-Augmented Generation Survey",
        authors=["Jane Doe"],
        abstract="Dense retrieval paired with generation reduces hallucinations.",
        publication_year=2025,
        source="arxiv",
        external_id="2501.99999",
        paper_url="https://arxiv.org/abs/2501.99999",
        pdf_url=None,
    )
    with (
        patch("app.workflows.research_graph.search_arxiv", new=AsyncMock(return_value=[mock_paper])),
        patch("app.workflows.research_graph.search_semantic_scholar", new=AsyncMock(return_value=[])),
        patch("app.workflows.research_graph.search_crossref", new=AsyncMock(return_value=[])),
    ):
        await orch.execute_session(sid)

    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "completed"
        assert len(done.paper_links) == 1
        assert done.result is not None
        assert "PDF" in done.result.report_markdown or "OmniAgent" in done.result.report_markdown
