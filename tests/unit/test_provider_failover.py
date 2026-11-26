import uuid
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.core.config import Settings
from app.database.session import make_engine, make_session_factory
from app.models import ResearchSession, User
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_uploaded_pdf
from app.rag.vector_store import MemoryVectorStore
from app.services.llm import (
    LLMAuthError,
    LLMClient,
    LLMConfig,
    LLMProviderManager,
)
from app.workflows.research_graph import ResearchOrchestrator
from tests.conftest import make_sample_pdf


def _resp(status: int, url: str, json_body=None, text_body: str = ""):
    req = httpx.Request("POST", url)
    if json_body is not None:
        return httpx.Response(status, json=json_body, request=req)
    return httpx.Response(status, text=text_body, request=req)


def test_provider_priority_and_no_secret_exposure():
    s = Settings(
        gemini_api_key="gem-secret-123",
        groq_api_key="groq-secret-456",
        openrouter_api_key="or-secret-789",
        llm_provider_priority="gemini,groq,openrouter",
    )
    mgr = LLMProviderManager.from_settings(s)
    assert [p["name"] for p in mgr.configured_providers()] == ["gemini", "groq", "openrouter"]
    serialized = str(mgr.configured_providers()) + str(mgr.get_stats())
    assert "gem-secret-123" not in serialized
    assert "groq-secret-456" not in serialized
    assert "or-secret-789" not in serialized


@pytest.mark.asyncio
async def test_failover_gemini_quota_to_groq():
    s = Settings(
        gemini_api_key="gem-k",
        groq_api_key="groq-k",
        openrouter_api_key="or-k",
        llm_max_retries=1,
        llm_base_backoff_seconds=0.01,
        llm_rpm_limit=0,
    )
    mgr = LLMProviderManager.from_settings(s)

    async def fake_post(self, url, headers=None, json=None):
        if "generativelanguage" in url:
            return _resp(429, url, text_body='{"error":{"message":"Quota exceeded PerDay limit: 0"}}')
        if "groq.com" in url:
            return _resp(200, url, json_body={"choices": [{"message": {"content": "GROQ_ANSWER"}}]})
        raise AssertionError(f"Unexpected call to {url}")

    with patch("httpx.AsyncClient.post", new=fake_post):
        out = await mgr.complete("sys", "usr")
        assert out == "GROQ_ANSWER"
        meta = mgr.last_execution_meta()
        assert meta["provider"] == "groq"
        assert meta["fallback_from"] == "gemini"
        stats = mgr.get_stats()
        assert stats["gemini"]["quota_exhausted"] == 1
        assert stats["groq"]["successes"] == 1


@pytest.mark.asyncio
async def test_failover_timeout_and_5xx_to_openrouter():
    s = Settings(
        gemini_api_key="gem-k",
        groq_api_key="groq-k",
        openrouter_api_key="or-k",
        llm_max_retries=1,
        llm_base_backoff_seconds=0.01,
        llm_max_backoff_seconds=0.02,
        llm_rpm_limit=0,
    )
    mgr = LLMProviderManager.from_settings(s)

    async def fake_post(self, url, headers=None, json=None):
        if "generativelanguage" in url:
            raise httpx.ReadTimeout("Timed out")
        if "groq.com" in url:
            return _resp(503, url, text_body="Service unavailable")
        if "openrouter.ai" in url:
            return _resp(200, url, json_body={"choices": [{"message": {"content": "OR_RECOVERED"}}]})
        raise AssertionError(f"Unexpected call to {url}")

    with patch("httpx.AsyncClient.post", new=fake_post):
        out = await mgr.complete("sys", "usr")
        assert out == "OR_RECOVERED"
        assert mgr.last_execution_meta()["provider"] == "openrouter"
        assert mgr.last_execution_meta()["fallback_from"] == "gemini"


@pytest.mark.asyncio
async def test_no_failover_on_invalid_api_key():
    s = Settings(
        gemini_api_key="bad-gem-key",
        groq_api_key="groq-k",
        llm_max_retries=1,
        llm_rpm_limit=0,
    )
    mgr = LLMProviderManager.from_settings(s)
    called_urls = []

    async def fake_post(self, url, headers=None, json=None):
        called_urls.append(url)
        return _resp(401, url, text_body="Invalid API key")

    with patch("httpx.AsyncClient.post", new=fake_post):
        with pytest.raises(LLMAuthError) as exc_info:
            await mgr.complete("sys", "usr")
        assert "bad-gem-key" not in str(exc_info.value)
        assert len(called_urls) == 1
        assert "generativelanguage" in called_urls[0]


@pytest.mark.asyncio
async def test_json_compatibility_when_response_format_unsupported():
    client = LLMClient(
        LLMConfig(provider="openai", name="groq", api_key="k", base_url="https://api.groq.com/openai/v1", model="m", rpm_limit=0)
    )
    responses = [
        _resp(400, "https://api.groq.com/openai/v1/chat/completions", text_body="response_format not supported"),
        _resp(
            200,
            "https://api.groq.com/openai/v1/chat/completions",
            json_body={"choices": [{"message": {"content": '```json\n{"status":"ok"}\n```'}}]},
        ),
    ]
    with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=responses)):
        data = await client.complete_json("sys", "usr")
        assert data == {"status": "ok"}


@pytest.mark.asyncio
async def test_workflow_mid_run_failover_records_provider_telemetry(tmp_path):
    s = Settings(
        database_url="sqlite:///:memory:",
        upload_dir=str(tmp_path / "uploads"),
        gemini_api_key="gem-k",
        groq_api_key="groq-k",
        llm_max_retries=0,
        llm_rpm_limit=0,
    )
    sf = make_session_factory(make_engine(s.database_url))
    vs = MemoryVectorStore()
    emb = EmbeddingService(provider="local")
    mgr = LLMProviderManager.from_settings(s)
    orch = ResearchOrchestrator(sf, s, mgr, emb, vs)

    async def fake_post(self, url, headers=None, json=None):
        sys_msg = (json["messages"][0]["content"] or "").lower()
        if "generativelanguage" in url:
            return _resp(429, url, text_body='{"error":{"message":"Quota exceeded PerDay limit: 0"}}')
        if "critical analysis agent" in sys_msg:
            content = '{"common_conclusions":["Grounding helps [1]."],"conflicting_findings":[],"research_gaps":["Long context."],"limitations":["Small N."],"comparison":[{"source":"Doc 1","methodology":"RAG","results":"Good","limitations":"Small N"}]}'
        elif "synthesis agent" in sys_msg:
            content = '{"executive_summary":"Grounded [1].","final_answer":"Grounded [1].","key_findings":["Grounded [1]."],"research_gaps":["Long context."],"limitations":["Small N."],"cited_numbers":[1]}'
        elif "verification agent" in sys_msg:
            content = '{"passed":true,"status":"verified","unsupported_claims":[],"feedback":"OK"}'
        else:
            content = '{"queries":["RAG"]}'
        return _resp(200, url, json_body={"choices": [{"message": {"content": content}}]})

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="failover@example.com", password_hash="x"))
        db.commit()
        doc = await ingest_uploaded_pdf(
            db, s, emb, vs, uid, "p.pdf", make_sample_pdf(["Dense retrieval grounds LLMs."], title="Doc 1")
        )
        sess = ResearchSession(user_id=uid, query="Compare", research_mode="documents", document_ids=[str(doc.id)])
        db.add(sess)
        db.commit()
        sid = sess.id

    with patch("httpx.AsyncClient.post", new=fake_post):
        await orch.execute_session(sid)

    with sf() as db:
        done = db.get(ResearchSession, sid)
        assert done.status == "completed"
        assert done.result is not None
        assert done.result.verification_status == "verified"
        crit_ex = next(e for e in done.executions if e.agent_name == "critical_analysis")
        assert crit_ex.detail.get("llm_provider") == "groq"
        assert crit_ex.detail.get("fallback_from") == "gemini"
