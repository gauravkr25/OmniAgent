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
    LLMClient,
    LLMConfig,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
)
from app.workflows.research_graph import ResearchOrchestrator
from tests.conftest import make_sample_pdf


def _mock_response(status_code: int, json_body=None, text_body: str = "", headers: dict | None = None):
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    if json_body is not None:
        return httpx.Response(status_code, json=json_body, headers=headers or {}, request=req)
    return httpx.Response(status_code, text=text_body, headers=headers or {}, request=req)


@pytest.mark.asyncio
async def test_http_429_with_retry_after_recovers():
    client = LLMClient(
        LLMConfig(
            provider="openai",
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model="test-model",
            max_retries=2,
            base_backoff_seconds=0.01,
            max_backoff_seconds=1.0,
            rpm_limit=0,
        )
    )
    responses = [
        _mock_response(429, text_body='{"error":{"message":"Rate limit"}}', headers={"Retry-After": "0.05"}),
        _mock_response(200, json_body={"choices": [{"message": {"content": "RECOVERED_OK"}}]}),
    ]
    with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=responses)) as mock_post:
        out = await client.complete("sys", "usr")
        assert out == "RECOVERED_OK"
        assert client.last_retry_count == 1
        assert mock_post.call_count == 2


@pytest.mark.asyncio
async def test_http_429_without_retry_after_uses_backoff_and_recovers():
    client = LLMClient(
        LLMConfig(
            provider="openai",
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model="test-model",
            max_retries=2,
            base_backoff_seconds=0.01,
            max_backoff_seconds=0.05,
            rpm_limit=0,
        )
    )
    responses = [
        _mock_response(429, text_body='{"error":{"message":"Too many requests per minute"}}'),
        _mock_response(429, text_body='{"error":{"message":"Too many requests per minute"}}'),
        _mock_response(200, json_body={"choices": [{"message": {"content": "BACKOFF_OK"}}]}),
    ]
    with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=responses)) as mock_post:
        out = await client.complete("sys", "usr")
        assert out == "BACKOFF_OK"
        assert client.last_retry_count == 2
        assert mock_post.call_count == 3


@pytest.mark.asyncio
async def test_repeated_429_raises_rate_limit_error():
    client = LLMClient(
        LLMConfig(
            provider="openai",
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model="test-model",
            max_retries=2,
            base_backoff_seconds=0.01,
            max_backoff_seconds=0.02,
            rpm_limit=0,
        )
    )
    responses = [_mock_response(429, text_body="RPM limit exceeded") for _ in range(3)]
    with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=responses)) as mock_post:
        with pytest.raises(LLMRateLimitError):
            await client.complete("sys", "usr")
        assert mock_post.call_count == 3


@pytest.mark.asyncio
async def test_daily_quota_exhausted_fails_without_retrying():
    client = LLMClient(
        LLMConfig(
            provider="openai",
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model="test-model",
            max_retries=5,
            base_backoff_seconds=0.01,
            rpm_limit=0,
        )
    )
    body = '{"error":{"code":429,"message":"Quota exceeded for metric: generate_content_free_tier_requests_PerDay, limit: 0"}}'
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_mock_response(429, text_body=body))) as mock_post:
        with pytest.raises(LLMQuotaExhaustedError):
            await client.complete("sys", "usr")
        assert mock_post.call_count == 1


@pytest.mark.asyncio
async def test_workflow_resumes_from_failed_agent_without_rerunning_completed_agents(tmp_path):
    class FlakyCriticalLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))
            self.crit_calls = 0

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "critical analysis agent" in sp:
                self.crit_calls += 1
                if self.crit_calls == 1:
                    raise LLMRateLimitError("Simulated 429 during critical_analysis")
                return (
                    '{"common_conclusions":["Dense retrieval helps [1]."],'
                    '"conflicting_findings":[],"research_gaps":["Long context."],'
                    '"limitations":["Small test."],"comparison":[{"source":"Doc 1","methodology":"DPR","results":"High recall","limitations":"Latency"}]}'
                )
            if "synthesis agent" in sp:
                return (
                    '{"executive_summary":"Dense retrieval improves grounding [1].",'
                    '"final_answer":"Dense retrieval improves grounding [1].",'
                    '"key_findings":["Improves grounding [1]."],'
                    '"research_gaps":["Long context."],"limitations":["Small test."],"cited_numbers":[1]}'
                )
            if "verification agent" in sp:
                return '{"passed":true,"status":"verified","unsupported_claims":[],"feedback":"Verified."}'
            return '{"queries":["RAG"]}'

    settings = Settings(database_url="sqlite:///:memory:", upload_dir=str(tmp_path / "uploads"), llm_api_key="k")
    sf = make_session_factory(make_engine(settings.database_url))
    vs = MemoryVectorStore()
    emb = EmbeddingService(provider="local")
    llm = FlakyCriticalLLM()
    orch = ResearchOrchestrator(sf, settings, llm, emb, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="resume@example.com", password_hash="x"))
        db.commit()
        doc = await ingest_uploaded_pdf(
            db, settings, emb, vs, uid, "p.pdf", make_sample_pdf(["Dense retrieval improves grounding."], title="Doc 1")
        )
        sess = ResearchSession(user_id=uid, query="Compare", research_mode="documents", document_ids=[str(doc.id)])
        db.add(sess)
        db.commit()
        sid = sess.id

    # Run 1: fails at critical_analysis
    await orch.execute_session(sid)
    with sf() as db:
        s1 = db.get(ResearchSession, sid)
        assert s1.status == "failed"
        assert "critical_analysis" in (s1.error_message or "")

    # Run 2: resume from critical_analysis (must NOT rerun document_analysis or knowledge_retrieval)
    await orch.execute_session(sid, resume=True)
    with sf() as db:
        s2 = db.get(ResearchSession, sid)
        assert s2.status == "completed"
        assert s2.result is not None
        assert s2.result.verification_status == "verified"
        names = [e.agent_name for e in s2.executions]
        assert names.count("document_analysis") == 1
        assert names.count("knowledge_retrieval") == 1
        assert names.count("critical_analysis") == 2  # 1 failed + 1 resumed
        assert "synthesis" in names and "verification" in names and "report_generation" in names


@pytest.mark.asyncio
async def test_quota_exhausted_preserves_state_and_resumes_from_synthesis(tmp_path):
    class QuotaAtSynthesisLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))
            self.synth_calls = 0

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "critical analysis agent" in sp:
                return (
                    '{"common_conclusions":["Dense retrieval helps [1]."],'
                    '"conflicting_findings":[],"research_gaps":["Long context."],'
                    '"limitations":["Small test."],"comparison":[{"source":"Doc 1","methodology":"DPR","results":"High recall","limitations":"Latency"}]}'
                )
            if "synthesis agent" in sp:
                self.synth_calls += 1
                if self.synth_calls == 1:
                    raise LLMQuotaExhaustedError("LLM daily or billing quota is exhausted.")
                return (
                    '{"executive_summary":"Dense retrieval improves grounding [1].",'
                    '"final_answer":"Dense retrieval improves grounding [1].",'
                    '"key_findings":["Improves grounding [1]."],'
                    '"research_gaps":["Long context."],"limitations":["Small test."],"cited_numbers":[1]}'
                )
            if "verification agent" in sp:
                return '{"passed":true,"status":"verified","unsupported_claims":[],"feedback":"Verified."}'
            return '{"queries":["RAG"]}'

    settings = Settings(database_url="sqlite:///:memory:", upload_dir=str(tmp_path / "uploads"), llm_api_key="k")
    sf = make_session_factory(make_engine(settings.database_url))
    vs = MemoryVectorStore()
    emb = EmbeddingService(provider="local")
    llm = QuotaAtSynthesisLLM()
    orch = ResearchOrchestrator(sf, settings, llm, emb, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="quota@example.com", password_hash="x"))
        db.commit()
        doc = await ingest_uploaded_pdf(
            db, settings, emb, vs, uid, "q.pdf", make_sample_pdf(["Dense retrieval improves grounding."], title="Doc 1")
        )
        sess = ResearchSession(user_id=uid, query="Compare", research_mode="documents", document_ids=[str(doc.id)])
        db.add(sess)
        db.commit()
        sid = sess.id

    # Run 1: fails at synthesis with quota_exhausted; must NOT create a report
    await orch.execute_session(sid)
    with sf() as db:
        s1 = db.get(ResearchSession, sid)
        assert s1.status == "quota_exhausted"
        assert s1.result is None
        assert any(e.agent_name == "critical_analysis" and e.execution_status == "completed" for e in s1.executions)
        assert any(e.agent_name == "synthesis" and e.execution_status == "quota_exhausted" for e in s1.executions)

    # Run 2: resume from synthesis without rerunning document_analysis, knowledge_retrieval, or critical_analysis
    await orch.execute_session(sid, resume=True)
    with sf() as db:
        s2 = db.get(ResearchSession, sid)
        assert s2.status == "completed"
        assert s2.result is not None
        assert s2.result.verification_status == "verified"
        names = [e.agent_name for e in s2.executions]
        assert names.count("document_analysis") == 1
        assert names.count("knowledge_retrieval") == 1
        assert names.count("critical_analysis") == 1
        assert names.count("synthesis") == 2
        assert "verification" in names and "report_generation" in names
