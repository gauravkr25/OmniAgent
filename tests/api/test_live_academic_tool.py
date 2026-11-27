"""Tests for live academic search tool integration in Follow-up Chat and Research Workflow."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.api import chat_reports_system
from app.core.config import Settings
from app.main import create_app
from app.rag.vector_store import MemoryVectorStore
from app.research.connectors.base import DiscoveredPaper, ProviderSearchResult
from app.research.tools import AcademicToolOutput, needs_live_academic_search
from tests.conftest import FakeLLMClient


class LiveSearchAwareFakeLLM(FakeLLMClient):
    """Fake LLM that inspects the prompt to confirm live API results & provider status arrived."""

    def __init__(self):
        super().__init__()
        self.seen_prompts: list[str] = []

    async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        if kwargs.get("json_mode"):
            return await super().complete(system_prompt, user_prompt, **kwargs)
        self.seen_prompts.append(user_prompt)
        return (
            "Live academic search executed across arXiv, Crossref, OpenAlex, and Semantic Scholar. "
            "Key verified papers include Local RAG-based learning assistant in educational applications [1] "
            "(DOI: 10.1109/ines69513.2026.11661105, https://doi.org/10.1109/ines69513.2026.11661105) "
            "and Educational RAG Preprint [2] (arXiv:2604.01733, https://arxiv.org/abs/2604.01733). "
            "Provider note: semantic_scholar returned HTTP 429 rate_limited."
        )


def test_needs_live_academic_search_detection():
    assert needs_live_academic_search('Search for "Retrieval-Augmented Generation in educational systems"') is True
    assert needs_live_academic_search("Perform actual live verification using Crossref, OpenAlex, Semantic Scholar and arXiv") is True
    assert needs_live_academic_search("Find 5 peer-reviewed papers on personalized AI tutoring") is True
    assert needs_live_academic_search("Compare dense retrieval findings in my uploaded PDF") is False


def test_followup_chat_invokes_live_academic_search_and_preserves_attribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'live_tool.db'}",
        upload_dir=str(tmp_path / "uploads"),
        chroma_path=str(tmp_path / "chroma"),
        embedding_provider="local",
        llm_provider="openai",
        llm_api_key="test-key",
        rate_limit_per_minute=500,
        auth_rate_limit_per_minute=200,
    )
    fake_llm = LiveSearchAwareFakeLLM()
    app = create_app(
        settings=settings,
        vector_store=MemoryVectorStore(),
        llm_client=fake_llm,
    )
    client = TestClient(app)

    reg = client.post(
        "/api/auth/register",
        json={"name": "Researcher", "email": "live@example.com", "password": "password123"},
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    # Upload an internal Markdown document so uploaded excerpts exist alongside live API results
    md_bytes = b"# CampusAI Notes\n\nInternal architecture draft mentioning RAG for students.\n"
    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("campusai_notes.md", md_bytes, "text/markdown")},
    )
    assert up.status_code == 201
    doc_id = up.json()[0]["id"]

    # Create a documents-only session
    sess_res = client.post(
        "/api/research/query?sync=true",
        headers=headers,
        json={
            "query": "Summarize internal architecture notes",
            "research_mode": "documents",
            "document_ids": [doc_id],
        },
    )
    assert sess_res.status_code == 201, sess_res.text
    session_id = sess_res.json()["id"]

    # Mock the live academic search tool to return real-shaped results + 1 rate-limited provider
    live_papers = [
        DiscoveredPaper(
            title="Local RAG-based learning assistant in educational applications",
            authors=["Kata Horvath", "Csaba Hajdu"],
            abstract="Evaluates a local RAG assistant for university courses.",
            publication_year=2026,
            source="crossref",
            external_id="10.1109/ines69513.2026.11661105",
            doi="10.1109/ines69513.2026.11661105",
            paper_url="https://doi.org/10.1109/ines69513.2026.11661105",
            venue="2026 IEEE 30th INES",
            publication_type="conference-paper",
            is_peer_reviewed=True,
            relevance_score=0.81,
        ),
        DiscoveredPaper(
            title="Educational RAG Preprint",
            authors=["Meftun Akarsu"],
            abstract="Benchmarks corrective and hybrid retrieval in educational QA.",
            publication_year=2026,
            source="arxiv",
            external_id="2604.01733",
            arxiv_id="2604.01733",
            paper_url="https://arxiv.org/abs/2604.01733",
            venue="arXiv (cs.CL)",
            publication_type="preprint",
            is_peer_reviewed=False,
            relevance_score=0.77,
        ),
    ]
    mock_tool = AsyncMock(
        return_value=AcademicToolOutput(
            queries_executed=["Retrieval-Augmented Generation in educational systems"],
            papers=live_papers,
            provider_statuses=[
                ProviderSearchResult(provider="arxiv", query="q", papers=[live_papers[1]], status="ok", http_status=200).to_summary(),
                ProviderSearchResult(provider="crossref", query="q", papers=[live_papers[0]], status="ok", http_status=200).to_summary(),
                ProviderSearchResult(provider="openalex", query="q", papers=[], status="ok", http_status=200).to_summary(),
                ProviderSearchResult(
                    provider="semantic_scholar",
                    query="q",
                    papers=[],
                    status="rate_limited",
                    http_status=429,
                    error="semantic_scholar rate limited (HTTP 429)",
                ).to_summary(),
            ],
            total_raw=2,
            total_deduped=2,
        )
    )
    monkeypatch.setattr(chat_reports_system, "search_academic_literature", mock_tool)

    # Ask the Follow-up Research Assistant to search live literature
    chat_res = client.post(
        "/api/chat/message",
        headers=headers,
        json={
            "session_id": session_id,
            "message": 'Search for "Retrieval-Augmented Generation in educational systems" using Crossref, OpenAlex, Semantic Scholar, and arXiv.',
        },
    )
    assert chat_res.status_code == 200, chat_res.text
    msg = chat_res.json()
    assert mock_tool.await_count == 1
    assert "unable to perform live API lookups" not in msg["content"]
    assert "https://doi.org/10.1109/ines69513.2026.11661105" in msg["content"]

    # Confirm prompt contained live API origin, metadata, provider status, and uploaded origin separately
    assert len(fake_llm.seen_prompts) == 1
    prompt_sent = fake_llm.seen_prompts[0]
    assert 'origin="live_academic_api"' in prompt_sent
    assert 'origin="uploaded_document"' in prompt_sent
    assert "10.1109/ines69513.2026.11661105" in prompt_sent
    assert "semantic_scholar: RATE_LIMITED" in prompt_sent

    # Confirm response metadata preserves live_discovery + verified clickable citations
    meta = msg["meta"]
    assert meta["live_discovery"]["executed"] is True
    assert meta["live_discovery"]["papers_count"] == 2
    assert any(p["provider"] == "semantic_scholar" and p["status"] == "rate_limited" for p in meta["live_discovery"]["providers"])
    assert len(meta["sources"]) == 2
    assert meta["sources"][0]["evidence_origin"] == "live_academic_api"
    assert meta["sources"][0]["url"] == "https://doi.org/10.1109/ines69513.2026.11661105"
    assert meta["sources"][0]["verified"] is True
