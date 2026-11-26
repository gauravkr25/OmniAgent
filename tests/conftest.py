import sys
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.config import Settings
from app.main import create_app
from app.rag.vector_store import MemoryVectorStore
from app.services.llm import LLMClient, LLMConfig, LLMUnavailableError


class FakeLLMClient(LLMClient):
    """Deterministic test LLM that returns valid structured JSON for each agent role."""

    def __init__(self, fail_verification_once: bool = False):
        super().__init__(LLMConfig(provider="openai", api_key="test-key", base_url="http://test", model="test-model"))
        self.calls: list[str] = []
        self.fail_verification_once = fail_verification_once
        self._ver_attempts = 0

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2500,
        json_mode: bool = False,
    ) -> str:
        self.calls.append(system_prompt[:60])
        sp = system_prompt.lower()
        if "research discovery agent" in sp:
            return '{"queries": ["retrieval augmented generation", "RAG survey"], "keywords": ["RAG", "retrieval"]}'
        if "critical analysis agent" in sp:
            return (
                '{"common_conclusions": ["Retrieval reduces hallucination [1]."], '
                '"conflicting_findings": ["Chunk size sensitivity varies across domains."], '
                '"research_gaps": ["Long-horizon multi-hop evaluation remains limited."], '
                '"limitations": ["Small benchmark sample sizes."], '
                '"comparison": [{"source": "Source 1", "methodology": "Dense retrieval + LLM", '
                '"results": "Improved factual accuracy", "limitations": "Latency overhead"}]}'
            )
        if "synthesis agent" in sp:
            return (
                '{"executive_summary": "Retrieval-Augmented Generation improves grounding [1].", '
                '"final_answer": "Based on the retrieved evidence, dense retrieval paired with generation reduces '
                'hallucinations and improves factual grounding [1].", '
                '"key_findings": ["Dense retrieval improves grounding [1]."], '
                '"research_gaps": ["Multi-hop reasoning benchmarks."], '
                '"limitations": ["Corpus freshness constraints."], '
                '"cited_numbers": [1]}'
            )
        if "verification agent" in sp:
            self._ver_attempts += 1
            if self.fail_verification_once and self._ver_attempts == 1:
                return '{"passed": false, "status": "needs_revision", "unsupported_claims": ["Need explicit citation"], "feedback": "Cite [1] clearly."}'
            return '{"passed": true, "status": "verified", "unsupported_claims": [], "feedback": "All claims supported."}'
        return "Follow-up answer grounded in [1]."


def make_sample_pdf(pages_text: list[str], title: str = "Sample Research Paper") -> bytes:
    doc = fitz.open()
    doc.set_metadata({"title": title, "author": "Alice Smith, Bob Jones", "creationDate": "D:20250101000000"})
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def test_app(tmp_path):
    settings = Settings(
        database_url="sqlite:///:memory:",
        jwt_secret="test-secret-key-32-chars-minimum!!",
        upload_dir=str(tmp_path / "uploads"),
        chroma_path=str(tmp_path / "chroma"),
        llm_provider="openai",
        llm_api_key="test-key",
        embedding_provider="local",
        rate_limit_per_minute=1000,
        auth_rate_limit_per_minute=1000,
    )
    app = create_app(settings=settings, vector_store=MemoryVectorStore(), llm_client=FakeLLMClient())
    return app


@pytest.fixture()
def client(test_app):
    with TestClient(test_app) as c:
        yield c
