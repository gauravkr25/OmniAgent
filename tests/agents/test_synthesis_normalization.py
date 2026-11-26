import uuid

import pytest

from app.core.config import Settings
from app.database.session import make_engine, make_session_factory
from app.models import ResearchSession, User
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_uploaded_pdf
from app.rag.vector_store import MemoryVectorStore
from app.services.llm import LLMClient, LLMConfig
from app.workflows.research_graph import (
    ResearchOrchestrator,
    normalize_cited_numbers,
    normalize_dict_list,
    normalize_str_list,
)
from tests.conftest import make_sample_pdf


def test_normalization_helpers_preserve_valid_ints_and_handle_scalars():
    assert normalize_cited_numbers(1, max_index=5) == [1]
    assert normalize_cited_numbers(99, max_index=5) == []
    assert normalize_cited_numbers(True, max_index=5) == []
    assert normalize_cited_numbers("1, 3", max_index=5) == [1, 3]
    assert normalize_cited_numbers(["2", 1, True, 0, 8], max_index=5) == [1, 2]

    assert normalize_str_list("Single gap") == ["Single gap"]
    assert normalize_str_list(["A", 2, None, ""]) == ["A", "2"]
    assert normalize_dict_list({"source": "S1", "methodology": "M1"}) == [{"source": "S1", "methodology": "M1"}]


@pytest.mark.asyncio
async def test_synthesis_handles_scalar_int_cited_numbers_and_resumes(tmp_path):
    class ScalarCitedNumbersLLM(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(provider="openai", api_key="k", base_url="http://t", model="m", rpm_limit=0))
            self.fail_synth_once = True

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            if "critical analysis agent" in sp:
                return (
                    '{"common_conclusions":"Dense retrieval improves recall.",'
                    '"conflicting_findings":[],'
                    '"research_gaps":"Needs multi-hop benchmarks.",'
                    '"limitations":["Small corpus."],'
                    '"comparison":{"source":"Doc 1","methodology":"DPR","results":"High recall","limitations":"Latency"}}'
                )
            if "synthesis agent" in sp:
                if self.fail_synth_once:
                    self.fail_synth_once = False
                    raise RuntimeError("Transient synthesis error")
                # Intentionally omit inline [1] and return scalar int cited_numbers: 1
                return (
                    '{"executive_summary":"Dense retrieval improves recall.",'
                    '"final_answer":"Dense retrieval improves recall across evaluated benchmarks.",'
                    '"key_findings":"Improves recall.",'
                    '"research_gaps":"Needs multi-hop benchmarks.",'
                    '"limitations":["Small corpus."],'
                    '"cited_numbers":1}'
                )
            if "verification agent" in sp:
                return '{"passed":true,"status":"verified","unsupported_claims":[],"feedback":"All claims supported."}'
            return '{"queries":["RAG"]}'

    settings = Settings(database_url="sqlite:///:memory:", upload_dir=str(tmp_path / "uploads"), llm_api_key="k")
    sf = make_session_factory(make_engine(settings.database_url))
    vs = MemoryVectorStore()
    emb = EmbeddingService(provider="local")
    llm = ScalarCitedNumbersLLM()
    orch = ResearchOrchestrator(sf, settings, llm, emb, vs)

    uid = uuid.uuid4()
    with sf() as db:
        db.add(User(id=uid, name="U", email="scalar@example.com", password_hash="x"))
        db.commit()
        doc = await ingest_uploaded_pdf(
            db, settings, emb, vs, uid, "p.pdf", make_sample_pdf(["Dense retrieval improves recall."], title="Doc 1")
        )
        sess = ResearchSession(user_id=uid, query="Evaluate DPR", research_mode="documents", document_ids=[str(doc.id)])
        db.add(sess)
        db.commit()
        sid = sess.id

    # First run fails at synthesis
    await orch.execute_session(sid)
    with sf() as db:
        s1 = db.get(ResearchSession, sid)
        assert s1.status == "failed"

    # Resume from synthesis: must NOT rerun earlier agents, and must handle scalar int cited_numbers=1
    await orch.execute_session(sid, resume=True)
    with sf() as db:
        s2 = db.get(ResearchSession, sid)
        assert s2.status == "completed"
        assert s2.result is not None
        assert s2.result.structured_findings["comparison"][0]["source"] == "Doc 1"
        names = [e.agent_name for e in s2.executions]
        assert names.count("document_analysis") == 1
        assert names.count("knowledge_retrieval") == 1
        assert names.count("critical_analysis") == 1
        assert "report_generation" in names
