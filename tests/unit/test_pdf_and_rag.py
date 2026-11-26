import uuid

import pytest

from app.document_processing.pdf_processor import (
    PDFValidationError,
    extract_pdf,
    semantic_chunk_pages,
)
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_uploaded_pdf, retrieve_evidence
from app.rag.vector_store import MemoryVectorStore
from tests.conftest import make_sample_pdf


def test_pdf_validation_rejects_non_pdf():
    with pytest.raises(PDFValidationError):
        extract_pdf(b"not a pdf file")


def test_pdf_extraction_and_semantic_chunking():
    pdf_bytes = make_sample_pdf(
        [
            "Page one introduces Retrieval-Augmented Generation. Dense retrieval finds relevant passages.",
            "Page two evaluates latency and faithfulness. Hybrid search combines BM25 and vector similarity.",
        ],
        title="RAG Evaluation Study",
    )
    extracted = extract_pdf(pdf_bytes)
    assert extracted.title == "RAG Evaluation Study"
    assert extracted.page_count == 2
    assert len(extracted.pages) == 2

    chunks = semantic_chunk_pages(extracted.pages, target_chars=100, max_chars=250)
    assert len(chunks) >= 2
    assert chunks[0].page_number == 1
    assert any(c.page_number == 2 for c in chunks)


@pytest.mark.asyncio
async def test_user_document_isolation(test_app):
    pdf_a = make_sample_pdf(["Secret project alpha uses hybrid RAG retrieval."], title="User A Doc")
    pdf_b = make_sample_pdf(["User B notes on unrelated biology topics."], title="User B Doc")

    user_a = uuid.uuid4()
    user_b = uuid.uuid4()
    settings = test_app.state.settings
    embedder = EmbeddingService(provider="local")
    vs = MemoryVectorStore()

    with test_app.state.session_factory() as db:
        from app.models import User

        db.add(User(id=user_a, name="A", email="a@test.com", password_hash="x"))
        db.add(User(id=user_b, name="B", email="b@test.com", password_hash="y"))
        db.commit()

        doc_a = await ingest_uploaded_pdf(db, settings, embedder, vs, user_a, "a.pdf", pdf_a)
        doc_b = await ingest_uploaded_pdf(db, settings, embedder, vs, user_b, "b.pdf", pdf_b)

        # User B trying to retrieve User A's document_id must receive nothing
        leaked = await retrieve_evidence(
            db=db,
            embedder=embedder,
            vector_store=vs,
            query="hybrid RAG retrieval",
            user_id=user_b,
            paper_ids=[],
            document_ids=[doc_a.id],
        )
        assert leaked == []

        # User A retrieving their own document succeeds with page number
        own = await retrieve_evidence(
            db=db,
            embedder=embedder,
            vector_store=vs,
            query="hybrid RAG retrieval",
            user_id=user_a,
            paper_ids=[],
            document_ids=[doc_a.id],
        )
        assert len(own) == 1
        assert own[0].document_id == str(doc_a.id)
        assert own[0].page_number == 1
        assert doc_b.processing_status == "ready"
