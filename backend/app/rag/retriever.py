"""Document ingestion & source-aware semantic retrieval with strict user isolation."""
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.document_processing.pdf_processor import (
    PDFValidationError,
    extract_pdf,
    semantic_chunk_pages,
)
from app.models import Document, DocumentChunk, ResearchPaper
from app.rag.embeddings import EmbeddingService
from app.rag.vector_store import RetrievedChunk, VectorRecord, VectorStore


@dataclass
class EvidenceItem:
    ref_id: str
    source_type: str  # "paper" | "document"
    paper_id: str | None
    document_id: str | None
    title: str
    authors: list[str]
    year: int | None
    page_number: int | None
    url: str | None
    text: str
    score: float
    doi: str | None = None
    source: str | None = None
    external_id: str | None = None


def sanitize_filename(name: str) -> str:
    base = os.path.basename(name or "document.pdf")
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not clean.lower().endswith(".pdf"):
        clean = f"{clean or 'document'}.pdf"
    return clean[:120]


async def ingest_uploaded_pdf(
    db: Session,
    settings: Settings,
    embedder: EmbeddingService,
    vector_store: VectorStore,
    user_id: uuid.UUID,
    filename: str,
    data: bytes,
) -> Document:
    safe_name = sanitize_filename(filename)
    user_dir = Path(settings.upload_dir) / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    doc_id = uuid.uuid4()
    storage_path = user_dir / f"{doc_id}_{safe_name}"

    doc = Document(
        id=doc_id,
        user_id=user_id,
        filename=safe_name,
        storage_path=str(storage_path),
        processing_status="processing",
        size_bytes=len(data),
    )
    db.add(doc)
    db.commit()

    try:
        extracted = extract_pdf(data, max_mb=settings.max_upload_mb, max_pages=settings.max_pdf_pages)
        storage_path.write_bytes(data)

        chunks = semantic_chunk_pages(
            extracted.pages,
            use_semantic_boundaries=settings.semantic_chunking,
        )
        if not chunks:
            raise PDFValidationError("No extractable text found in PDF.")

        embeddings = await embedder.embed_texts([c.text for c in chunks])
        records: list[VectorRecord] = []
        db_chunks: list[DocumentChunk] = []

        for chunk, vec in zip(chunks, embeddings):
            emb_ref = f"doc:{doc.id}:{chunk.chunk_index}"
            db_chunks.append(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_text=chunk.text,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    embedding_reference=emb_ref,
                )
            )
            records.append(
                VectorRecord(
                    id=emb_ref,
                    text=chunk.text,
                    embedding=vec,
                    metadata={
                        "scope": "user_document",
                        "user_id": str(user_id),
                        "document_id": str(doc.id),
                        "title": extracted.title or safe_name,
                        "authors": ", ".join(extracted.authors[:5]),
                        "year": extracted.publication_year or 0,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

        vector_store.upsert(records)
        db.add_all(db_chunks)
        doc.title = extracted.title or safe_name
        doc.authors = extracted.authors
        doc.publication_year = extracted.publication_year
        doc.page_count = extracted.page_count
        doc.chunk_count = len(chunks)
        doc.processing_status = "ready"
        db.commit()
        db.refresh(doc)
        return doc
    except Exception as exc:
        doc.processing_status = "failed"
        doc.error_message = str(exc)
        db.commit()
        db.refresh(doc)
        raise


async def ingest_paper_content(
    db: Session,
    settings: Settings,
    embedder: EmbeddingService,
    vector_store: VectorStore,
    paper: ResearchPaper,
    pdf_bytes: bytes | None = None,
) -> str:
    """Ingests paper full text (if PDF bytes provided & valid) or falls back to title+abstract."""
    existing = db.scalar(select(DocumentChunk.id).where(DocumentChunk.paper_id == paper.id).limit(1))
    if existing:
        # Already indexed
        has_pages = db.scalar(
            select(DocumentChunk.id).where(DocumentChunk.paper_id == paper.id, DocumentChunk.page_number.is_not(None)).limit(1)
        )
        return "full_text" if has_pages else "abstract"

    chunks_to_store: list[tuple[int, int | None, str]] = []
    content_level = "metadata"

    if pdf_bytes:
        try:
            extracted = extract_pdf(pdf_bytes, max_mb=settings.max_pdf_download_mb, max_pages=settings.max_pdf_pages)
            sem_chunks = semantic_chunk_pages(
                extracted.pages,
                use_semantic_boundaries=settings.semantic_chunking,
            )
            if sem_chunks:
                chunks_to_store = [(c.chunk_index, c.page_number, c.text) for c in sem_chunks]
                content_level = "full_text"
        except Exception:
            chunks_to_store = []

    if not chunks_to_store:
        text_parts = [paper.title]
        if paper.abstract:
            text_parts.append(paper.abstract)
            content_level = "abstract"
        combined = "\n\n".join(text_parts).strip()
        if combined:
            chunks_to_store = [(0, None, combined)]

    if not chunks_to_store:
        return "metadata"

    embeddings = await embedder.embed_texts([t for _, _, t in chunks_to_store])
    records: list[VectorRecord] = []
    db_chunks: list[DocumentChunk] = []

    for (idx, page_num, text), vec in zip(chunks_to_store, embeddings):
        emb_ref = f"paper:{paper.id}:{idx}"
        db_chunks.append(
            DocumentChunk(
                paper_id=paper.id,
                chunk_text=text,
                page_number=page_num,
                chunk_index=idx,
                embedding_reference=emb_ref,
            )
        )
        meta = {
            "scope": "public_paper",
            "paper_id": str(paper.id),
            "title": paper.title,
            "authors": ", ".join((paper.authors or [])[:5]),
            "year": paper.publication_year or 0,
            "url": paper.paper_url or paper.pdf_url or "",
            "chunk_index": idx,
        }
        if page_num is not None:
            meta["page_number"] = page_num
        records.append(VectorRecord(id=emb_ref, text=text, embedding=vec, metadata=meta))

    vector_store.upsert(records)
    db.add_all(db_chunks)
    db.commit()
    return content_level


def _to_evidence(chunk: RetrievedChunk, paper_map: dict[str, ResearchPaper], doc_map: dict[str, Document]) -> EvidenceItem | None:
    meta = chunk.metadata
    if meta.get("scope") == "user_document":
        doc_id = str(meta.get("document_id", ""))
        doc = doc_map.get(doc_id)
        if not doc:
            return None
        return EvidenceItem(
            ref_id=chunk.id,
            source_type="document",
            paper_id=None,
            document_id=doc_id,
            title=doc.title or doc.filename,
            authors=doc.authors or [],
            year=doc.publication_year,
            page_number=meta.get("page_number"),
            url=None,
            text=chunk.text,
            score=round(chunk.score, 4),
        )
    paper_id = str(meta.get("paper_id", ""))
    paper = paper_map.get(paper_id)
    if not paper:
        return None
    return EvidenceItem(
        ref_id=chunk.id,
        source_type="paper",
        paper_id=paper_id,
        document_id=None,
        title=paper.title,
        authors=paper.authors or [],
        year=paper.publication_year,
        page_number=meta.get("page_number"),
        url=paper.paper_url or paper.pdf_url,
        text=chunk.text,
        score=round(chunk.score, 4),
        doi=paper.doi,
        source=paper.source,
        external_id=paper.external_id,
    )


async def retrieve_evidence(
    db: Session,
    embedder: EmbeddingService,
    vector_store: VectorStore,
    query: str,
    user_id: uuid.UUID,
    paper_ids: list[uuid.UUID],
    document_ids: list[uuid.UUID],
    top_k: int = 12,
) -> list[EvidenceItem]:
    """Retrieve relevant chunks strictly scoped to the session's papers and the user's own documents."""
    q_vec = await embedder.embed_query(query)
    raw_chunks: list[RetrievedChunk] = []

    paper_map: dict[str, ResearchPaper] = {}
    if paper_ids:
        papers = db.scalars(select(ResearchPaper).where(ResearchPaper.id.in_(paper_ids))).all()
        paper_map = {str(p.id): p for p in papers}
        for pid in paper_map:
            raw_chunks.extend(
                vector_store.query(
                    q_vec,
                    top_k=max(3, top_k // max(1, len(paper_map)) + 2),
                    where={"$and": [{"scope": "public_paper"}, {"paper_id": pid}]},
                )
            )

    doc_map: dict[str, Document] = {}
    if document_ids:
        # Enforce strict user-level document isolation
        docs = db.scalars(
            select(Document).where(
                Document.id.in_(document_ids),
                Document.user_id == user_id,
                Document.processing_status == "ready",
            )
        ).all()
        doc_map = {str(d.id): d for d in docs}
        for did in doc_map:
            raw_chunks.extend(
                vector_store.query(
                    q_vec,
                    top_k=max(3, top_k // max(1, len(doc_map)) + 2),
                    where={"$and": [{"scope": "user_document"}, {"user_id": str(user_id)}, {"document_id": did}]},
                )
            )

    seen: set[str] = set()
    items: list[EvidenceItem] = []
    for ch in sorted(raw_chunks, key=lambda c: c.score, reverse=True):
        if ch.id in seen:
            continue
        seen.add(ch.id)
        ev = _to_evidence(ch, paper_map, doc_map)
        if ev:
            items.append(ev)
        if len(items) >= top_k:
            break
    return items
