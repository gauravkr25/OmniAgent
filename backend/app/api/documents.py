import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.rate_limit import client_ip
from app.document_processing.pdf_processor import PDFValidationError
from app.models import Document, User
from app.rag.retriever import ingest_uploaded_pdf
from app.schemas import DocumentOut

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("/upload", response_model=list[DocumentOut], status_code=status.HTTP_201_CREATED)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    request.app.state.api_limiter.check(f"upload:{current_user.id}:{client_ip(request)}")
    settings = request.app.state.settings
    existing_count = len(db.scalars(select(Document.id).where(Document.user_id == current_user.id)).all())
    if existing_count + len(files) > settings.max_documents_per_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document limit ({settings.max_documents_per_user}) exceeded.",
        )

    results: list[DocumentOut] = []
    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Only PDF files are allowed: {f.filename}")
        data = await f.read()
        try:
            doc = await ingest_uploaded_pdf(
                db=db,
                settings=settings,
                embedder=request.app.state.embedder,
                vector_store=request.app.state.vector_store,
                user_id=current_user.id,
                filename=f.filename,
                data=data,
            )
            results.append(DocumentOut.model_validate(doc))
        except PDFValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return results


@router.get("", response_model=list[DocumentOut])
def list_documents(
    q: str | None = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    stmt = select(Document).where(Document.user_id == current_user.id).order_by(Document.uploaded_at.desc())
    docs = db.scalars(stmt).all()
    if q:
        ql = q.lower().strip()
        docs = [d for d in docs if ql in (d.filename or "").lower() or ql in (d.title or "").lower()]
    return [DocumentOut.model_validate(d) for d in docs]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.scalar(select(Document).where(Document.id == document_id, Document.user_id == current_user.id))
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return DocumentOut.model_validate(doc)


@router.get("/{document_id}/file")
def download_document_file(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.scalar(select(Document).where(Document.id == document_id, Document.user_id == current_user.id))
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    path = Path(doc.storage_path)
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored PDF file missing")
    return FileResponse(path, media_type="application/pdf", filename=doc.filename)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: uuid.UUID,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.scalar(select(Document).where(Document.id == document_id, Document.user_id == current_user.id))
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    request.app.state.vector_store.delete_where(
        {"$and": [{"scope": "user_document"}, {"user_id": str(current_user.id)}, {"document_id": str(doc.id)}]}
    )
    path = Path(doc.storage_path)
    if path.is_file():
        try:
            path.unlink()
        except OSError:
            pass
    db.delete(doc)
    db.commit()
