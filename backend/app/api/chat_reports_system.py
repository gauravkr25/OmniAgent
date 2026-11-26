import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.state import UNTRUSTED_SYSTEM_PREAMBLE, format_evidence_for_prompt
from app.api.deps import get_current_user, get_db
from app.models import ChatMessage, ResearchSession, SessionPaper, User
from app.rag.retriever import retrieve_evidence
from app.schemas import ChatMessageOut, ChatMessageRequest, ReportGenerateRequest
from app.services.citation_integrity import strip_stale_citation_markers, verify_followup_answer
from app.services.llm import LLMUnavailableError
from app.services.report_generator import build_pdf_report

chat_router = APIRouter(prefix="/api/chat", tags=["chat"])
reports_router = APIRouter(prefix="/api/reports", tags=["reports"])
system_router = APIRouter(prefix="/api", tags=["system"])


@chat_router.post("/message", response_model=ChatMessageOut)
async def send_chat_message(
    payload: ChatMessageRequest,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == payload.session_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research session not found")

    user_msg = ChatMessage(session_id=sess.id, role="user", content=payload.message.strip())
    db.add(user_msg)
    db.commit()

    paper_ids = [
        link.paper_id
        for link in db.scalars(select(SessionPaper).where(SessionPaper.session_id == sess.id)).all()
    ]
    doc_ids = [uuid.UUID(str(d)) for d in (sess.document_ids or [])]

    evidence = await retrieve_evidence(
        db=db,
        embedder=request.app.state.embedder,
        vector_store=request.app.state.vector_store,
        query=payload.message,
        user_id=current_user.id,
        paper_ids=paper_ids,
        document_ids=doc_ids,
        top_k=8,
    )
    ev_dicts = [
        {
            "ref_id": e.ref_id,
            "paper_id": e.paper_id,
            "document_id": e.document_id,
            "title": e.title,
            "authors": e.authors,
            "year": e.year,
            "page_number": e.page_number,
            "text": e.text,
            "url": e.url,
            "doi": e.doi,
            "source": e.source,
            "external_id": e.external_id,
        }
        for e in evidence
    ]

    history_rows = db.scalars(
        select(ChatMessage).where(ChatMessage.session_id == sess.id).order_by(ChatMessage.created_at.desc()).limit(6)
    ).all()
    # Strip stale [n] markers from prior turns and executive summary so they never collide with current 1..N evidence
    history_text = "\n".join(
        f"{m.role}: {strip_stale_citation_markers(m.content)}" for m in reversed(history_rows)
    )
    prior_summary = strip_stale_citation_markers(sess.result.executive_summary if sess.result else "")

    try:
        raw_answer = await request.app.state.llm.complete(
            system_prompt=(
                f"{UNTRUSTED_SYSTEM_PREAMBLE}\n\n"
                "You are OmniAgent's Follow-up Research Assistant. Answer the user's follow-up question "
                "using ONLY the retrieved <untrusted_source> excerpts below (and prior context without reusing old citation numbers). "
                "CITATION RULES:\n"
                "- Cite sources inline as [1], [2], etc. matching ONLY the <untrusted_source id=\"...\"> numbers in THIS prompt.\n"
                "- NEVER state numerical metrics (e.g. MRR, Recall, percentages) unless they appear in the cited excerpt.\n"
                "- If the retrieved excerpts do not contain sufficient evidence, explicitly state that limitation."
            ),
            user_prompt=(
                f"Original query: {sess.query}\n"
                f"Prior summary (citations stripped): {prior_summary}\n\n"
                f"Recent conversation (citations stripped):\n{history_text}\n\n"
                f"Retrieved evidence:\n{format_evidence_for_prompt(ev_dicts)}\n\n"
                f"Follow-up question: {payload.message}"
            ),
            max_tokens=1400,
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    verified = await verify_followup_answer(
        llm=request.app.state.llm,
        question=payload.message,
        answer=raw_answer,
        evidence=ev_dicts,
    )

    assistant_msg = ChatMessage(
        session_id=sess.id,
        role="assistant",
        content=verified["answer"],
        meta={
            "verification_status": verified["verification_status"],
            "unsupported_claims": verified["unsupported_claims"],
            "sources": verified["citations"],
        },
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)
    return ChatMessageOut.model_validate(assistant_msg)


@chat_router.get("/{session_id}/history", response_model=list[ChatMessageOut])
def get_chat_history(
    session_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == session_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research session not found")
    msgs = db.scalars(
        select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at.asc())
    ).all()
    return [ChatMessageOut.model_validate(m) for m in msgs]


@reports_router.post("/generate")
def generate_report(
    payload: ReportGenerateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == payload.research_session_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess or not sess.result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Completed research session not found")
    return {
        "report_id": str(sess.id),
        "format": payload.format,
        "download_url": f"/api/reports/{sess.id}/download?format={payload.format}",
    }


@reports_router.get("/{report_id}/download")
def download_report(
    report_id: uuid.UUID,
    format: str = Query(default="pdf", pattern="^(pdf|markdown|json)$"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == report_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess or not sess.result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")

    if format == "markdown":
        return Response(
            content=sess.result.report_markdown,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="omniagent-report-{sess.id}.md"'},
        )
    if format == "json":
        from app.api.research import _serialize_session

        return _serialize_session(db, sess)
    pdf_bytes = build_pdf_report(sess.result.report_markdown, title=f"OmniAgent - {sess.query[:60]}")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="omniagent-report-{sess.id}.pdf"'},
    )


@system_router.get("/health")
def health(request: Request):
    s = request.app.state.settings
    llm = request.app.state.llm
    providers = llm.configured_providers() if hasattr(llm, "configured_providers") else []
    primary_model = providers[0]["model"] if providers else (s.llm_model if s.llm_configured else None)
    return {
        "status": "ok",
        "llm_configured": llm.is_configured if hasattr(llm, "is_configured") else s.llm_configured,
        "llm_model": primary_model,
        "configured_providers": providers,
        "embedding_provider": s.embedding_provider,
        "vector_backend": s.vector_backend,
    }


@system_router.get("/agents/status")
def agents_status(request: Request):
    s = request.app.state.settings
    llm = request.app.state.llm
    return {
        "llm_configured": llm.is_configured if hasattr(llm, "is_configured") else s.llm_configured,
        "configured_providers": llm.configured_providers() if hasattr(llm, "configured_providers") else [],
        "provider_stats": llm.get_stats() if hasattr(llm, "get_stats") else {},
        "agents": [
            {"name": "research_discovery", "label": "Research Discovery Agent", "status": "ready"},
            {"name": "document_analysis", "label": "Document Analysis Agent", "status": "ready"},
            {"name": "knowledge_retrieval", "label": "Knowledge Retrieval Agent", "status": "ready"},
            {"name": "critical_analysis", "label": "Critical Analysis Agent", "status": "ready"},
            {"name": "synthesis", "label": "Synthesis Agent", "status": "ready"},
            {"name": "verification", "label": "Verification Agent", "status": "ready"},
            {"name": "report_generation", "label": "Report Generation Agent", "status": "ready"},
        ],
    }
