import asyncio
import json
import uuid
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.rate_limit import client_ip
from app.models import (
    AgentExecution,
    Citation,
    Document,
    ResearchPaper,
    ResearchResult,
    ResearchSession,
    SessionPaper,
    User,
)
from app.schemas import (
    AgentExecutionOut,
    AnalyticsOut,
    CitationOut,
    PaperOut,
    ResearchHistoryItem,
    ResearchQueryRequest,
    ResearchResultOut,
    ResearchSessionOut,
)
from app.services.report_generator import build_pdf_report

router = APIRouter(prefix="/api/research", tags=["research"])


def _serialize_papers(db: Session, session_id: uuid.UUID) -> list[PaperOut]:
    rows = db.execute(
        select(SessionPaper, ResearchPaper)
        .join(ResearchPaper, SessionPaper.paper_id == ResearchPaper.id)
        .where(SessionPaper.session_id == session_id)
        .order_by(SessionPaper.relevance_score.desc())
    ).all()
    out: list[PaperOut] = []
    for link, paper in rows:
        extra = paper.extra or {}
        out.append(
            PaperOut(
                id=paper.id,
                title=paper.title,
                authors=paper.authors or [],
                abstract=paper.abstract,
                publication_year=paper.publication_year,
                source=paper.source,
                external_id=paper.external_id,
                paper_url=paper.paper_url,
                pdf_url=paper.pdf_url,
                doi=paper.doi,
                relevance_score=link.relevance_score,
                content_level=link.content_level,
                analyzed=link.analyzed,
                citation_count=extra.get("citation_count"),
                venue=extra.get("venue"),
            )
        )
    return out


def _serialize_session(db: Session, sess: ResearchSession) -> ResearchSessionOut:
    res_out = None
    if sess.result:
        cits = [CitationOut.model_validate(c) for c in sess.result.citations]
        res_out = ResearchResultOut(
            id=sess.result.id,
            executive_summary=sess.result.executive_summary,
            final_answer=sess.result.final_answer,
            structured_findings=sess.result.structured_findings or {},
            verification_status=sess.result.verification_status,
            processing_seconds=sess.result.processing_seconds,
            citations=cits,
        )
    return ResearchSessionOut(
        id=sess.id,
        query=sess.query,
        research_mode=sess.research_mode,
        status=sess.status,
        document_ids=[uuid.UUID(str(d)) for d in (sess.document_ids or [])],
        error_message=sess.error_message,
        created_at=sess.created_at,
        completed_at=sess.completed_at,
        result=res_out,
        papers=_serialize_papers(db, sess.id),
        executions=[AgentExecutionOut.model_validate(e) for e in sess.executions],
    )


@router.post("/query", response_model=ResearchSessionOut, status_code=status.HTTP_201_CREATED)
async def start_research(
    payload: ResearchQueryRequest,
    request: Request,
    sync: bool = Query(default=False),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    request.app.state.api_limiter.check(f"research:{current_user.id}:{client_ip(request)}")

    if payload.research_mode in ("documents", "combined") and not payload.document_ids:
        if payload.research_mode == "documents":
            raise HTTPException(status_code=400, detail="Select at least one uploaded document for document-based research.")

    if payload.document_ids:
        owned = db.scalars(
            select(Document.id).where(
                Document.id.in_(payload.document_ids),
                Document.user_id == current_user.id,
            )
        ).all()
        if len(owned) != len(set(payload.document_ids)):
            raise HTTPException(status_code=403, detail="One or more selected documents do not belong to you.")

    sess = ResearchSession(
        user_id=current_user.id,
        query=payload.query.strip(),
        research_mode=payload.research_mode,
        status="pending",
        document_ids=[str(d) for d in payload.document_ids],
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)

    bus: dict[str, list[asyncio.Queue]] = request.app.state.event_bus

    async def emit(ev: dict):
        for q in list(bus.get(str(sess.id), [])):
            await q.put(ev)

    orchestrator = request.app.state.orchestrator
    if sync:
        await orchestrator.execute_session(sess.id, emit=emit)
        db.expire_all()
        sess = db.get(ResearchSession, sess.id)
    else:
        task = asyncio.create_task(orchestrator.execute_session(sess.id, emit=emit))
        request.app.state.background_tasks.add(task)
        task.add_done_callback(request.app.state.background_tasks.discard)

    return _serialize_session(db, sess)


@router.post("/{research_id}/resume", response_model=ResearchSessionOut)
async def resume_research(
    research_id: uuid.UUID,
    request: Request,
    sync: bool = Query(default=False),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == research_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research session not found")
    if sess.status == "completed":
        return _serialize_session(db, sess)

    bus: dict[str, list[asyncio.Queue]] = request.app.state.event_bus

    async def emit(ev: dict):
        for q in list(bus.get(str(sess.id), [])):
            await q.put(ev)

    orchestrator = request.app.state.orchestrator
    if sync:
        await orchestrator.execute_session(sess.id, emit=emit, resume=True)
        db.expire_all()
        sess = db.get(ResearchSession, sess.id)
    else:
        task = asyncio.create_task(orchestrator.execute_session(sess.id, emit=emit, resume=True))
        request.app.state.background_tasks.add(task)
        task.add_done_callback(request.app.state.background_tasks.discard)

    return _serialize_session(db, sess)


@router.get("/history", response_model=list[ResearchHistoryItem])
def get_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sessions = db.scalars(
        select(ResearchSession)
        .where(ResearchSession.user_id == current_user.id)
        .order_by(ResearchSession.created_at.desc())
        .limit(50)
    ).all()
    items: list[ResearchHistoryItem] = []
    for s in sessions:
        pcount = len(s.paper_links)
        ccount = len(s.result.citations) if s.result else 0
        items.append(
            ResearchHistoryItem(
                id=s.id,
                query=s.query,
                research_mode=s.research_mode,
                status=s.status,
                created_at=s.created_at,
                completed_at=s.completed_at,
                paper_count=pcount,
                citation_count=ccount,
                verification_status=s.result.verification_status if s.result else None,
            )
        )
    return items


@router.get("/analytics", response_model=AnalyticsOut)
def get_analytics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sessions = db.scalars(select(ResearchSession).where(ResearchSession.user_id == current_user.id)).all()
    docs = db.scalars(select(Document).where(Document.user_id == current_user.id)).all()
    sids = [s.id for s in sessions]

    total_papers = 0
    analyzed_papers = 0
    sources_breakdown: dict[str, int] = defaultdict(int)
    if sids:
        rows = db.execute(
            select(SessionPaper, ResearchPaper)
            .join(ResearchPaper, SessionPaper.paper_id == ResearchPaper.id)
            .where(SessionPaper.session_id.in_(sids))
        ).all()
        total_papers = len(rows)
        for link, paper in rows:
            if link.analyzed:
                analyzed_papers += 1
            sources_breakdown[paper.source] += 1

    proc_times = [s.result.processing_seconds for s in sessions if s.result and s.result.processing_seconds > 0]
    avg_sec = round(sum(proc_times) / len(proc_times), 2) if proc_times else 0.0

    agent_agg: dict[str, dict] = {}
    if sids:
        execs = db.scalars(select(AgentExecution).where(AgentExecution.research_session_id.in_(sids))).all()
        for ex in execs:
            entry = agent_agg.setdefault(
                ex.agent_name,
                {"agent": ex.agent_name, "runs": 0, "completed": 0, "failed": 0, "total_time": 0.0},
            )
            entry["runs"] += 1
            if ex.execution_status == "completed":
                entry["completed"] += 1
            elif ex.execution_status == "failed":
                entry["failed"] += 1
            entry["total_time"] += ex.execution_time or 0.0

    agent_stats = [
        {
            "agent": v["agent"],
            "runs": v["runs"],
            "completed": v["completed"],
            "failed": v["failed"],
            "avg_time": round(v["total_time"] / v["runs"], 2) if v["runs"] else 0.0,
        }
        for v in agent_agg.values()
    ]

    return AnalyticsOut(
        total_sessions=len(sessions),
        completed_sessions=sum(1 for s in sessions if s.status == "completed"),
        total_documents=len(docs),
        ready_documents=sum(1 for d in docs if d.processing_status == "ready"),
        total_papers_retrieved=total_papers,
        total_papers_analyzed=analyzed_papers,
        avg_processing_seconds=avg_sec,
        sources_breakdown=dict(sources_breakdown),
        agent_stats=agent_stats,
    )


@router.get("/{research_id}", response_model=ResearchSessionOut)
def get_research(
    research_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == research_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research session not found")
    return _serialize_session(db, sess)


@router.get("/{research_id}/sources", response_model=list[PaperOut])
def get_research_sources(
    research_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == research_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research session not found")
    return _serialize_papers(db, sess.id)


@router.get("/{research_id}/report")
def get_research_report(
    research_id: uuid.UUID,
    format: str = Query(default="markdown", pattern="^(pdf|markdown|json)$"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == research_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess or not sess.result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research report not available")

    if format == "json":
        return _serialize_session(db, sess)
    if format == "markdown":
        return Response(
            content=sess.result.report_markdown,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="omniagent-report-{sess.id}.md"'},
        )
    pdf_bytes = build_pdf_report(sess.result.report_markdown, title=f"OmniAgent - {sess.query[:60]}")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="omniagent-report-{sess.id}.pdf"'},
    )


@router.get("/{research_id}/events")
async def stream_events(
    research_id: uuid.UUID,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sess = db.scalar(
        select(ResearchSession).where(
            ResearchSession.id == research_id,
            ResearchSession.user_id == current_user.id,
        )
    )
    if not sess:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research session not found")

    queue: asyncio.Queue = asyncio.Queue()
    bus: dict[str, list[asyncio.Queue]] = request.app.state.event_bus
    bus[str(research_id)].append(queue)

    async def event_gen():
        try:
            # Replay current DB state first
            with request.app.state.session_factory() as sdb:
                cur = sdb.get(ResearchSession, research_id)
                if cur:
                    for ex in cur.executions:
                        ev_t = (
                            "agent_completed"
                            if ex.execution_status == "completed"
                            else "agent_quota_exhausted"
                            if ex.execution_status == "quota_exhausted"
                            else "agent_failed"
                        )
                        payload = {
                            "type": ev_t,
                            "agent": ex.agent_name,
                            "elapsed": ex.execution_time,
                            "error": ex.error_message,
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                    if cur.status in ("completed", "failed", "quota_exhausted"):
                        yield f"data: {json.dumps({'type': 'session_' + cur.status, 'error': cur.error_message})}\n\n"
                        return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                    if ev.get("type") in ("session_completed", "session_failed", "session_quota_exhausted"):
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            if queue in bus[str(research_id)]:
                bus[str(research_id)].remove(queue)

    return StreamingResponse(event_gen(), media_type="text/event-stream")
