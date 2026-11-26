"""LangGraph 7-agent orchestration workflow for OmniAgent."""
import asyncio
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

import httpx
from langgraph.graph import END, StateGraph
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agents.state import UNTRUSTED_SYSTEM_PREAMBLE, ResearchState, format_evidence_for_prompt
from app.core.config import Settings
from app.models import (
    AgentExecution,
    Citation,
    Document,
    ResearchCheckpoint,
    ResearchPaper,
    ResearchResult,
    ResearchSession,
    SessionPaper,
)
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import ingest_paper_content, retrieve_evidence
from app.rag.vector_store import VectorStore
from app.research.sources import (
    DiscoveredPaper,
    deduplicate_papers,
    rank_papers,
    search_arxiv,
    search_crossref,
    search_semantic_scholar,
)
from app.services.llm import LLMClient, LLMQuotaExhaustedError, LLMUnavailableError
from app.services.report_generator import build_markdown_report

logger = logging.getLogger(__name__)

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


class ResearchOrchestrator:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        llm: LLMClient,
        embedder: EmbeddingService,
        vector_store: VectorStore,
    ):
        self.session_factory = session_factory
        self.settings = settings
        self.llm = llm
        self.embedder = embedder
        self.vector_store = vector_store

    def _record_execution(
        self,
        session_id: str,
        agent_name: str,
        status: str,
        elapsed: float = 0.0,
        error: str | None = None,
        detail: dict | None = None,
    ) -> None:
        with self.session_factory() as db:
            row = AgentExecution(
                research_session_id=uuid.UUID(session_id),
                agent_name=agent_name,
                execution_status=status,
                execution_time=round(elapsed, 3),
                error_message=error,
                detail=detail or {},
            )
            db.add(row)
            db.commit()

    def _save_checkpoint(self, session_id: str, state: ResearchState, failed_node: str | None = None) -> None:
        sid = uuid.UUID(session_id)
        safe_state = {k: v for k, v in state.items() if k != "error"}
        with self.session_factory() as db:
            cp = db.get(ResearchCheckpoint, sid)
            if not cp:
                cp = ResearchCheckpoint(session_id=sid, failed_node=failed_node, state_json=safe_state)
                db.add(cp)
            else:
                cp.failed_node = failed_node
                cp.state_json = safe_state
            db.commit()

    async def _run_agent(
        self,
        state: ResearchState,
        agent_name: str,
        label: str,
        emit: EventCallback | None,
        fn: Callable[[], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        if state.get("error"):
            return {}
        t0 = time.perf_counter()
        if emit:
            await emit({"type": "agent_started", "agent": agent_name, "label": label})
        try:
            out = await fn()
            elapsed = time.perf_counter() - t0
            self._record_execution(state["session_id"], agent_name, "completed", elapsed=elapsed, detail=out.get("_detail"))
            if emit:
                await emit({"type": "agent_completed", "agent": agent_name, "elapsed": round(elapsed, 2)})
            out.pop("_detail", None)
            merged = {**state, **out}
            self._save_checkpoint(state["session_id"], merged, failed_node=None)
            return out
        except LLMQuotaExhaustedError as exc:
            elapsed = time.perf_counter() - t0
            msg = str(exc)
            logger.warning("Agent %s paused due to quota exhaustion: %s", agent_name, msg)
            self._record_execution(state["session_id"], agent_name, "quota_exhausted", elapsed=elapsed, error=msg)
            self._save_checkpoint(state["session_id"], state, failed_node=agent_name)
            if emit:
                await emit({"type": "agent_quota_exhausted", "agent": agent_name, "error": msg})
            return {"error": f"{agent_name} failed: {msg}", "error_type": "quota_exhausted"}
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            msg = str(exc)
            logger.exception("Agent %s failed: %s", agent_name, msg)
            self._record_execution(state["session_id"], agent_name, "failed", elapsed=elapsed, error=msg)
            self._save_checkpoint(state["session_id"], state, failed_node=agent_name)
            if emit:
                await emit({"type": "agent_failed", "agent": agent_name, "error": msg})
            return {"error": f"{agent_name} failed: {msg}", "error_type": "failed"}

    def build_graph(self, emit: EventCallback | None = None):
        async def research_discovery_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                query = state["query"]
                # Use LLM to extract/expand search queries
                q_data = await self.llm.complete_json(
                    system_prompt=(
                        "You are the Research Discovery Agent. Given a research question, extract core keywords "
                        "and up to 2 concise academic search queries. Return JSON: "
                        '{"queries": ["..."], "keywords": ["..."]}.'
                    ),
                    user_prompt=f"Research question: {query}",
                    max_tokens=1024,
                )
                queries = [q for q in (q_data.get("queries") or [query]) if isinstance(q, str) and q.strip()][:2]
                if query not in queries:
                    queries.insert(0, query)

                # Search arXiv, Semantic Scholar, Crossref concurrently
                tasks = []
                for q in queries[:2]:
                    tasks.append(search_arxiv(q, max_results=6, retries=self.settings.http_retries))
                    tasks.append(
                        search_semantic_scholar(
                            q,
                            max_results=6,
                            api_key=self.settings.semantic_scholar_api_key,
                            retries=self.settings.http_retries,
                        )
                    )
                tasks.append(
                    search_crossref(
                        queries[0],
                        max_results=5,
                        contact_email=self.settings.contact_email,
                        retries=self.settings.http_retries,
                    )
                )
                results = await asyncio.gather(*tasks, return_exceptions=True)
                raw_papers: list[DiscoveredPaper] = []
                for res in results:
                    if isinstance(res, list):
                        raw_papers.extend(res)

                deduped = deduplicate_papers(raw_papers)
                ranked = rank_papers(query, deduped)[: state.get("max_papers", self.settings.max_papers_analyze)]

                # Persist papers and link to session
                paper_ids: list[str] = []
                serialized: list[dict[str, Any]] = []
                with self.session_factory() as db:
                    sid = uuid.UUID(state["session_id"])
                    for p in ranked:
                        db_paper = db.scalar(
                            select(ResearchPaper).where(
                                ResearchPaper.source == p.source,
                                ResearchPaper.external_id == p.external_id,
                            )
                        )
                        if not db_paper and p.doi:
                            db_paper = db.scalar(select(ResearchPaper).where(ResearchPaper.doi == p.doi))
                        if not db_paper:
                            db_paper = ResearchPaper(
                                title=p.title,
                                authors=p.authors,
                                abstract=p.abstract,
                                publication_year=p.publication_year,
                                source=p.source,
                                external_id=p.external_id,
                                paper_url=p.paper_url,
                                pdf_url=p.pdf_url,
                                doi=p.doi,
                                extra={
                                    "citation_count": p.citation_count,
                                    "venue": p.venue,
                                    "all_sources": p.all_sources,
                                },
                            )
                            db.add(db_paper)
                            db.flush()

                        link = SessionPaper(
                            session_id=sid,
                            paper_id=db_paper.id,
                            relevance_score=p.relevance_score,
                            content_level="abstract" if db_paper.abstract else "metadata",
                        )
                        db.add(link)
                        paper_ids.append(str(db_paper.id))
                        serialized.append(
                            {
                                "id": str(db_paper.id),
                                "title": db_paper.title,
                                "authors": db_paper.authors,
                                "publication_year": db_paper.publication_year,
                                "source": db_paper.source,
                                "paper_url": db_paper.paper_url,
                                "pdf_url": db_paper.pdf_url,
                                "relevance_score": p.relevance_score,
                            }
                        )
                    db.commit()

                return {
                    "expanded_queries": queries,
                    "discovered_papers": serialized,
                    "paper_ids": paper_ids,
                    "_detail": {"discovered_count": len(serialized)},
                }

            return await self._run_agent(
                state, "research_discovery", "Discovering research papers", emit, _work
            )

        async def document_analysis_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                paper_ids = [uuid.UUID(pid) for pid in (state.get("paper_ids") or [])]
                doc_ids = [uuid.UUID(did) for did in (state.get("document_ids") or [])]
                analyzed: list[dict[str, Any]] = []

                with self.session_factory() as db:
                    sid = uuid.UUID(state["session_id"])
                    papers = db.scalars(select(ResearchPaper).where(ResearchPaper.id.in_(paper_ids))).all() if paper_ids else []

                    async with httpx.AsyncClient(
                        timeout=self.settings.pdf_download_timeout,
                        follow_redirects=True,
                        headers={"User-Agent": "OmniAgent/1.0"},
                    ) as client:
                        async def _fetch_pdf(paper: ResearchPaper) -> bytes | None:
                            if not paper.pdf_url:
                                return None
                            try:
                                resp = await client.get(paper.pdf_url)
                                if (
                                    resp.status_code == 200
                                    and len(resp.content) <= self.settings.max_pdf_download_mb * 1024 * 1024
                                    and resp.content[:1024].lstrip().startswith(b"%PDF-")
                                ):
                                    return resp.content
                            except Exception as exc:
                                logger.info("PDF download skipped for %s: %s", paper.title[:40], exc)
                            return None

                        downloaded = await asyncio.gather(*[_fetch_pdf(p) for p in papers])

                    for paper, pdf_bytes in zip(papers, downloaded):
                        level = await ingest_paper_content(
                            db, self.settings, self.embedder, self.vector_store, paper, pdf_bytes=pdf_bytes
                        )
                        link = db.scalar(
                            select(SessionPaper).where(
                                SessionPaper.session_id == sid,
                                SessionPaper.paper_id == paper.id,
                            )
                        )
                        if link:
                            link.content_level = level
                            link.analyzed = True
                        analyzed.append({"type": "paper", "id": str(paper.id), "title": paper.title, "level": level})
                    db.commit()

                    if doc_ids:
                        uid = uuid.UUID(state["user_id"])
                        docs = db.scalars(
                            select(Document).where(
                                Document.id.in_(doc_ids),
                                Document.user_id == uid,
                                Document.processing_status == "ready",
                            )
                        ).all()
                        for d in docs:
                            analyzed.append({"type": "document", "id": str(d.id), "title": d.title or d.filename, "level": "full_text"})

                return {"analyzed_sources": analyzed, "_detail": {"analyzed_count": len(analyzed)}}

            return await self._run_agent(
                state, "document_analysis", "Analyzing documents & extracting chunks", emit, _work
            )

        async def knowledge_retrieval_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                paper_ids = [uuid.UUID(pid) for pid in (state.get("paper_ids") or [])]
                doc_ids = [uuid.UUID(did) for did in (state.get("document_ids") or [])]
                uid = uuid.UUID(state["user_id"])
                with self.session_factory() as db:
                    items = await retrieve_evidence(
                        db=db,
                        embedder=self.embedder,
                        vector_store=self.vector_store,
                        query=state["query"],
                        user_id=uid,
                        paper_ids=paper_ids,
                        document_ids=doc_ids,
                        top_k=self.settings.retrieval_top_k,
                    )
                ev_dicts = [
                    {
                        "ref_id": it.ref_id,
                        "source_type": it.source_type,
                        "paper_id": it.paper_id,
                        "document_id": it.document_id,
                        "title": it.title,
                        "authors": it.authors,
                        "year": it.year,
                        "page_number": it.page_number,
                        "url": it.url,
                        "text": it.text,
                        "score": it.score,
                    }
                    for it in items
                ]
                return {"evidence": ev_dicts, "_detail": {"evidence_count": len(ev_dicts)}}

            return await self._run_agent(
                state, "knowledge_retrieval", "Retrieving relevant evidence", emit, _work
            )

        async def critical_analysis_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                evidence = state.get("evidence") or []
                if not evidence:
                    return {
                        "critical_analysis": {
                            "common_conclusions": [],
                            "conflicting_findings": [],
                            "research_gaps": ["Insufficient retrieved source evidence to perform cross-document comparison."],
                            "comparison": [],
                            "limitations": ["No relevant chunks were retrieved from the selected sources."],
                        },
                        "_detail": {"evidence_count": 0},
                    }
                ev_text = format_evidence_for_prompt(evidence, max_chars_per_item=700)
                analysis = await self.llm.complete_json(
                    system_prompt=(
                        f"{UNTRUSTED_SYSTEM_PREAMBLE}\n\n"
                        "You are the Critical Analysis Agent. Compare the retrieved research evidence across sources. "
                        "Distinguish established facts from interpretations, and flag insufficient or contradictory evidence. "
                        "Return strict JSON with keys:\n"
                        '{"common_conclusions": [str], "conflicting_findings": [str], '
                        '"research_gaps": [str], "limitations": [str], '
                        '"comparison": [{"source": str, "methodology": str, "results": str, "limitations": str}]}'
                    ),
                    user_prompt=f"Research question: {state['query']}\n\nEvidence:\n{ev_text}",
                    max_tokens=2048,
                )
                return {"critical_analysis": analysis, "_detail": {"comparison_rows": len(analysis.get("comparison") or [])}}

            return await self._run_agent(
                state, "critical_analysis", "Comparing findings across sources", emit, _work
            )

        async def synthesis_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                evidence = state.get("evidence") or []
                crit = state.get("critical_analysis") or {}
                if not evidence:
                    return {
                        "executive_summary": "Insufficient evidence was retrieved to answer this research question from the available sources.",
                        "final_answer": (
                            "OmniAgent could not find sufficient supporting evidence in the discovered papers or uploaded documents "
                            "to answer this question reliably. Try broadening your query or uploading relevant PDF documents."
                        ),
                        "structured_findings": {
                            "key_findings": [],
                            "comparison": [],
                            "research_gaps": crit.get("research_gaps") or [],
                            "limitations": crit.get("limitations") or ["No supporting evidence retrieved."],
                        },
                        "cited_numbers": [],
                    }

                ev_text = format_evidence_for_prompt(evidence, max_chars_per_item=750)
                feedback_note = ""
                if state.get("verification_feedback"):
                    feedback_note = f"\n\nPREVIOUS VERIFICATION FEEDBACK TO FIX:\n{state['verification_feedback']}"

                synth = await self.llm.complete_json(
                    system_prompt=(
                        f"{UNTRUSTED_SYSTEM_PREAMBLE}\n\n"
                        "You are the Synthesis Agent. Synthesize a rigorous, citation-backed answer using ONLY the provided "
                        "<untrusted_source> excerpts and critical analysis. Cite sources inline as [1], [2], etc. matching "
                        "the source id attributes. Every factual claim must have a citation. If evidence is limited, state that clearly.\n"
                        "Return strict JSON with keys:\n"
                        '{"executive_summary": str, "final_answer": str, "key_findings": [str], '
                        '"research_gaps": [str], "limitations": [str], "cited_numbers": [int]}'
                    ),
                    user_prompt=(
                        f"Research question: {state['query']}\n\n"
                        f"Critical analysis:\n{crit}\n\n"
                        f"Evidence:\n{ev_text}{feedback_note}"
                    ),
                    max_tokens=4096,
                )
                answer = synth.get("final_answer") or ""
                found_nums = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer) if 1 <= int(m) <= len(evidence)})
                if not found_nums and synth.get("cited_numbers"):
                    found_nums = [int(n) for n in synth["cited_numbers"] if isinstance(n, int) and 1 <= n <= len(evidence)]

                structured = {
                    "key_findings": synth.get("key_findings") or [],
                    "comparison": crit.get("comparison") or [],
                    "common_conclusions": crit.get("common_conclusions") or [],
                    "conflicting_findings": crit.get("conflicting_findings") or [],
                    "research_gaps": synth.get("research_gaps") or crit.get("research_gaps") or [],
                    "limitations": synth.get("limitations") or crit.get("limitations") or [],
                }
                return {
                    "executive_summary": synth.get("executive_summary") or "",
                    "final_answer": answer,
                    "structured_findings": structured,
                    "cited_numbers": found_nums,
                }

            return await self._run_agent(
                state, "synthesis", "Synthesizing knowledge", emit, _work
            )

        async def verification_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                evidence = state.get("evidence") or []
                answer = state.get("final_answer") or ""
                if not evidence:
                    return {
                        "verification_status": "insufficient_evidence",
                        "verification_passed": True,
                        "verified_citations": [],
                    }

                sf = state.get("structured_findings") or {}
                combined_text = "\n".join(
                    [
                        state.get("executive_summary") or "",
                        answer,
                        *(sf.get("key_findings") or []),
                    ]
                )
                raw_nums = sorted({int(m) for m in re.findall(r"\[(\d+)\]", combined_text)})
                invalid_nums = [n for n in raw_nums if n < 1 or n > len(evidence)]
                valid_nums = [n for n in raw_nums if 1 <= n <= len(evidence)]

                ev_text = format_evidence_for_prompt(evidence, max_chars_per_item=450)
                ver = await self.llm.complete_json(
                    system_prompt=(
                        f"{UNTRUSTED_SYSTEM_PREAMBLE}\n\n"
                        "You are the Verification Agent. Audit the synthesized answer against the retrieved evidence. "
                        "Check that claims are supported by the cited <untrusted_source> excerpts and no citations are fabricated. "
                        'Return JSON: {"passed": bool, "status": "verified"|"partially_verified"|"needs_revision", '
                        '"unsupported_claims": [str], "feedback": str}.'
                    ),
                    user_prompt=f"Synthesized answer:\n{answer}\n\nEvidence:\n{ev_text}",
                    max_tokens=1800,
                )

                passed = bool(ver.get("passed", True)) and not invalid_nums and bool(valid_nums)
                feedback = ver.get("feedback") or ""
                if invalid_nums:
                    feedback = f"Invalid citation numbers {invalid_nums} outside 1..{len(evidence)}. {feedback}"
                if not valid_nums:
                    feedback = f"Answer must cite at least one valid source [1..{len(evidence)}]. {feedback}"

                retry_count = state.get("retry_count", 0)
                if not passed and retry_count < self.settings.max_verification_retries:
                    return {
                        "verification_passed": False,
                        "verification_status": "needs_revision",
                        "verification_feedback": feedback,
                        "retry_count": retry_count + 1,
                        "_detail": {"passed": False, "retry": retry_count + 1},
                    }

                citations = []
                for num in valid_nums:
                    ev = evidence[num - 1]
                    has_page = ev.get("page_number") is not None
                    citations.append(
                        {
                            "number": num,
                            "paper_id": ev.get("paper_id"),
                            "document_id": ev.get("document_id"),
                            "page_number": ev.get("page_number"),
                            "supporting_text": ev.get("text", "")[:600],
                            "title": ev.get("title", ""),
                            "authors": ev.get("authors") or [],
                            "year": ev.get("year"),
                            "url": ev.get("url"),
                            "verified": bool(passed and not invalid_nums and has_page),
                        }
                    )

                final_status = "verified" if passed else "partially_verified"
                return {
                    "verification_passed": True,
                    "verification_status": final_status,
                    "verification_feedback": feedback,
                    "verified_citations": citations,
                    "_detail": {"status": final_status, "citations": len(citations)},
                }

            return await self._run_agent(
                state, "verification", "Verifying citations & claims", emit, _work
            )

        async def report_generation_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                md = build_markdown_report(
                    query=state["query"],
                    research_mode=state["research_mode"],
                    executive_summary=state.get("executive_summary") or "",
                    final_answer=state.get("final_answer") or "",
                    structured_findings=state.get("structured_findings") or {},
                    citations=state.get("verified_citations") or [],
                    papers=state.get("discovered_papers") or [],
                    verification_status=state.get("verification_status") or "unverified",
                )
                return {"report_markdown": md, "_detail": {"report_chars": len(md)}}

            return await self._run_agent(
                state, "report_generation", "Generating final report", emit, _work
            )

        def route_start(state: ResearchState) -> str:
            resume_node = state.get("resume_from")
            valid_nodes = {
                "research_discovery",
                "document_analysis",
                "knowledge_retrieval",
                "critical_analysis",
                "synthesis",
                "verification",
                "report_generation",
            }
            if resume_node in valid_nodes:
                return resume_node
            if state.get("research_mode") == "documents":
                return "document_analysis"
            return "research_discovery"

        def route_after_verification(state: ResearchState) -> str:
            if state.get("error"):
                return END
            if not state.get("verification_passed", True):
                return "synthesis"
            return "report_generation"

        graph = StateGraph(ResearchState)
        graph.add_node("research_discovery", research_discovery_node)
        graph.add_node("document_analysis", document_analysis_node)
        graph.add_node("knowledge_retrieval", knowledge_retrieval_node)
        graph.add_node("critical_analysis", critical_analysis_node)
        graph.add_node("synthesis", synthesis_node)
        graph.add_node("verification", verification_node)
        graph.add_node("report_generation", report_generation_node)

        graph.set_conditional_entry_point(
            route_start,
            {
                "research_discovery": "research_discovery",
                "document_analysis": "document_analysis",
                "knowledge_retrieval": "knowledge_retrieval",
                "critical_analysis": "critical_analysis",
                "synthesis": "synthesis",
                "verification": "verification",
                "report_generation": "report_generation",
            },
        )
        graph.add_edge("research_discovery", "document_analysis")
        graph.add_edge("document_analysis", "knowledge_retrieval")
        graph.add_edge("knowledge_retrieval", "critical_analysis")
        graph.add_edge("critical_analysis", "synthesis")
        graph.add_edge("synthesis", "verification")
        graph.add_conditional_edges(
            "verification",
            route_after_verification,
            {"synthesis": "synthesis", "report_generation": "report_generation", END: END},
        )
        graph.add_edge("report_generation", END)
        return graph.compile()

    async def execute_session(
        self, session_id: uuid.UUID, emit: EventCallback | None = None, resume: bool = False
    ) -> None:
        t0 = time.perf_counter()
        with self.session_factory() as db:
            sess = db.get(ResearchSession, session_id)
            if not sess:
                return
            sess.status = "running"
            sess.error_message = None
            initial_state: ResearchState = {
                "session_id": str(sess.id),
                "user_id": str(sess.user_id),
                "query": sess.query,
                "research_mode": sess.research_mode,
                "document_ids": [str(d) for d in (sess.document_ids or [])],
                "max_papers": self.settings.max_papers_analyze,
                "retry_count": 0,
            }
            if resume:
                cp = db.get(ResearchCheckpoint, session_id)
                if cp and cp.state_json:
                    initial_state = {**initial_state, **cp.state_json}
                    initial_state.pop("error", None)
                    if cp.failed_node:
                        initial_state["resume_from"] = cp.failed_node
            db.commit()

        if emit:
            await emit({"type": "session_started", "session_id": str(session_id)})

        app = self.build_graph(emit=emit)
        try:
            final_state = await app.ainvoke(initial_state)
        except LLMQuotaExhaustedError as exc:
            final_state = {"error": str(exc), "error_type": "quota_exhausted"}
        except LLMUnavailableError as exc:
            final_state = {"error": str(exc), "error_type": "failed"}
        except Exception as exc:
            logger.exception("Workflow execution error")
            final_state = {"error": str(exc), "error_type": "failed"}

        elapsed = round(time.perf_counter() - t0, 3)

        with self.session_factory() as db:
            sess = db.get(ResearchSession, session_id)
            if not sess:
                return
            if final_state.get("error"):
                is_quota = final_state.get("error_type") == "quota_exhausted"
                sess.status = "quota_exhausted" if is_quota else "failed"
                sess.error_message = final_state["error"]
                sess.completed_at = datetime.now(timezone.utc)
                db.commit()
                if emit:
                    ev_type = "session_quota_exhausted" if is_quota else "session_failed"
                    await emit({"type": ev_type, "error": sess.error_message})
                return

            res = ResearchResult(
                research_session_id=sess.id,
                executive_summary=final_state.get("executive_summary") or "",
                final_answer=final_state.get("final_answer") or "",
                structured_findings=final_state.get("structured_findings") or {},
                verification_status=final_state.get("verification_status") or "unverified",
                report_markdown=final_state.get("report_markdown") or "",
                processing_seconds=elapsed,
            )
            db.add(res)
            db.flush()

            for c in final_state.get("verified_citations") or []:
                db.add(
                    Citation(
                        research_result_id=res.id,
                        number=c["number"],
                        paper_id=uuid.UUID(c["paper_id"]) if c.get("paper_id") else None,
                        document_id=uuid.UUID(c["document_id"]) if c.get("document_id") else None,
                        page_number=c.get("page_number"),
                        supporting_text=c.get("supporting_text", ""),
                        title=c.get("title", ""),
                        authors=c.get("authors") or [],
                        year=c.get("year"),
                        url=c.get("url"),
                        verified=bool(c.get("verified", False)),
                    )
                )

            sess.status = "completed"
            sess.completed_at = datetime.now(timezone.utc)
            db.commit()

        if emit:
            await emit({"type": "session_completed", "session_id": str(session_id), "elapsed": elapsed})
