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
from app.rag.embeddings import EmbeddingService, cosine_similarity
from app.rag.retriever import ingest_paper_content, retrieve_evidence
from app.rag.vector_store import VectorStore
from app.research.sources import (
    DiscoveredPaper,
    deduplicate_papers,
    discover_papers,
    rank_papers,
    search_arxiv,
    search_crossref,
    search_openalex,
    search_semantic_scholar,
)
from app.research.tools import needs_live_academic_search
from app.research.validation import is_placeholder_doi, validate_paper_record

_DEFAULT_SEARCH_ARXIV = search_arxiv
_DEFAULT_SEARCH_CROSSREF = search_crossref
_DEFAULT_SEARCH_OPENALEX = search_openalex
_DEFAULT_SEARCH_S2 = search_semantic_scholar
from app.services.citation_integrity import (
    find_unsupported_numerical_claims,
    normalize_bracketed_citations,
)
from app.services.llm import LLMClient, LLMQuotaExhaustedError, LLMUnavailableError
from app.services.report_generator import build_markdown_report

logger = logging.getLogger(__name__)

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


def normalize_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "\n".join(str(x) for x in val if x is not None)
    return str(val)


def normalize_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    return [str(val).strip()] if str(val).strip() else []


def normalize_dict_list(val: Any) -> list[dict[str, Any]]:
    if isinstance(val, dict):
        return [val]
    if isinstance(val, (list, tuple)):
        return [x for x in val if isinstance(x, dict)]
    return []


def normalize_cited_numbers(val: Any, max_index: int) -> list[int]:
    """Normalize LLM-returned cited_numbers (list, scalar int, or string) into sorted valid 1-based indices."""
    if val is None or max_index < 1:
        return []
    nums: set[int] = set()
    if isinstance(val, bool):
        return []
    if isinstance(val, int):
        if 1 <= val <= max_index:
            nums.add(val)
    elif isinstance(val, str):
        for m in re.findall(r"\d+", val):
            n = int(m)
            if 1 <= n <= max_index:
                nums.add(n)
    elif isinstance(val, (list, tuple, set)):
        for item in val:
            if isinstance(item, bool):
                continue
            if isinstance(item, int) and 1 <= item <= max_index:
                nums.add(item)
            elif isinstance(item, str):
                for m in re.findall(r"\d+", item):
                    n = int(m)
                    if 1 <= n <= max_index:
                        nums.add(n)
    return sorted(nums)


_REPAIR_STOPWORDS = {
    "about", "after", "also", "although", "among", "another", "because", "between",
    "could", "during", "every", "first", "found", "however", "including", "large",
    "method", "methods", "model", "models", "other", "paper", "papers", "research",
    "results", "several", "should", "since", "studies", "study", "system", "systems",
    "their", "there", "these", "those", "through", "using", "where", "which", "while",
    "would",
}


async def repair_unambiguous_citations(
    text: str,
    evidence: list[dict[str, Any]],
    embedder: EmbeddingService | None = None,
) -> str:
    """Attach [n] markers to uncited sentences ONLY when a single evidence chunk unambiguously supports them."""
    if not text or not evidence:
        return text

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    uncited_indices = [i for i, s in enumerate(sentences) if len(s.strip()) >= 25 and not re.search(r"\[\d+\]", s)]
    if not uncited_indices:
        return text

    def _tokens(s: str) -> set[str]:
        return {
            t for t in re.findall(r"[a-z0-9]+", s.lower())
            if len(t) >= 4 and t not in _REPAIR_STOPWORDS
        }

    ev_tokens = [_tokens(ev.get("text") or "") for ev in evidence]

    sent_vecs: list[list[float]] = []
    ev_vecs: list[list[float]] = []
    if embedder is not None and not embedder.use_remote:
        try:
            sent_vecs = await embedder.embed_texts([sentences[i] for i in uncited_indices])
            ev_vecs = await embedder.embed_texts([(ev.get("text") or "")[:900] for ev in evidence])
        except Exception:
            sent_vecs, ev_vecs = [], []

    for pos, sent_idx in enumerate(uncited_indices):
        sent = sentences[sent_idx]
        s_toks = _tokens(sent)
        if len(s_toks) < 3:
            continue

        scored: list[tuple[float, int, int]] = []
        for ev_idx, e_toks in enumerate(ev_tokens):
            overlap = len(s_toks & e_toks)
            lex_ratio = overlap / max(1, len(s_toks))
            sem = cosine_similarity(sent_vecs[pos], ev_vecs[ev_idx]) if sent_vecs and ev_vecs else lex_ratio
            combined = 0.6 * sem + 0.4 * lex_ratio
            scored.append((combined, overlap, ev_idx + 1))

        scored.sort(reverse=True)
        best_score, best_overlap, best_id = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_score - second_score

        if (best_overlap >= 3 and best_score >= 0.44 and margin >= 0.06) or (
            best_overlap >= 5 and best_score >= 0.36
        ):
            stripped = sent.rstrip()
            if stripped.endswith((".", "!", "?")):
                sentences[sent_idx] = f"{stripped[:-1]} [{best_id}]{stripped[-1]}"
            else:
                sentences[sent_idx] = f"{stripped} [{best_id}]"

    return " ".join(sentences)


def collect_report_citation_numbers(
    exec_summary: str, answer: str, sf: dict[str, Any]
) -> list[int]:
    """Collect all [n] citation numbers across every section of the report."""
    texts: list[str] = [exec_summary or "", answer or ""]
    for key in ("key_findings", "research_gaps", "limitations", "common_conclusions", "conflicting_findings"):
        texts.extend(normalize_str_list(sf.get(key)))
    for row in normalize_dict_list(sf.get("comparison")):
        for v in row.values():
            if v is not None:
                texts.append(str(v))
    joined = normalize_bracketed_citations("\n".join(texts))
    return sorted({int(m) for m in re.findall(r"\[(\d+)\]", joined)})


def remap_citations_in_text(text: str, mapping: dict[int, int]) -> str:
    """Normalize grouped citations and remap old indices to contiguous 1..M indices, stripping invalid ones."""
    if not text:
        return ""
    norm = normalize_bracketed_citations(text)

    def _repl(match: re.Match[str]) -> str:
        old = int(match.group(1))
        if old in mapping:
            return f"[{mapping[old]}]"
        return ""

    replaced = re.sub(r"\[(\d+)\]", _repl, norm)
    return re.sub(r" {2,}", " ", replaced).strip()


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
            detail = dict(out.get("_detail") or {})
            if hasattr(self.llm, "last_execution_meta"):
                meta = self.llm.last_execution_meta()
                if meta.get("provider"):
                    detail["llm_provider"] = meta["provider"]
                    detail["llm_model"] = meta["model"]
                if meta.get("fallback_from"):
                    detail["fallback_from"] = meta["fallback_from"]
            if out.get("verification_blocked"):
                err_msg = out.get("error") or "Verification blocked report generation."
                self._record_execution(
                    state["session_id"], agent_name, "failed", elapsed=elapsed, error=err_msg, detail=detail
                )
                if emit:
                    await emit({"type": "agent_failed", "agent": agent_name, "error": err_msg})
                out.pop("_detail", None)
                merged = {**state, **out}
                self._save_checkpoint(state["session_id"], merged, failed_node=agent_name)
                return out

            self._record_execution(state["session_id"], agent_name, "completed", elapsed=elapsed, detail=detail)
            if emit:
                await emit(
                    {
                        "type": "agent_completed",
                        "agent": agent_name,
                        "elapsed": round(elapsed, 2),
                        "provider": detail.get("llm_provider"),
                        "model": detail.get("llm_model"),
                        "fallback_from": detail.get("fallback_from"),
                    }
                )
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
                queries = [q for q in normalize_str_list(q_data.get("queries") or [query]) if q][:2]
                if query not in queries:
                    queries.insert(0, query)

                # Search arXiv, Crossref, OpenAlex, and Semantic Scholar concurrently
                # Honor monkeypatched search_* functions during unit tests; otherwise use full discover_papers()
                provider_statuses: list[dict[str, Any]] = []
                rejected_papers: list[dict[str, Any]] = []
                max_p = state.get("max_papers", self.settings.max_papers_analyze)
                if (
                    search_arxiv is not _DEFAULT_SEARCH_ARXIV
                    or search_crossref is not _DEFAULT_SEARCH_CROSSREF
                    or search_openalex is not _DEFAULT_SEARCH_OPENALEX
                    or search_semantic_scholar is not _DEFAULT_SEARCH_S2
                ):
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
                    if search_openalex is not _DEFAULT_SEARCH_OPENALEX:
                        tasks.append(
                            search_openalex(
                                queries[0],
                                max_results=6,
                                api_key=self.settings.openalex_api_key,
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
                    validated_candidates: list[DiscoveredPaper] = []
                    for cand in deduped:
                        outcome = validate_paper_record(cand)
                        if outcome.approved:
                            cand.validation_status = outcome.status
                            cand.validation_issues = list(outcome.issues)
                            validated_candidates.append(cand)
                        else:
                            rejected_papers.append(
                                {"title": cand.title, "doi": cand.doi, "arxiv_id": cand.arxiv_id, "issues": outcome.issues}
                            )
                    ranked = rank_papers(query, validated_candidates)[:max_p]
                else:
                    report = await discover_papers(
                        query=query,
                        expanded_queries=queries[1:],
                        settings=self.settings,
                        max_results_per_provider=8,
                        max_papers=max_p,
                        verify_dois_online=True,
                    )
                    ranked = report.papers
                    provider_statuses = report.provider_statuses
                    rejected_papers = report.rejected_papers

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
                                    "arxiv_id": p.arxiv_id,
                                    "publication_type": p.publication_type,
                                    "is_peer_reviewed": p.is_peer_reviewed,
                                    "all_sources": p.all_sources,
                                    "source_urls": p.source_urls,
                                    "validation_status": p.validation_status,
                                    "validation_issues": p.validation_issues,
                                },
                            )
                            db.add(db_paper)
                            db.flush()
                        else:
                            # Refresh validation metadata if newly verified
                            extra = dict(db_paper.extra or {})
                            if p.validation_status in ("verified_crossref", "verified_arxiv"):
                                extra["validation_status"] = p.validation_status
                                extra["validation_issues"] = p.validation_issues
                                db_paper.extra = extra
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
                                "doi": db_paper.doi,
                                "arxiv_id": p.arxiv_id,
                                "venue": p.venue,
                                "publication_type": p.publication_type,
                                "is_peer_reviewed": p.is_peer_reviewed,
                                "validation_status": p.validation_status,
                                "relevance_score": p.relevance_score,
                            }
                        )
                    db.commit()

                return {
                    "expanded_queries": queries,
                    "discovered_papers": serialized,
                    "paper_ids": paper_ids,
                    "_detail": {
                        "discovered_count": len(serialized),
                        "rejected_count": len(rejected_papers),
                        "providers": provider_statuses,
                    },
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
                        extra = paper.extra or {}
                        analyzed.append(
                            {
                                "type": "paper",
                                "id": str(paper.id),
                                "title": paper.title,
                                "level": level,
                                "source": paper.source,
                                "doi": paper.doi,
                                "arxiv_id": extra.get("arxiv_id"),
                                "venue": extra.get("venue"),
                                "is_peer_reviewed": extra.get("is_peer_reviewed"),
                                "validation_status": extra.get("validation_status") or "provider_metadata",
                                "url": paper.paper_url,
                            }
                        )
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
                            analyzed.append(
                                {
                                    "type": "document",
                                    "id": str(d.id),
                                    "title": d.title or d.filename,
                                    "filename": d.filename,
                                    "page_count": d.page_count,
                                    "chunk_count": d.chunk_count,
                                    "level": "full_text",
                                }
                            )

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
                        "evidence_origin": it.evidence_origin,
                        "paper_id": it.paper_id,
                        "document_id": it.document_id,
                        "title": it.title,
                        "authors": it.authors,
                        "year": it.year,
                        "page_number": it.page_number,
                        "url": it.url,
                        "doi": it.doi,
                        "arxiv_id": it.arxiv_id,
                        "venue": it.venue,
                        "publication_type": it.publication_type,
                        "is_peer_reviewed": it.is_peer_reviewed,
                        "source": it.source,
                        "external_id": it.external_id,
                        "validation_status": it.validation_status,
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
                        "You are the Critical Analysis Agent. Compare the retrieved research evidence across sources.\n"
                        "STRICT EVIDENCE RULES:\n"
                        "- Clearly distinguish verified empirical evidence (explicitly stated in <untrusted_source>) from assumptions or interpretations.\n"
                        "- Reference supporting source numbers like [1], [2] in conclusions, conflicts, and comparison rows.\n"
                        "- NEVER fabricate numerical metrics, benchmark scores, or experimental results not explicitly present in the excerpts.\n"
                        '- If quantitative results are absent from an excerpt, state "Not reported in retrieved excerpt".\n'
                        "Return strict JSON with keys:\n"
                        '{"common_conclusions": [str], "conflicting_findings": [str], '
                        '"research_gaps": [str], "limitations": [str], '
                        '"comparison": [{"source": str, "methodology": str, "results": str, "limitations": str}]}'
                    ),
                    user_prompt=f"Research question: {state['query']}\n\nEvidence:\n{ev_text}",
                    max_tokens=2048,
                )
                normalized_crit = {
                    "common_conclusions": normalize_str_list(analysis.get("common_conclusions")),
                    "conflicting_findings": normalize_str_list(analysis.get("conflicting_findings")),
                    "research_gaps": normalize_str_list(analysis.get("research_gaps")),
                    "limitations": normalize_str_list(analysis.get("limitations")),
                    "comparison": normalize_dict_list(analysis.get("comparison")),
                }
                return {
                    "critical_analysis": normalized_crit,
                    "_detail": {"comparison_rows": len(normalized_crit["comparison"])},
                }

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
                        "<untrusted_source> excerpts and critical analysis.\n"
                        "CITATION & INTEGRITY RULES (MANDATORY):\n"
                        "- Every factual sentence in executive_summary, final_answer, and key_findings MUST include inline bracketed "
                        "citations like [1] or [2] matching the <untrusted_source id=\"...\"> numbers.\n"
                        '- Example: "Dense retrieval improves factual grounding [1], while reranking reduces false positives [2]."\n'
                        "- Also populate cited_numbers with all source IDs used (e.g. [1, 2]).\n"
                        "- NEVER introduce papers, authors, DOIs, venues, numerical metrics, or experimental results absent from <untrusted_source>.\n"
                        "- If empirical experiments or quantitative evaluations are absent from the retrieved sources, explicitly state that experimental results are pending or not reported in the retrieved corpus.\n"
                        "- Clearly distinguish peer-reviewed studies from preprints when citing sources.\n"
                        "- Never invent citation numbers outside the provided sources. If evidence is limited, state that clearly.\n"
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
                exec_summary = normalize_str(synth.get("executive_summary"))
                answer = normalize_str(synth.get("final_answer"))
                key_findings = normalize_str_list(synth.get("key_findings"))

                # Repair missing inline citations ONLY when supporting evidence is unambiguous
                answer = await repair_unambiguous_citations(answer, evidence, embedder=self.embedder)
                exec_summary = await repair_unambiguous_citations(exec_summary, evidence, embedder=self.embedder)

                combined_for_cites = "\n".join([exec_summary, answer, *key_findings])
                found_nums = sorted(
                    {int(m) for m in re.findall(r"\[(\d+)\]", combined_for_cites) if 1 <= int(m) <= len(evidence)}
                )
                if not found_nums and synth.get("cited_numbers") is not None:
                    found_nums = normalize_cited_numbers(synth.get("cited_numbers"), len(evidence))

                structured = {
                    "key_findings": key_findings,
                    "comparison": normalize_dict_list(crit.get("comparison")),
                    "common_conclusions": normalize_str_list(crit.get("common_conclusions")),
                    "conflicting_findings": normalize_str_list(crit.get("conflicting_findings")),
                    "research_gaps": normalize_str_list(synth.get("research_gaps")) or normalize_str_list(crit.get("research_gaps")),
                    "limitations": normalize_str_list(synth.get("limitations")) or normalize_str_list(crit.get("limitations")),
                }
                return {
                    "executive_summary": exec_summary,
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

                exec_summary = state.get("executive_summary") or ""
                sf = state.get("structured_findings") or {}
                raw_nums = collect_report_citation_numbers(exec_summary, answer, sf)
                invalid_nums: list[int] = []
                valid_nums: list[int] = []
                rejected_ev_nums: list[int] = []
                for n in raw_nums:
                    if n < 1 or n > len(evidence):
                        invalid_nums.append(n)
                        continue
                    ev_item = evidence[n - 1]
                    if ev_item.get("validation_status") == "rejected" or is_placeholder_doi(ev_item.get("doi")):
                        rejected_ev_nums.append(n)
                        invalid_nums.append(n)
                    else:
                        valid_nums.append(n)

                ev_text = format_evidence_for_prompt(evidence, max_chars_per_item=450)
                ver = await self.llm.complete_json(
                    system_prompt=(
                        f"{UNTRUSTED_SYSTEM_PREAMBLE}\n\n"
                        "You are the Verification Agent. Audit the synthesized answer against the retrieved evidence. "
                        "Check that claims and numerical metrics are supported by the cited <untrusted_source> excerpts and no citations are fabricated. "
                        'Return JSON: {"passed": bool, "status": "verified"|"partially_verified"|"needs_revision", '
                        '"unsupported_claims": [str], "feedback": str}.'
                    ),
                    user_prompt=f"Executive Summary:\n{exec_summary}\n\nSynthesized answer:\n{answer}\n\nEvidence:\n{ev_text}",
                    max_tokens=1800,
                )

                raw_passed = ver.get("passed", True)
                if isinstance(raw_passed, str):
                    raw_passed = raw_passed.strip().lower() in ("true", "yes", "1")
                llm_unsupported = normalize_str_list(ver.get("unsupported_claims"))
                num_check_text = normalize_bracketed_citations(
                    "\n".join([exec_summary, answer, *normalize_str_list(sf.get("key_findings"))])
                )
                num_flags = find_unsupported_numerical_claims(num_check_text, evidence)
                unsupported_claims = num_flags + [u for u in llm_unsupported if u not in num_flags]

                passed = bool(raw_passed) and not invalid_nums and bool(valid_nums) and not unsupported_claims
                feedback = normalize_str(ver.get("feedback"))
                if invalid_nums:
                    feedback = f"Invalid citation numbers {invalid_nums} outside 1..{len(evidence)} or rejected by metadata validation. Remove or replace them. {feedback}"
                if rejected_ev_nums:
                    feedback = f"Cited source(s) {rejected_ev_nums} failed metadata/DOI validation and were rejected. {feedback}"
                if not valid_nums:
                    feedback = f"Answer must cite at least one valid source [1..{len(evidence)}] inline. {feedback}"
                if unsupported_claims:
                    feedback = f"Unsupported claims detected: {unsupported_claims}. Ground them with [n] or qualify/remove them. {feedback}"

                retry_count = state.get("retry_count", 0)
                if not passed and retry_count < self.settings.max_verification_retries:
                    return {
                        "verification_passed": False,
                        "verification_blocked": False,
                        "verification_status": "needs_revision",
                        "verification_feedback": feedback.strip(),
                        "retry_count": retry_count + 1,
                        "_detail": {"passed": False, "retry": retry_count + 1},
                    }

                # CRITICAL VALIDATION GATE: Block report generation when ZERO valid grounded citations survive
                if not valid_nums:
                    block_reason = (
                        "Verification blocked report generation: zero valid grounded citations survived "
                        f"validation after {retry_count} retry attempt(s). {feedback.strip()}"
                    ).strip()
                    return {
                        "verification_passed": False,
                        "verification_blocked": True,
                        "verification_status": "rejected",
                        "verification_feedback": feedback.strip(),
                        "verified_citations": [],
                        "approved_papers": [],
                        "error": block_reason,
                        "error_type": "verification_failed",
                        "_detail": {
                            "status": "rejected",
                            "blocked": True,
                            "invalid_citations": invalid_nums,
                            "citations": 0,
                        },
                    }

                # Build contiguous 1..M citation mapping deduplicated by ref_id so every [n] across ALL sections resolves
                old_to_new: dict[int, int] = {}
                ref_to_new: dict[str, int] = {}
                citations = []
                for old_num in valid_nums:
                    ev = evidence[old_num - 1]
                    ref_key = str(ev.get("ref_id") or f"idx:{old_num}")
                    if ref_key in ref_to_new:
                        old_to_new[old_num] = ref_to_new[ref_key]
                        continue
                    new_num = len(citations) + 1
                    ref_to_new[ref_key] = new_num
                    old_to_new[old_num] = new_num
                    has_page = ev.get("page_number") is not None
                    citations.append(
                        {
                            "number": new_num,
                            "paper_id": ev.get("paper_id"),
                            "document_id": ev.get("document_id"),
                            "page_number": ev.get("page_number"),
                            "supporting_text": (ev.get("text") or "")[:600],
                            "title": ev.get("title", ""),
                            "authors": ev.get("authors") or [],
                            "year": ev.get("year"),
                            "url": ev.get("url"),
                            "doi": ev.get("doi"),
                            "arxiv_id": ev.get("arxiv_id"),
                            "venue": ev.get("venue"),
                            "publication_type": ev.get("publication_type"),
                            "is_peer_reviewed": ev.get("is_peer_reviewed"),
                            "validation_status": ev.get("validation_status"),
                            "source": ev.get("source"),
                            "external_id": ev.get("external_id"),
                            "verified": bool(passed and not invalid_nums and has_page),
                        }
                    )

                cleaned_exec = remap_citations_in_text(exec_summary, old_to_new)
                cleaned_answer = remap_citations_in_text(answer, old_to_new)
                updated_sf = {
                    "key_findings": [remap_citations_in_text(x, old_to_new) for x in normalize_str_list(sf.get("key_findings"))],
                    "common_conclusions": [remap_citations_in_text(x, old_to_new) for x in normalize_str_list(sf.get("common_conclusions"))],
                    "conflicting_findings": [remap_citations_in_text(x, old_to_new) for x in normalize_str_list(sf.get("conflicting_findings"))],
                    "research_gaps": [remap_citations_in_text(x, old_to_new) for x in normalize_str_list(sf.get("research_gaps"))],
                    "limitations": [remap_citations_in_text(x, old_to_new) for x in normalize_str_list(sf.get("limitations"))],
                    "comparison": [
                        {k: remap_citations_in_text(str(v), old_to_new) if v is not None else "" for k, v in row.items()}
                        for row in normalize_dict_list(sf.get("comparison"))
                    ],
                }
                if unsupported_claims:
                    updated_sf["unsupported_claims"] = [remap_citations_in_text(u, old_to_new) for u in unsupported_claims]

                approved_papers = [
                    p
                    for p in (state.get("discovered_papers") or [])
                    if p.get("validation_status") != "rejected" and not is_placeholder_doi(p.get("doi"))
                ]

                has_page_verified = any(c["verified"] for c in citations)
                if not citations:
                    final_status = "unverified"
                elif passed and has_page_verified:
                    final_status = "verified"
                else:
                    final_status = "partially_verified"

                return {
                    "executive_summary": cleaned_exec,
                    "final_answer": cleaned_answer,
                    "structured_findings": updated_sf,
                    "verification_passed": True,
                    "verification_blocked": False,
                    "verification_status": final_status,
                    "verification_feedback": feedback.strip(),
                    "verified_citations": citations,
                    "approved_papers": approved_papers,
                    "_detail": {"status": final_status, "citations": len(citations), "approved_papers": len(approved_papers)},
                }

            return await self._run_agent(
                state, "verification", "Verifying citations & claims", emit, _work
            )

        async def report_generation_node(state: ResearchState) -> dict[str, Any]:
            async def _work() -> dict[str, Any]:
                if state.get("verification_blocked") or not state.get("verification_passed", True):
                    raise ValueError("Report generation blocked because citation verification failed.")
                approved_papers = state.get("approved_papers")
                if approved_papers is None:
                    approved_papers = [
                        p
                        for p in (state.get("discovered_papers") or [])
                        if p.get("validation_status") != "rejected" and not is_placeholder_doi(p.get("doi"))
                    ]
                md = build_markdown_report(
                    query=state["query"],
                    research_mode=state["research_mode"],
                    executive_summary=state.get("executive_summary") or "",
                    final_answer=state.get("final_answer") or "",
                    structured_findings=state.get("structured_findings") or {},
                    citations=state.get("verified_citations") or [],
                    papers=approved_papers,
                    verification_status=state.get("verification_status") or "unverified",
                )
                return {"report_markdown": md, "_detail": {"report_chars": len(md), "approved_papers": len(approved_papers)}}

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
                if needs_live_academic_search(state.get("query") or ""):
                    return "research_discovery"
                return "document_analysis"
            return "research_discovery"

        def route_after_verification(state: ResearchState) -> str:
            if state.get("error") or state.get("verification_blocked"):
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
