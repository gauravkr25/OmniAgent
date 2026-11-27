"""Callable live academic literature discovery tool for OmniAgent research and follow-up agents."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.research.sources import DiscoveredPaper, DiscoveryReport, discover_papers
from app.services.llm import LLMClient, LLMUnavailableError

logger = logging.getLogger(__name__)

LIVE_SEARCH_PATTERNS = re.compile(
    r"(?i)\b("
    r"search\s+(?:for|external|academic|literature|papers?|arxiv|crossref|openalex|semantic\s+scholar)"
    r"|find\s+(?:\d+\s+)?(?:recent\s+|relevant\s+|peer[- ]reviewed\s+)?(?:papers?|articles?|publications?|studies|references?|literature)"
    r"|live\s+(?:api|verification|search|lookup|academic|discovery)"
    r"|verify\s+(?:references?|bibliography|citations?|papers?|dois?|metadata|externally)"
    r"|literature\s+(?:review|search|discovery)"
    r"|crossref|openalex|semantic\s+scholar|arxiv|ieee\s+xplore|doi\s+lookup"
    r"|look\s*up\s+(?:papers?|references?|citations?|dois?|publications?)"
    r"|search\s+for\s+[\"']?[^\"']{4,}"
    r")\b"
)


def needs_live_academic_search(text: str) -> bool:
    """Detect whether a user research prompt or follow-up message requests live external academic search."""
    if not text:
        return False
    return bool(LIVE_SEARCH_PATTERNS.search(text))


def _clean_query_candidate(q: str) -> str:
    q = q.strip().strip('"').strip("'").strip()
    q = re.sub(r"^(?:search\s+for|find\s+papers?\s+(?:on|about)|look\s+up)\s+", "", q, flags=re.IGNORECASE)
    return q.strip().strip('"').strip("'").strip()


@dataclass
class AcademicToolOutput:
    queries_executed: list[str] = field(default_factory=list)
    papers: list[DiscoveredPaper] = field(default_factory=list)
    provider_statuses: list[dict[str, Any]] = field(default_factory=list)
    total_raw: int = 0
    total_deduped: int = 0

    def to_evidence_items(self) -> list[dict[str, Any]]:
        """Convert live API papers into structured evidence items clearly marked as live_academic_api."""
        items: list[dict[str, Any]] = []
        for idx, p in enumerate(self.papers, start=1):
            authors_str = ", ".join(p.authors[:5]) if p.authors else "Not listed by provider"
            if len(p.authors) > 5:
                authors_str += " et al."
            meta_lines = [
                f"Live Academic API Record (Provider: {p.source}; Matched Sources: {', '.join(p.all_sources)})",
                f"Title: {p.title}",
                f"Authors: {authors_str}",
                f"Year: {p.publication_year or 'Unknown'}",
                f"Venue: {p.venue or 'Not listed by provider'}",
                f"Publication Type: {p.publication_type} ({p.peer_review_label})",
                f"DOI: {p.doi or 'Not listed'}",
                f"arXiv ID: {p.arxiv_id or 'Not listed'}",
                f"Official URL: {p.paper_url or 'Not listed'}",
            ]
            if p.pdf_url:
                meta_lines.append(f"PDF URL: {p.pdf_url}")
            if p.citation_count is not None:
                meta_lines.append(f"Citation Count: {p.citation_count}")
            if p.abstract:
                meta_lines.append(f"Abstract: {p.abstract}")
            else:
                meta_lines.append("Abstract: Not provided by source API.")

            items.append(
                {
                    "ref_id": f"live:{p.source}:{p.external_id}:{idx}",
                    "source_type": "paper",
                    "evidence_origin": "live_academic_api",
                    "paper_id": None,
                    "document_id": None,
                    "title": p.title,
                    "authors": p.authors,
                    "year": p.publication_year,
                    "page_number": None,
                    "url": p.paper_url,
                    "pdf_url": p.pdf_url,
                    "doi": p.doi,
                    "arxiv_id": p.arxiv_id,
                    "venue": p.venue,
                    "publication_type": p.publication_type,
                    "is_peer_reviewed": p.is_peer_reviewed,
                    "peer_review_status": p.peer_review_label,
                    "source": p.source,
                    "all_sources": p.all_sources,
                    "external_id": p.external_id,
                    "text": "\n".join(meta_lines),
                    "score": p.relevance_score,
                }
            )
        return items

    def format_provider_status_summary(self) -> str:
        if not self.provider_statuses:
            return "No external academic providers were queried."
        lines = ["LIVE ACADEMIC PROVIDER EXECUTION STATUS:"]
        for ps in self.provider_statuses:
            status = ps.get("status", "unknown")
            prov = ps.get("provider", "unknown")
            cnt = ps.get("count", 0)
            ms = ps.get("latency_ms", 0)
            err = ps.get("error")
            cached = " (cached)" if ps.get("cached") else ""
            if status == "ok":
                lines.append(f"- {prov}: OK — {cnt} record(s) returned in {ms}ms{cached}")
            else:
                lines.append(f"- {prov}: {status.upper()} — {err or 'unavailable'} ({ms}ms)")
        return "\n".join(lines)

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "executed": True,
            "queries": self.queries_executed,
            "total_raw": self.total_raw,
            "total_deduped": self.total_deduped,
            "papers_count": len(self.papers),
            "providers": self.provider_statuses,
            "papers": [
                {
                    "title": p.title,
                    "authors": p.authors[:5],
                    "year": p.publication_year,
                    "venue": p.venue,
                    "doi": p.doi,
                    "arxiv_id": p.arxiv_id,
                    "url": p.paper_url,
                    "pdf_url": p.pdf_url,
                    "source": p.source,
                    "all_sources": p.all_sources,
                    "publication_type": p.publication_type,
                    "peer_review_status": p.peer_review_label,
                    "relevance_score": p.relevance_score,
                }
                for p in self.papers
            ],
        }


async def plan_academic_search_queries(
    llm: LLMClient | None,
    user_message: str,
    session_titles: list[str] | None = None,
) -> list[str]:
    """Extract 1-3 focused academic search queries from the user's message (and session paper titles if verifying)."""
    quoted = re.findall(r'"([^"]{6,180})"', user_message)
    cleaned_quoted = [_clean_query_candidate(q) for q in quoted if _clean_query_candidate(q)]

    # If user explicitly asks to verify existing session papers and didn't quote a new topic
    verifying_existing = bool(
        re.search(r"(?i)\b(existing\s+papers?|these\s+papers?|verify\s+(?:each|all|these|the)\s+(?:papers?|references?|bibliography))\b", user_message)
    )
    if verifying_existing and session_titles and not cleaned_quoted:
        return [t.strip() for t in session_titles if t and len(t.strip()) >= 5][:3]

    if llm is not None and getattr(llm, "is_configured", False):
        try:
            ctx = ""
            if session_titles:
                ctx = "\nExisting session paper titles:\n" + "\n".join(f"- {t}" for t in session_titles[:6])
            plan = await llm.complete_json(
                system_prompt=(
                    "You are a search query planner for OmniAgent's live academic search tool "
                    "(arXiv, Crossref, OpenAlex, Semantic Scholar). "
                    "Extract 1 to 2 concise scholarly search queries from the user's request. "
                    "If the user asks to verify specific existing paper titles, output those exact paper titles. "
                    'Return strict JSON: {"queries": ["..."]}.'
                ),
                user_prompt=f"User request: {user_message}{ctx}",
                max_tokens=300,
            )
            raw_qs = plan.get("queries")
            if isinstance(raw_qs, str):
                raw_qs = [raw_qs]
            if isinstance(raw_qs, list):
                planned = [_clean_query_candidate(str(q)) for q in raw_qs if str(q).strip()]
                planned = [q for q in planned if len(q) >= 3][:2]
                if planned:
                    return planned
        except (LLMUnavailableError, Exception) as exc:
            logger.info("Query planner fallback to direct query extraction: %s", exc)

    if cleaned_quoted:
        return cleaned_quoted[:2]
    cleaned = _clean_query_candidate(user_message)
    return [cleaned[:220]] if cleaned else []


async def search_academic_literature(
    queries: list[str],
    settings: Settings,
    max_results_per_provider: int = 8,
    max_papers: int = 10,
    providers: list[str] | None = None,
) -> AcademicToolOutput:
    """Invoke OmniAgent's live academic connectors (arXiv, Crossref, OpenAlex, Semantic Scholar)."""
    clean_queries = [q.strip() for q in queries if q and len(q.strip()) >= 3][:3]
    if not clean_queries:
        return AcademicToolOutput()

    primary = clean_queries[0]
    secondary = clean_queries[1:]
    report: DiscoveryReport = await discover_papers(
        query=primary,
        expanded_queries=secondary,
        settings=settings,
        providers=providers,
        max_results_per_provider=max_results_per_provider,
        max_papers=max_papers,
    )
    return AcademicToolOutput(
        queries_executed=clean_queries,
        papers=report.papers,
        provider_statuses=report.provider_statuses,
        total_raw=report.total_raw,
        total_deduped=report.total_deduped,
    )
