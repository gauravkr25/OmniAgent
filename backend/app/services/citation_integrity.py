"""Follow-up citation grounding, stale-index isolation, and numerical/claim verification."""
import re
from typing import Any

from app.agents.state import UNTRUSTED_SYSTEM_PREAMBLE, format_evidence_for_prompt
from app.services.llm import LLMClient, LLMUnavailableError

STALE_CITE_RE = re.compile(r"\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
MULTI_CITE_GROUP_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)+)\s*\]")
NUM_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?%?")


def normalize_bracketed_citations(text: str) -> str:
    """Normalize grouped citations like [1, 3] into [1], [3] so every index is tracked and clickable."""
    if not text:
        return ""
    return MULTI_CITE_GROUP_RE.sub(
        lambda m: ", ".join(f"[{n.strip()}]" for n in m.group(1).split(",") if n.strip()),
        text,
    )


def strip_stale_citation_markers(text: str) -> str:
    """Remove prior-session or prior-turn [n] markers so they cannot collide with current evidence IDs."""
    if not text:
        return ""
    cleaned = STALE_CITE_RE.sub("", text)
    return re.sub(r" {2,}", " ", cleaned).strip()


URL_OR_ID_RE = re.compile(
    r"(?:https?://\S+|10\.\d{4,9}/\S+|arXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?)",
    flags=re.IGNORECASE,
)


def find_unsupported_numerical_claims(answer: str, evidence: list[dict[str, Any]]) -> list[str]:
    """Flag sentences whose cited [n] excerpt does not contain the asserted decimal/percentage metrics."""
    flagged: list[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    for sent in sentences:
        cites = [int(m) for m in re.findall(r"\[(\d+)\]", sent)]
        valid_cites = [n for n in cites if 1 <= n <= len(evidence)]
        if not valid_cites:
            continue
        # Strip citations, URLs, DOIs, and arXiv IDs before checking quantitative metrics
        sent_clean = URL_OR_ID_RE.sub("", STALE_CITE_RE.sub("", sent))
        metrics = [
            m for m in NUM_METRIC_RE.findall(sent_clean)
            if "." in m or "%" in m or (m.isdigit() and int(m) >= 10 and not (1900 <= int(m) <= 2100))
        ]
        if not metrics:
            continue
        combined_ev = " ".join(
            f"{evidence[n - 1].get('text') or ''} {evidence[n - 1].get('doi') or ''} {evidence[n - 1].get('arxiv_id') or ''} {evidence[n - 1].get('url') or ''}"
            for n in valid_cites
        )
        missing = [m for m in metrics if m.rstrip("%") not in combined_ev]
        if missing:
            flagged.append(
                f"Metric(s) {', '.join(missing)} in \"{sent[:120]}\" not found in cited source(s) {valid_cites}."
            )
    return flagged


async def verify_followup_answer(
    llm: LLMClient,
    question: str,
    answer: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit follow-up answer citations against the current retrieval batch's evidence."""
    if not evidence:
        return {
            "answer": answer,
            "citations": [],
            "verification_status": "insufficient_evidence",
            "unsupported_claims": ["No supporting evidence was retrieved for this follow-up question."],
        }

    cleaned_answer = normalize_bracketed_citations(answer)
    raw_nums = sorted({int(m) for m in re.findall(r"\[(\d+)\]", cleaned_answer)})
    invalid_nums = [n for n in raw_nums if n < 1 or n > len(evidence)]
    valid_nums = [n for n in raw_nums if 1 <= n <= len(evidence)]

    # Also detect unambiguous live-API citations matched by exact URL, DOI, or arXiv ID (e.g. inside Markdown tables)
    answer_lower = cleaned_answer.lower()
    for idx, ev in enumerate(evidence, start=1):
        if idx in valid_nums or ev.get("evidence_origin") != "live_academic_api":
            continue
        url = (ev.get("url") or "").strip().lower()
        doi = (ev.get("doi") or "").strip().lower()
        aid = (ev.get("arxiv_id") or "").strip().lower()
        if (url and url in answer_lower) or (doi and doi in answer_lower) or (aid and aid in answer_lower):
            valid_nums.append(idx)
    valid_nums = sorted(set(valid_nums))

    if invalid_nums:
        bad_pat = re.compile(r"\[(?:" + "|".join(str(n) for n in invalid_nums) + r")\]")
        cleaned_answer = re.sub(r"\s{2,}", " ", bad_pat.sub("", cleaned_answer)).strip()

    num_flags = find_unsupported_numerical_claims(cleaned_answer, evidence)

    llm_passed = True
    llm_unsupported: list[str] = []
    if valid_nums:
        ev_text = format_evidence_for_prompt(evidence, max_chars_per_item=500)
        try:
            ver = await llm.complete_json(
                system_prompt=(
                    f"{UNTRUSTED_SYSTEM_PREAMBLE}\n\n"
                    "You are the Citation Verification Auditor. Check whether EVERY claim and cited [n] in the "
                    "follow-up answer is genuinely supported by the <untrusted_source id=\"n\"> excerpt with that exact id. "
                    "Flag any claim that cites the wrong paper, states metrics not in the cited excerpt, or relies on unverified memory.\n"
                    'Return strict JSON: {"passed": bool, "unsupported_claims": [str]}.'
                ),
                user_prompt=f"Question: {question}\n\nAnswer:\n{cleaned_answer}\n\nEvidence:\n{ev_text}",
                max_tokens=1024,
            )
            raw_p = ver.get("passed", True)
            llm_passed = raw_p.strip().lower() in ("true", "yes", "1") if isinstance(raw_p, str) else bool(raw_p)
            raw_u = ver.get("unsupported_claims") or []
            if isinstance(raw_u, str):
                llm_unsupported = [raw_u] if raw_u.strip() else []
            elif isinstance(raw_u, list):
                llm_unsupported = [str(x).strip() for x in raw_u if x and str(x).strip()]
        except LLMUnavailableError:
            # Do not fail the follow-up response if verifier LLM call fails; rely on deterministic checks
            pass

    all_unsupported = num_flags + [u for u in llm_unsupported if u not in num_flags]
    passed = llm_passed and not invalid_nums and bool(valid_nums) and not all_unsupported

    citations: list[dict[str, Any]] = []
    for num in valid_nums:
        ev = evidence[num - 1]
        has_page = ev.get("page_number") is not None
        is_live_api = ev.get("evidence_origin") == "live_academic_api"
        citations.append(
            {
                "number": num,
                "ref_id": ev.get("ref_id"),
                "paper_id": ev.get("paper_id"),
                "document_id": ev.get("document_id"),
                "title": ev.get("title", ""),
                "authors": ev.get("authors") or [],
                "year": ev.get("year"),
                "page_number": ev.get("page_number"),
                "url": ev.get("url"),
                "doi": ev.get("doi"),
                "arxiv_id": ev.get("arxiv_id"),
                "venue": ev.get("venue"),
                "peer_review_status": ev.get("peer_review_status"),
                "evidence_origin": ev.get("evidence_origin") or (
                    "uploaded_document" if ev.get("document_id") else "session_paper"
                ),
                "source": ev.get("source"),
                "external_id": ev.get("external_id"),
                "supporting_text": (ev.get("text") or "")[:600],
                "verified": bool(passed and (has_page or is_live_api)),
            }
        )

    has_page_verified = any(c["verified"] for c in citations)
    if not citations:
        ver_status = "unverified"
    elif passed and has_page_verified:
        ver_status = "verified"
    else:
        ver_status = "partially_verified"

    if all_unsupported:
        flags_md = "\n".join(f"- {f}" for f in all_unsupported)
        cleaned_answer = (
            f"{cleaned_answer}\n\n"
            f"**Verification Notice ({ver_status.replace('_', ' ')}):** "
            f"The following claims could not be verified against the cited session excerpts:\n{flags_md}"
        )

    return {
        "answer": cleaned_answer,
        "citations": citations,
        "verification_status": ver_status,
        "unsupported_claims": all_unsupported,
    }
