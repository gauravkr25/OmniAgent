"""Strict source-of-truth academic metadata & bibliography validation (Crossref DOI + arXiv + hygiene)."""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from app.research.connectors.arxiv import ARXIV_API_URL, parse_arxiv_feed
from app.research.connectors.base import (
    DiscoveredPaper,
    clean_whitespace,
    fetch_with_retry,
    infer_peer_reviewed,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)
from app.research.connectors.crossref import CROSSREF_API_URL, CROSSREF_TYPE_MAP

logger = logging.getLogger(__name__)

VALID_DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")
FAKE_DOI_PATTERNS = (
    re.compile(r"^10\.(?:0000|1234|9999|xxxx)/", re.IGNORECASE),
    re.compile(r"(?:fake|dummy|placeholder|example\.doi|tbd|invalid|000000)", re.IGNORECASE),
)

PLACEHOLDER_AUTHORS = {
    "unknown",
    "unknown author",
    "anonymous",
    "anon",
    "n/a",
    "na",
    "none",
    "tbd",
    "author",
    "authors",
    "et al",
    "et al.",
    "test author",
    "placeholder",
    "sample author",
    "lorem ipsum",
}


@dataclass
class ValidationOutcome:
    approved: bool
    status: str  # verified_crossref | verified_arxiv | provider_metadata | unverified | rejected
    issues: list[str] = field(default_factory=list)


@dataclass
class DOIVerificationResult:
    doi: str
    verified: bool
    status: str  # verified | mismatch | not_found | invalid_format | error
    issues: list[str] = field(default_factory=list)
    authoritative_title: str | None = None
    authoritative_authors: list[str] = field(default_factory=list)
    authoritative_year: int | None = None
    authoritative_venue: str | None = None
    publication_type: str = "unknown"
    is_peer_reviewed: bool | None = None
    official_url: str | None = None


@dataclass
class BibliographyValidationReport:
    approved: list[DiscoveredPaper] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def is_valid_doi_syntax(doi: str | None) -> bool:
    norm = normalize_doi(doi)
    if not norm:
        return False
    if not VALID_DOI_RE.match(norm):
        return False
    for pat in FAKE_DOI_PATTERNS:
        if pat.search(norm):
            return False
    return True


def is_placeholder_doi(doi: str | None) -> bool:
    norm = normalize_doi(doi)
    if not norm:
        return False
    if not VALID_DOI_RE.match(norm):
        return True
    return any(pat.search(norm) for pat in FAKE_DOI_PATTERNS)


def clean_doubled_title(title: str) -> str:
    """Fix exact consecutive title duplication occasionally returned by Crossref."""
    cleaned = clean_whitespace(title) or ""
    if len(cleaned) >= 20:
        half = len(cleaned) // 2
        if len(cleaned) % 2 == 1 and cleaned[half] == " ":
            left = cleaned[:half].strip()
            right = cleaned[half + 1 :].strip()
            if left and left.lower() == right.lower():
                return left
    return cleaned


def clean_authors(authors: list[str] | None) -> tuple[list[str], list[str]]:
    """Remove placeholder/garbage author entries without inventing replacements."""
    cleaned: list[str] = []
    removed: list[str] = []
    seen: set[str] = set()
    for raw in authors or []:
        name = clean_whitespace(str(raw))
        if not name:
            continue
        low = name.lower().strip(" .,-")
        if low in PLACEHOLDER_AUTHORS or len(low) < 2 or low.isdigit():
            removed.append(name)
            continue
        if low not in seen:
            seen.add(low)
            cleaned.append(name)
    return cleaned, removed


def title_similarity(a: str | None, b: str | None) -> float:
    na = normalize_title(a or "")
    nb = normalize_title(b or "")
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta = {t for t in na.split() if len(t) > 1}
    tb = {t for t in nb.split() if len(t) > 1}
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    jaccard = inter / max(1, union)
    containment = inter / max(1, min(len(ta), len(tb)))
    return max(jaccard, 0.85 * containment if min(len(ta), len(tb)) >= 4 else jaccard)


def authors_compatible(expected: list[str], authoritative: list[str]) -> bool:
    """Verify at least one surname overlaps when both expected and authoritative author lists exist."""
    if not expected or not authoritative:
        return True
    exp_surnames = {a.split()[-1].lower().strip(".,") for a in expected if a.strip()}
    auth_surnames = {a.split()[-1].lower().strip(".,") for a in authoritative if a.strip()}
    exp_surnames.discard("")
    auth_surnames.discard("")
    if not exp_surnames or not auth_surnames:
        return True
    return bool(exp_surnames & auth_surnames)


def validate_paper_record(paper: DiscoveredPaper, min_relevance: float | None = None) -> ValidationOutcome:
    """
    Validate a DiscoveredPaper strictly against source-of-truth hygiene rules.
    Never invents missing metadata; sets invalid years/DOIs/placeholders to None or rejects fabricated records.
    """
    issues: list[str] = []

    paper.title = clean_doubled_title(paper.title)
    if not paper.title or len(paper.title) < 4:
        return ValidationOutcome(approved=False, status="rejected", issues=["Missing or trivial title."])

    # Clean placeholder authors
    clean_auths, bad_auths = clean_authors(paper.authors)
    if bad_auths:
        issues.append(f"Removed placeholder author(s): {', '.join(bad_auths)}")
        if not clean_auths and paper.authors:
            # If the ONLY authors provided were explicit placeholders like "Fake Author" / "Anonymous"
            paper.authors = []
            issues.append("No verified author names available (left empty).")
        else:
            paper.authors = clean_auths
    else:
        paper.authors = clean_auths

    # Validate publication year (never fabricate; nullify implausible years)
    max_year = datetime.now(timezone.utc).year + 1
    if paper.publication_year is not None:
        if not isinstance(paper.publication_year, int) or paper.publication_year < 1900 or paper.publication_year > max_year:
            issues.append(f"Invalid publication year {paper.publication_year} set to null.")
            paper.publication_year = None

    # Validate DOI syntax & reject fake/placeholder DOI patterns
    if paper.doi:
        if is_placeholder_doi(paper.doi):
            return ValidationOutcome(
                approved=False,
                status="rejected",
                issues=[f"Rejected fake or malformed DOI pattern: {paper.doi}"],
            )

    # Reject records with no traceable identifier or official URL
    if not paper.paper_url and not paper.doi and not paper.arxiv_id:
        return ValidationOutcome(
            approved=False,
            status="rejected",
            issues=["Untraceable paper: missing official URL, DOI, and arXiv ID."],
        )

    # Relevance threshold check (when ranking has already run)
    if min_relevance is not None and paper.relevance_score < min_relevance:
        return ValidationOutcome(
            approved=False,
            status="rejected",
            issues=[f"Unrelated reference below relevance threshold ({paper.relevance_score:.3f} < {min_relevance:.3f})."],
        )

    # Ensure peer-review classification is strictly accurate (never promote preprint to peer-reviewed)
    paper.is_peer_reviewed = infer_peer_reviewed(paper.publication_type, paper.source, paper.venue)

    status = "verified_arxiv" if (paper.source == "arxiv" and paper.arxiv_id) else "provider_metadata"
    return ValidationOutcome(approved=True, status=status, issues=issues)


async def verify_doi_with_crossref(
    doi: str,
    expected_title: str | None = None,
    expected_authors: list[str] | None = None,
    contact_email: str = "",
    client: httpx.AsyncClient | None = None,
    retries: int = 2,
) -> DOIVerificationResult:
    """Verify a DOI against Crossref's authoritative /works/{doi} endpoint."""
    norm = normalize_doi(doi)
    if not norm or not is_valid_doi_syntax(norm):
        return DOIVerificationResult(
            doi=doi or "",
            verified=False,
            status="invalid_format",
            issues=[f"Invalid or placeholder DOI format: {doi}"],
        )

    url = f"{CROSSREF_API_URL}/{norm}"
    headers = (
        {"User-Agent": f"OmniAgent/1.0 (mailto:{contact_email})"}
        if contact_email
        else {"User-Agent": "OmniAgent/1.0 (Bibliography Verification)"}
    )

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
    try:
        resp, err, http_status, _ = await fetch_with_retry(
            http_client,
            provider="crossref",
            url=url,
            headers=headers,
            retries=retries,
        )
        if resp is None:
            if http_status == 404:
                return DOIVerificationResult(
                    doi=norm,
                    verified=False,
                    status="not_found",
                    issues=[f"DOI {norm} not found in Crossref registry (HTTP 404)."],
                )
            return DOIVerificationResult(
                doi=norm,
                verified=False,
                status="error",
                issues=[err or f"Crossref lookup failed for DOI {norm}"],
            )

        msg = (resp.json() or {}).get("message") or {}
        titles = msg.get("title") or []
        auth_title = clean_doubled_title(str(titles[0])) if titles else None

        auth_authors: list[str] = []
        for a in msg.get("author") or []:
            nm = " ".join(p for p in (a.get("given"), a.get("family")) if p).strip() or str(a.get("name") or "").strip()
            if nm:
                auth_authors.append(nm)
        auth_authors, _ = clean_authors(auth_authors)

        auth_year: int | None = None
        for dk in ("published-print", "published-online", "issued", "created"):
            parts = ((msg.get(dk) or {}).get("date-parts") or [[]])[0]
            if parts and isinstance(parts[0], int):
                auth_year = parts[0]
                break

        containers = msg.get("container-title") or []
        auth_venue = clean_whitespace(str(containers[0])) if containers else None
        raw_type = str(msg.get("type") or "").lower().strip()
        pub_type = CROSSREF_TYPE_MAP.get(raw_type, raw_type or "unknown")
        is_pr = infer_peer_reviewed(pub_type, "crossref", auth_venue)
        official_url = str(msg.get("URL") or f"https://doi.org/{norm}")

        issues: list[str] = []
        if expected_title and auth_title:
            sim = title_similarity(expected_title, auth_title)
            if sim < 0.65:
                issues.append(
                    f"DOI title mismatch (similarity={sim:.2f}): expected '{expected_title[:80]}' vs Crossref '{auth_title[:80]}'"
                )
        if expected_authors and auth_authors and not authors_compatible(expected_authors, auth_authors):
            issues.append(
                f"DOI author mismatch: expected {expected_authors[:3]} vs Crossref {auth_authors[:3]}"
            )

        if issues:
            return DOIVerificationResult(
                doi=norm,
                verified=False,
                status="mismatch",
                issues=issues,
                authoritative_title=auth_title,
                authoritative_authors=auth_authors,
                authoritative_year=auth_year,
                authoritative_venue=auth_venue,
                publication_type=pub_type,
                is_peer_reviewed=is_pr,
                official_url=official_url,
            )

        return DOIVerificationResult(
            doi=norm,
            verified=True,
            status="verified",
            authoritative_title=auth_title,
            authoritative_authors=auth_authors,
            authoritative_year=auth_year,
            authoritative_venue=auth_venue,
            publication_type=pub_type,
            is_peer_reviewed=is_pr,
            official_url=official_url,
        )
    finally:
        if owns_client:
            await http_client.aclose()


async def verify_arxiv_record(
    arxiv_id: str,
    expected_title: str | None = None,
    expected_authors: list[str] | None = None,
    client: httpx.AsyncClient | None = None,
    retries: int = 2,
) -> DOIVerificationResult:
    """Verify an arXiv preprint ID against the official arXiv Atom API."""
    norm = normalize_arxiv_id(arxiv_id)
    if not norm:
        return DOIVerificationResult(
            doi=arxiv_id or "",
            verified=False,
            status="invalid_format",
            issues=[f"Invalid arXiv ID format: {arxiv_id}"],
        )

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
    try:
        resp, err, _, _ = await fetch_with_retry(
            http_client,
            provider="arxiv",
            url=ARXIV_API_URL,
            params={"id_list": norm},
            headers={"User-Agent": "OmniAgent/1.0 (Bibliography Verification)"},
            retries=retries,
        )
        if resp is None:
            return DOIVerificationResult(
                doi=norm,
                verified=False,
                status="error",
                issues=[err or f"arXiv lookup failed for {norm}"],
            )

        parsed = parse_arxiv_feed(resp.text)
        if not parsed:
            return DOIVerificationResult(
                doi=norm,
                verified=False,
                status="not_found",
                issues=[f"arXiv ID {norm} not found in official arXiv feed."],
            )
        rec = parsed[0]
        issues: list[str] = []
        if expected_title and rec.title:
            sim = title_similarity(expected_title, rec.title)
            if sim < 0.65:
                issues.append(
                    f"arXiv title mismatch (similarity={sim:.2f}): expected '{expected_title[:80]}' vs arXiv '{rec.title[:80]}'"
                )
        if expected_authors and rec.authors and not authors_compatible(expected_authors, rec.authors):
            issues.append(f"arXiv author mismatch: expected {expected_authors[:3]} vs arXiv {rec.authors[:3]}")

        return DOIVerificationResult(
            doi=rec.doi or norm,
            verified=not issues,
            status="mismatch" if issues else "verified",
            issues=issues,
            authoritative_title=rec.title,
            authoritative_authors=rec.authors,
            authoritative_year=rec.publication_year,
            authoritative_venue=rec.venue,
            publication_type="preprint",
            is_peer_reviewed=False,
            official_url=rec.paper_url,
        )
    finally:
        if owns_client:
            await http_client.aclose()


async def validate_and_verify_bibliography(
    papers: list[DiscoveredPaper],
    contact_email: str = "",
    verify_online: bool = False,
    min_relevance: float | None = None,
    client: httpx.AsyncClient | None = None,
) -> BibliographyValidationReport:
    """
    Run strict source-of-truth validation across a list of candidate papers.
    When verify_online=True, checks non-arXiv DOIs against Crossref and arXiv preprints against arXiv API.
    Rejects fake DOIs, mismatched DOI metadata, placeholder-only records, and untraceable items.
    """
    report = BibliographyValidationReport()

    local_ok: list[DiscoveredPaper] = []
    for p in papers:
        outcome = validate_paper_record(p, min_relevance=min_relevance)
        if not outcome.approved:
            report.rejected.append({"title": p.title, "doi": p.doi, "arxiv_id": p.arxiv_id, "issues": outcome.issues})
            continue
        p.validation_status = outcome.status
        p.validation_issues = list(outcome.issues)
        local_ok.append(p)

    if not verify_online or not local_ok:
        report.approved = local_ok
        return report

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
    try:
        async def _check_one(paper: DiscoveredPaper) -> tuple[DiscoveredPaper, bool, list[str]]:
            # Verify publisher DOI against Crossref (skip arXiv DataCite DOIs 10.48550/arXiv.* which belong to arXiv API)
            if paper.doi and "10.48550/arxiv." not in paper.doi.lower():
                res = await verify_doi_with_crossref(
                    paper.doi,
                    expected_title=paper.title,
                    expected_authors=paper.authors,
                    contact_email=contact_email,
                    client=http_client,
                )
                if res.status in ("mismatch", "not_found", "invalid_format"):
                    return paper, False, res.issues
                if res.verified:
                    paper.validation_status = "verified_crossref"
                    if res.authoritative_title:
                        paper.title = res.authoritative_title
                    if res.authoritative_authors and not paper.authors:
                        paper.authors = res.authoritative_authors
                    if res.authoritative_year and not paper.publication_year:
                        paper.publication_year = res.authoritative_year
                    if res.authoritative_venue and not paper.venue:
                        paper.venue = res.authoritative_venue
                    if res.publication_type != "unknown":
                        paper.publication_type = res.publication_type
                    if res.is_peer_reviewed is not None:
                        paper.is_peer_reviewed = res.is_peer_reviewed
                    if res.official_url and not paper.paper_url:
                        paper.paper_url = res.official_url
                    return paper, True, []
                # Transient network error: do NOT falsely mark verified
                paper.validation_status = "unverified"
                paper.validation_issues.extend(res.issues)
                return paper, True, []

            if paper.arxiv_id:
                res = await verify_arxiv_record(
                    paper.arxiv_id,
                    expected_title=paper.title,
                    expected_authors=paper.authors,
                    client=http_client,
                )
                if res.status in ("mismatch", "not_found", "invalid_format"):
                    return paper, False, res.issues
                if res.verified:
                    paper.validation_status = "verified_arxiv"
                    return paper, True, []
                paper.validation_status = "unverified"
                paper.validation_issues.extend(res.issues)
                return paper, True, []

            paper.validation_status = "unverified"
            return paper, True, []

        checked = await asyncio.gather(*[_check_one(p) for p in local_ok])
        for paper, ok, issues in checked:
            if ok:
                report.approved.append(paper)
            else:
                report.rejected.append(
                    {"title": paper.title, "doi": paper.doi, "arxiv_id": paper.arxiv_id, "issues": issues}
                )
        return report
    finally:
        if owns_client:
            await http_client.aclose()
