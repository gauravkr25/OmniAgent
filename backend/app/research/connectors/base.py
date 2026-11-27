"""Shared schema, normalization, TTL cache, rate limiting, and retry helpers for academic connectors."""
from __future__ import annotations

import asyncio
import html
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Peer-reviewed vs preprint classification sets
PEER_REVIEWED_TYPES = {
    "journal-article",
    "conference-paper",
    "proceedings-article",
    "book-chapter",
    "book",
    "monograph",
    "review",
    "article",
}
PREPRINT_TYPES = {
    "preprint",
    "posted-content",
    "working-paper",
}


@dataclass
class DiscoveredPaper:
    title: str
    authors: list[str]
    abstract: str | None
    publication_year: int | None
    source: str
    external_id: str
    paper_url: str | None = None
    pdf_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    citation_count: int | None = None
    venue: str | None = None
    publication_type: str = "unknown"
    is_peer_reviewed: bool | None = None
    all_sources: list[str] = field(default_factory=list)
    source_urls: dict[str, str] = field(default_factory=dict)
    relevance_score: float = 0.0
    validation_status: str = "unverified"
    validation_issues: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.doi = normalize_doi(self.doi)
        if not self.arxiv_id:
            if self.source == "arxiv" and self.external_id:
                self.arxiv_id = normalize_arxiv_id(self.external_id)
            elif self.doi and "arxiv." in self.doi.lower():
                self.arxiv_id = normalize_arxiv_id(self.doi)
        else:
            self.arxiv_id = normalize_arxiv_id(self.arxiv_id)

        if self.publication_type == "unknown":
            if self.source == "arxiv":
                self.publication_type = "preprint"
        if self.is_peer_reviewed is None:
            self.is_peer_reviewed = infer_peer_reviewed(self.publication_type, self.source, self.venue)

        if not self.all_sources:
            self.all_sources = [self.source]
        if self.paper_url and self.source not in self.source_urls:
            self.source_urls[self.source] = self.paper_url

    @property
    def year(self) -> int | None:
        return self.publication_year

    @property
    def peer_review_label(self) -> str:
        if self.is_peer_reviewed is True:
            return "peer_reviewed"
        if self.is_peer_reviewed is False or self.publication_type in PREPRINT_TYPES:
            return "preprint"
        return "unknown"


@dataclass
class ProviderSearchResult:
    provider: str
    query: str
    papers: list[DiscoveredPaper] = field(default_factory=list)
    status: str = "ok"  # ok | rate_limited | error | skipped
    error: str | None = None
    http_status: int | None = None
    cached: bool = False
    latency_ms: float = 0.0

    def to_summary(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "status": self.status,
            "count": len(self.papers),
            "cached": self.cached,
            "latency_ms": round(self.latency_ms, 1),
            "http_status": self.http_status,
            "error": self.error,
        }


def clean_whitespace(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned or None


def strip_jats(text: str | None) -> str | None:
    if not text:
        return None
    unescaped = html.unescape(text)
    return clean_whitespace(re.sub(r"<[^>]+>", " ", unescaped))


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def normalize_doi(raw_doi: str | None) -> str | None:
    if not raw_doi:
        return None
    val = raw_doi.strip()
    val = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", val, flags=re.IGNORECASE)
    val = re.sub(r"^doi:\s*", "", val, flags=re.IGNORECASE).strip()
    return val or None


def normalize_arxiv_id(raw_id: str | None) -> str | None:
    if not raw_id:
        return None
    val = raw_id.strip()
    # Modern arXiv ID: YYMM.NNNNN[vN]
    m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", val)
    if m:
        return m.group(1)
    # Legacy arXiv ID: cs/0102003[vN]
    m_old = re.search(r"([a-z-]+/\d{7})(?:v\d+)?", val, flags=re.IGNORECASE)
    if m_old:
        return m_old.group(1).lower()
    return None


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Reconstruct verbatim abstract text from OpenAlex abstract_inverted_index without fabrication."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return None
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int) and pos >= 0:
                positions.append((pos, str(word)))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    return clean_whitespace(" ".join(w for _, w in positions))


def infer_peer_reviewed(
    publication_type: str | None,
    source: str,
    venue: str | None = None,
) -> bool | None:
    pt = (publication_type or "unknown").lower().strip()
    v = (venue or "").lower()
    if pt in PREPRINT_TYPES:
        return False
    if source == "arxiv" and pt not in PEER_REVIEWED_TYPES:
        return False
    if any(tok in v for tok in ("arxiv", "biorxiv", "medrxiv", "chemrxiv", "ssrn", "preprint")):
        return False
    if pt in PEER_REVIEWED_TYPES:
        return True
    return None


class TTLCache:
    """Bounded in-memory TTL cache for academic provider queries."""

    def __init__(self, max_entries: int = 256, default_ttl: float = 900.0) -> None:
        self.max_entries = max_entries
        self.default_ttl = default_ttl
        self._store: OrderedDict[tuple[str, str, int], tuple[float, list[DiscoveredPaper]]] = OrderedDict()

    def get(self, key: tuple[str, str, int]) -> list[DiscoveredPaper] | None:
        now = time.monotonic()
        entry = self._store.get(key)
        if not entry:
            return None
        expires_at, val = entry
        if expires_at <= now:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return val

    def set(self, key: tuple[str, str, int], value: list[DiscoveredPaper], ttl: float | None = None) -> None:
        expires_at = time.monotonic() + (ttl if ttl is not None else self.default_ttl)
        self._store[key] = (expires_at, value)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


class ProviderRateLimiter:
    """Per-provider polite minimum spacing to avoid public API 429 rate limits."""

    MIN_INTERVALS = {
        "arxiv": 0.45,
        "semantic_scholar": 1.05,
        "crossref": 0.2,
        "openalex": 0.15,
    }

    def __init__(self) -> None:
        self._last_call: dict[str, float] = {}

    async def wait(self, provider: str) -> None:
        interval = self.MIN_INTERVALS.get(provider, 0.2)
        now = time.monotonic()
        prev = self._last_call.get(provider)
        if prev is not None:
            wait_s = interval - (now - prev)
            if wait_s > 0:
                await asyncio.sleep(wait_s)
        self._last_call[provider] = time.monotonic()


SHARED_CACHE = TTLCache()
SHARED_RATE_LIMITER = ProviderRateLimiter()


def _parse_retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.2, min(15.0, float(raw.strip())))
    except ValueError:
        return None


async def fetch_with_retry(
    client: httpx.AsyncClient,
    provider: str,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    retries: int = 3,
    rate_limiter: ProviderRateLimiter | None = SHARED_RATE_LIMITER,
) -> tuple[httpx.Response | None, str | None, int | None, str]:
    """
    Execute HTTP GET with per-provider pacing, Retry-After support, and structured error diagnostics.
    Returns: (response, error_message, http_status, status_code_label)
      status_code_label in {"ok", "rate_limited", "error"}
    """
    last_error: str | None = None
    last_status: int | None = None
    status_label = "error"

    for attempt in range(max(1, retries)):
        if rate_limiter is not None:
            await rate_limiter.wait(provider)
        try:
            resp = await client.get(url, params=params, headers=headers)
            last_status = resp.status_code

            if resp.status_code == 200:
                return resp, None, 200, "ok"

            if resp.status_code == 429:
                status_label = "rate_limited"
                retry_after = _parse_retry_after(resp)
                delay = retry_after if retry_after is not None else min(8.0, 1.2 * (2 ** attempt))
                last_error = f"{provider} rate limited (HTTP 429)"
                logger.warning("%s returned HTTP 429 (attempt %d/%d); retrying in %.1fs", provider, attempt + 1, retries, delay)
                if attempt + 1 < retries:
                    await asyncio.sleep(delay)
                    continue
                return None, last_error, 429, "rate_limited"

            if resp.status_code >= 500:
                status_label = "error"
                delay = min(6.0, 0.8 * (attempt + 1))
                last_error = f"{provider} server error (HTTP {resp.status_code})"
                logger.warning("%s returned HTTP %d (attempt %d/%d)", provider, resp.status_code, attempt + 1, retries)
                if attempt + 1 < retries:
                    await asyncio.sleep(delay)
                    continue
                return None, last_error, resp.status_code, "error"

            # Non-retryable 4xx error
            snippet = (resp.text or "").strip()[:180]
            last_error = f"{provider} returned HTTP {resp.status_code}" + (f": {snippet}" if snippet else "")
            logger.warning("%s non-retryable error: %s", provider, last_error)
            return None, last_error, resp.status_code, "error"

        except httpx.TimeoutException as exc:
            last_error = f"{provider} request timed out: {exc}"
            status_label = "error"
            logger.warning("%s timeout (attempt %d/%d): %s", provider, attempt + 1, retries, exc)
            if attempt + 1 < retries:
                await asyncio.sleep(0.6 * (attempt + 1))
        except httpx.HTTPError as exc:
            last_error = f"{provider} network error: {exc}"
            status_label = "error"
            logger.warning("%s HTTP error (attempt %d/%d): %s", provider, attempt + 1, retries, exc)
            if attempt + 1 < retries:
                await asyncio.sleep(0.6 * (attempt + 1))

    return None, last_error or f"{provider} request failed", last_status, status_label
