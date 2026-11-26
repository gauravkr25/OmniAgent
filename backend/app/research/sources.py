"""Academic research repository clients (arXiv, Semantic Scholar, Crossref) + dedup & ranking."""
import asyncio
import html
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import httpx

from app.rag.embeddings import cosine_similarity, local_embed_text

logger = logging.getLogger(__name__)

ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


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
    citation_count: int | None = None
    venue: str | None = None
    all_sources: list[str] = field(default_factory=list)
    relevance_score: float = 0.0

    def __post_init__(self):
        if not self.all_sources:
            self.all_sources = [self.source]


def _clean_whitespace(text: str | None) -> str | None:
    if not text:
        return None
    return re.sub(r"\s+", " ", text).strip()


def _strip_jats(text: str | None) -> str | None:
    if not text:
        return None
    unescaped = html.unescape(text)
    return _clean_whitespace(re.sub(r"<[^>]+>", " ", unescaped))


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _normalize_arxiv_id(raw_id: str | None) -> str | None:
    if not raw_id:
        return None
    m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", raw_id)
    if m:
        return m.group(1)
    return raw_id.strip().split("/")[-1]


async def _get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    retries: int = 3,
) -> httpx.Response | None:
    for attempt in range(retries):
        try:
            resp = await client.get(url, params=params, headers=headers)
            if resp.status_code == 429 or resp.status_code >= 500:
                await asyncio.sleep(0.8 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                logger.warning("Research API %s returned %s", url, resp.status_code)
                return None
            return resp
        except httpx.HTTPError as exc:
            logger.warning("Research API request failed (%s): %s", url, exc)
            await asyncio.sleep(0.5 * (attempt + 1))
    return None


def parse_arxiv_feed(xml_text: str) -> list[DiscoveredPaper]:
    root = ET.fromstring(xml_text)
    papers: list[DiscoveredPaper] = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ARXIV_NS) or "").strip()
        ext_id = _normalize_arxiv_id(raw_id) or raw_id
        title = _clean_whitespace(entry.findtext("atom:title", default="", namespaces=ARXIV_NS)) or ""
        if not title:
            continue
        abstract = _clean_whitespace(entry.findtext("atom:summary", default="", namespaces=ARXIV_NS))
        authors = [
            _clean_whitespace(a.findtext("atom:name", default="", namespaces=ARXIV_NS)) or ""
            for a in entry.findall("atom:author", ARXIV_NS)
        ]
        authors = [a for a in authors if a]
        published = entry.findtext("atom:published", default="", namespaces=ARXIV_NS) or ""
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        doi_el = entry.find("arxiv:doi", ARXIV_NS)
        doi = doi_el.text.strip() if doi_el is not None and doi_el.text else None

        pdf_url = None
        paper_url = raw_id or None
        for link in entry.findall("atom:link", ARXIV_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
            elif link.attrib.get("rel") == "alternate":
                paper_url = link.attrib.get("href") or paper_url
        if not pdf_url and ext_id:
            pdf_url = f"https://arxiv.org/pdf/{ext_id}.pdf"

        papers.append(
            DiscoveredPaper(
                title=title,
                authors=authors,
                abstract=abstract,
                publication_year=year,
                source="arxiv",
                external_id=ext_id,
                paper_url=paper_url,
                pdf_url=pdf_url,
                doi=doi,
            )
        )
    return papers


ARXIV_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "compare", "developments",
    "explain", "for", "from", "how", "identify", "in", "into", "is", "its", "latest",
    "major", "of", "on", "or", "recent", "survey", "the", "their", "these", "this",
    "to", "using", "what", "which", "with",
}


async def search_arxiv(query: str, max_results: int = 8, retries: int = 3) -> list[DiscoveredPaper]:
    raw_terms = [t for t in re.findall(r"[A-Za-z0-9-]+", query) if len(t) > 1]
    terms = [t for t in raw_terms if t.lower() not in ARXIV_STOPWORDS][:4] or raw_terms[:4]
    if not terms:
        return []
    search_query = " AND ".join(f"all:{t}" for t in terms)
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        resp = await _get_with_retry(
            client,
            "https://export.arxiv.org/api/query",
            params={"search_query": search_query, "start": 0, "max_results": max_results, "sortBy": "relevance"},
            retries=retries,
        )
        papers: list[DiscoveredPaper] = []
        if resp:
            try:
                papers = parse_arxiv_feed(resp.text)
            except ET.ParseError as exc:
                logger.warning("arXiv XML parse error: %s", exc)
        if not papers and len(terms) > 2:
            fallback_q = " OR ".join(f"all:{t}" for t in terms[:3])
            resp2 = await _get_with_retry(
                client,
                "https://export.arxiv.org/api/query",
                params={"search_query": fallback_q, "start": 0, "max_results": max_results, "sortBy": "relevance"},
                retries=retries,
            )
            if resp2:
                try:
                    papers = parse_arxiv_feed(resp2.text)
                except ET.ParseError:
                    pass
        return papers


async def search_semantic_scholar(
    query: str,
    max_results: int = 8,
    api_key: str = "",
    retries: int = 3,
) -> list[DiscoveredPaper]:
    headers = {"x-api-key": api_key} if api_key else {}
    fields = "paperId,title,abstract,year,authors,url,openAccessPdf,citationCount,venue,externalIds"
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        resp = await _get_with_retry(
            client,
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": query[:300], "limit": max_results, "fields": fields},
            headers=headers,
            retries=retries,
        )
        if not resp:
            return []
        data = resp.json()
        out: list[DiscoveredPaper] = []
        for item in data.get("data") or []:
            title = _clean_whitespace(item.get("title"))
            if not title:
                continue
            ext_ids = item.get("externalIds") or {}
            oa_pdf = (item.get("openAccessPdf") or {}).get("url")
            arxiv_id = ext_ids.get("ArXiv")
            if not oa_pdf and arxiv_id:
                oa_pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            out.append(
                DiscoveredPaper(
                    title=title,
                    authors=[a.get("name", "") for a in (item.get("authors") or []) if a.get("name")],
                    abstract=_clean_whitespace(item.get("abstract")),
                    publication_year=item.get("year"),
                    source="semantic_scholar",
                    external_id=str(item.get("paperId") or title[:40]),
                    paper_url=item.get("url"),
                    pdf_url=oa_pdf,
                    doi=ext_ids.get("DOI"),
                    citation_count=item.get("citationCount"),
                    venue=item.get("venue") or None,
                )
            )
        return out


async def search_crossref(
    query: str,
    max_results: int = 6,
    contact_email: str = "",
    retries: int = 3,
) -> list[DiscoveredPaper]:
    headers = {"User-Agent": f"OmniAgent/1.0 (mailto:{contact_email})"} if contact_email else {"User-Agent": "OmniAgent/1.0"}
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        resp = await _get_with_retry(
            client,
            "https://api.crossref.org/works",
            params={"query": query[:300], "rows": max_results},
            headers=headers,
            retries=retries,
        )
        if not resp:
            return []
        items = (resp.json().get("message") or {}).get("items") or []
        out: list[DiscoveredPaper] = []
        for item in items:
            titles = item.get("title") or []
            title = _strip_jats(titles[0]) if titles else None
            if not title:
                continue
            authors = []
            for a in item.get("author") or []:
                name = " ".join(p for p in [a.get("given"), a.get("family")] if p).strip()
                if name:
                    authors.append(name)
            year = None
            for date_key in ("published-print", "published-online", "created"):
                parts = ((item.get(date_key) or {}).get("date-parts") or [[]])[0]
                if parts and isinstance(parts[0], int):
                    year = parts[0]
                    break
            doi = item.get("DOI")
            pdf_url = None
            for link in item.get("link") or []:
                if link.get("content-type") == "application/pdf":
                    pdf_url = link.get("URL")
                    break
            containers = item.get("container-title") or []
            out.append(
                DiscoveredPaper(
                    title=title,
                    authors=authors,
                    abstract=_strip_jats(item.get("abstract")),
                    publication_year=year,
                    source="crossref",
                    external_id=doi or title[:60],
                    paper_url=item.get("URL") or (f"https://doi.org/{doi}" if doi else None),
                    pdf_url=pdf_url,
                    doi=doi,
                    citation_count=item.get("is-referenced-by-count"),
                    venue=containers[0] if containers else None,
                )
            )
        return out


def deduplicate_papers(papers: list[DiscoveredPaper]) -> list[DiscoveredPaper]:
    """Deduplicate papers by DOI, arXiv ID, or normalized title, merging richer fields."""
    by_key: dict[str, DiscoveredPaper] = {}
    ordered: list[DiscoveredPaper] = []

    for p in papers:
        keys = []
        if p.doi:
            keys.append(f"doi:{p.doi.lower().strip()}")
        if p.source == "arxiv" and p.external_id:
            keys.append(f"arxiv:{_normalize_arxiv_id(p.external_id)}")
        norm_t = normalize_title(p.title)
        if norm_t:
            keys.append(f"title:{norm_t}")

        existing: DiscoveredPaper | None = None
        for k in keys:
            if k in by_key:
                existing = by_key[k]
                break

        if existing is None:
            ordered.append(p)
            for k in keys:
                by_key[k] = p
        else:
            for src in p.all_sources:
                if src not in existing.all_sources:
                    existing.all_sources.append(src)
            if not existing.abstract and p.abstract:
                existing.abstract = p.abstract
            elif p.abstract and existing.abstract and len(p.abstract) > len(existing.abstract) + 40:
                existing.abstract = p.abstract
            if not existing.pdf_url and p.pdf_url:
                existing.pdf_url = p.pdf_url
            if not existing.paper_url and p.paper_url:
                existing.paper_url = p.paper_url
            if not existing.doi and p.doi:
                existing.doi = p.doi
            if not existing.authors and p.authors:
                existing.authors = p.authors
            if not existing.publication_year and p.publication_year:
                existing.publication_year = p.publication_year
            if p.citation_count is not None and (
                existing.citation_count is None or p.citation_count > existing.citation_count
            ):
                existing.citation_count = p.citation_count
            if not existing.venue and p.venue:
                existing.venue = p.venue
            for k in keys:
                by_key[k] = existing

    return ordered


def rank_papers(query: str, papers: list[DiscoveredPaper]) -> list[DiscoveredPaper]:
    """Rank papers by semantic similarity to query, recency, citation signal, and PDF availability."""
    if not papers:
        return []
    q_vec = local_embed_text(query, dim=512)
    q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))

    for p in papers:
        text = f"{p.title}. {p.abstract or ''}"
        p_vec = local_embed_text(text, dim=512)
        sem = max(0.0, cosine_similarity(q_vec, p_vec))

        t_terms = set(re.findall(r"[a-z0-9]+", p.title.lower()))
        overlap = len(q_terms & t_terms) / max(1, len(q_terms))

        recency = 0.0
        if p.publication_year:
            recency = max(0.0, min(1.0, (p.publication_year - 2015) / 11.0))

        cites = 0.0
        if p.citation_count and p.citation_count > 0:
            cites = min(1.0, (p.citation_count ** 0.5) / 25.0)

        pdf_bonus = 0.06 if p.pdf_url else 0.0
        abs_bonus = 0.08 if p.abstract else 0.0
        p.relevance_score = round(0.50 * sem + 0.22 * overlap + 0.08 * recency + 0.06 * cites + pdf_bonus + abs_bonus, 4)

    return sorted(papers, key=lambda x: x.relevance_score, reverse=True)
