"""Independent external academic literature connectors."""
from app.research.connectors.arxiv import parse_arxiv_feed, search_arxiv, search_arxiv_detailed
from app.research.connectors.base import (
    PEER_REVIEWED_TYPES,
    PREPRINT_TYPES,
    SHARED_CACHE,
    SHARED_RATE_LIMITER,
    DiscoveredPaper,
    ProviderRateLimiter,
    ProviderSearchResult,
    TTLCache,
    clean_whitespace,
    fetch_with_retry,
    infer_peer_reviewed,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
    reconstruct_openalex_abstract,
    strip_jats,
)
from app.research.connectors.crossref import (
    parse_crossref_response,
    search_crossref,
    search_crossref_detailed,
)
from app.research.connectors.openalex import (
    parse_openalex_response,
    search_openalex,
    search_openalex_detailed,
)
from app.research.connectors.semantic_scholar import (
    parse_semantic_scholar_response,
    search_semantic_scholar,
    search_semantic_scholar_detailed,
)

__all__ = [
    "DiscoveredPaper",
    "ProviderSearchResult",
    "ProviderRateLimiter",
    "TTLCache",
    "SHARED_CACHE",
    "SHARED_RATE_LIMITER",
    "PEER_REVIEWED_TYPES",
    "PREPRINT_TYPES",
    "clean_whitespace",
    "strip_jats",
    "normalize_title",
    "normalize_doi",
    "normalize_arxiv_id",
    "reconstruct_openalex_abstract",
    "infer_peer_reviewed",
    "fetch_with_retry",
    "parse_arxiv_feed",
    "search_arxiv",
    "search_arxiv_detailed",
    "parse_crossref_response",
    "search_crossref",
    "search_crossref_detailed",
    "parse_openalex_response",
    "search_openalex",
    "search_openalex_detailed",
    "parse_semantic_scholar_response",
    "search_semantic_scholar",
    "search_semantic_scholar_detailed",
]
