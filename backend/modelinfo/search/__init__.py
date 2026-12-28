"""Pluggable search providers (SearXNG primary + best-effort fallback)."""

from modelinfo.search.base import SearchHealth, SearchHit, SearchProvider
from modelinfo.search.fallback import DuckDuckGoLiteProvider, build_search_provider
from modelinfo.search.searxng import SearXNGProvider

__all__ = [
    "DuckDuckGoLiteProvider",
    "SearchHealth",
    "SearchHit",
    "SearchProvider",
    "SearXNGProvider",
    "build_search_provider",
]
