"""Best-effort fallback web search provider when SearXNG is unavailable."""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup

from modelinfo.config import AppSettings
from modelinfo.search.base import SearchHealth, SearchHit, SearchProvider
from modelinfo.search.searxng import SearXNGProvider


class DuckDuckGoLiteProvider:
    """Polite HTML fallback search using DuckDuckGo Lite endpoint."""

    def __init__(self, client: httpx.Client | None = None, timeout: float = 15.0) -> None:
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers={"User-Agent": "benchledger/0.1 (+local research tool)"},
            timeout=timeout,
            follow_redirects=True,
        )

    def healthcheck(self) -> SearchHealth:
        return SearchHealth(
            provider="duckduckgo_lite",
            ok=True,
            status="fallback_ready",
            detail="Best-effort fallback when SEARCH_BASE_URL is unset or unreachable.",
        )

    def search(
        self,
        query: str,
        limit: int = 10,
        time_range: str | None = None,
    ) -> list[SearchHit]:
        del time_range
        try:
            resp = self.client.post(
                "https://lite.duckduckgo.com/lite/",
                data={"q": query},
            )
            if resp.status_code != 200:
                return []
        except httpx.HTTPError:
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        hits: list[SearchHit] = []
        for link in soup.select("a.result-link"):
            href = str(link.get("href") or "").strip()
            if not href.startswith("http"):
                continue
            hits.append(
                SearchHit(
                    title=link.get_text(" ", strip=True),
                    url=href,
                    snippet="",
                    engine="duckduckgo_lite",
                )
            )
            if len(hits) >= limit:
                break
        return hits


def build_search_provider(settings: AppSettings) -> SearchProvider:
    if settings.search_base_url:
        return SearXNGProvider(settings.search_base_url)
    return DuckDuckGoLiteProvider()
