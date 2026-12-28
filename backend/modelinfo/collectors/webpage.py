"""Polite webpage fetcher with DiskCache, trafilatura extraction, and BeautifulSoup fallback."""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup

from modelinfo.cache import DiskCache

try:
    import trafilatura
except ImportError:  # pragma: no cover - optional dependency
    trafilatura = None  # type: ignore[assignment]


def extract_clean_text(html: str, url: str = "") -> tuple[str, str]:
    """Return (title, cleaned_text) from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    if trafilatura is not None:
        extracted = trafilatura.extract(
            html,
            url=url or None,
            include_tables=True,
            include_formatting=True,
            output_format="markdown",
        )
        if extracted and extracted.strip():
            return title, extracted.strip()

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return title, text


class WebPageFetcher:
    """Fetches arbitrary web pages with URL-hashed disk caching."""

    def __init__(
        self,
        cache: DiskCache,
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.cache = cache
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers={"User-Agent": "benchledger/0.1 (+local Strix Halo research tool)"},
            timeout=timeout,
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def fetch_html(self, url: str, refresh: bool = False) -> tuple[str, str, str]:
        """Return (html, cache_path, content_hash)."""
        cache_key = f"html:{url}"
        if not refresh:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached.body, cached.path, cached.content_hash

        resp = self.client.get(url)
        resp.raise_for_status()
        saved = self.cache.set(cache_key, url, resp.text, content_type="text/html")
        return resp.text, saved.path, saved.content_hash
