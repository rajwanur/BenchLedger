"""Local Docker SearXNG JSON search adapter."""

from __future__ import annotations

from urllib.parse import urlparse

import httpx

from modelinfo.search.base import SearchHealth, SearchHit


def _mask_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host.startswith(("192.168.", "10.", "172.")):
        return f"private-LAN ({parsed.scheme})"
    if host in ("localhost", "127.0.0.1"):
        return f"localhost:{parsed.port or ''}"
    return host or "unconfigured"


class SearXNGProvider:
    """Queries a self-hosted SearXNG instance via /search?format=json."""

    def __init__(
        self,
        base_url: str,
        client: httpx.Client | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers={"User-Agent": "benchledger/0.1"},
            timeout=timeout,
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def healthcheck(self) -> SearchHealth:
        if not self.base_url:
            return SearchHealth(
                provider="searxng",
                ok=False,
                status="unconfigured",
                detail="SEARCH_BASE_URL is not set in .env.",
            )
        masked = _mask_url(self.base_url)
        try:
            resp = self.client.get(
                f"{self.base_url}/search",
                params={"q": "strix halo", "format": "json"},
            )
        except httpx.HTTPError as exc:
            return SearchHealth(
                provider="searxng",
                ok=False,
                status="unreachable",
                detail=f"Cannot reach SearXNG ({masked}): {type(exc).__name__}",
            )

        if resp.status_code in (400, 403):
            return SearchHealth(
                provider="searxng",
                ok=False,
                status="json_disabled",
                detail=(
                    f"SearXNG ({masked}) returned HTTP {resp.status_code}. "
                    "Ensure 'json' is listed under search.formats in settings.yml."
                ),
            )
        if resp.status_code != 200:
            return SearchHealth(
                provider="searxng",
                ok=False,
                status=f"http_{resp.status_code}",
                detail=f"SearXNG ({masked}) returned HTTP {resp.status_code}.",
            )
        try:
            data = resp.json()
        except ValueError:
            return SearchHealth(
                provider="searxng",
                ok=False,
                status="invalid_json",
                detail=(
                    f"SearXNG ({masked}) returned non-JSON body. "
                    "Ensure format=json is enabled in settings.yml."
                ),
            )
        if not isinstance(data.get("results"), list):
            return SearchHealth(
                provider="searxng",
                ok=False,
                status="unexpected_schema",
                detail=f"SearXNG ({masked}) JSON missing 'results' list.",
            )
        return SearchHealth(
            provider="searxng",
            ok=True,
            status="ok",
            detail=f"Connected to SearXNG ({masked}); {len(data['results'])} sample results.",
        )

    def search(
        self,
        query: str,
        limit: int = 10,
        time_range: str | None = None,
    ) -> list[SearchHit]:
        if not self.base_url:
            return []
        params: dict[str, str] = {"q": query, "format": "json"}
        if time_range:
            params["time_range"] = time_range
        resp = self.client.get(f"{self.base_url}/search", params=params)
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results") or []
        hits: list[SearchHit] = []
        for item in results[:limit]:
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            engines = item.get("engines") or []
            engine_name = str(item.get("engine") or (engines[0] if engines else "searxng"))
            hits.append(
                SearchHit(
                    title=str(item.get("title") or ""),
                    url=url,
                    snippet=str(item.get("content") or ""),
                    engine=engine_name,
                    published_at=item.get("publishedDate") if isinstance(item.get("publishedDate"), str) else None,
                )
            )
        return hits
