"""Multi-tier Reddit collector: curated mega-threads, SearXNG discovery, .json + nested comments, RSS fallback."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import feedparser
import httpx

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.config import AppSettings, CuratedThreadSource, RedditSourcesConfig
from modelinfo.models import ModelRecord, SourceTrustTier, SourceType
from modelinfo.search.base import SearchProvider


def _flatten_comments(children: list[dict[str, Any]], depth: int = 0, out: list[str] | None = None) -> list[str]:
    if out is None:
        out = []
    for child in children:
        if child.get("kind") != "t1":
            continue
        data = child.get("data") or {}
        body = str(data.get("body") or "").strip()
        if body and body not in ("[deleted]", "[removed]"):
            author = str(data.get("author") or "unknown")
            score = data.get("score")
            prefix = f"{'  ' * min(depth, 4)}[comment u/{author} score={score}]"
            out.append(f"{prefix}\n{body}")
        replies = data.get("replies")
        if isinstance(replies, dict):
            sub_children = (replies.get("data") or {}).get("children") or []
            _flatten_comments(sub_children, depth=depth + 1, out=out)
    return out


def parse_reddit_thread_json(
    payload: list[Any] | dict[str, Any],
    fallback_url: str = "",
) -> tuple[str, str, str | None, str | None]:
    """Extract (title, full_text_with_comments, author, published_at) from Reddit thread JSON."""
    listings = payload if isinstance(payload, list) else [payload]
    title = ""
    author: str | None = None
    published_at: str | None = None
    parts: list[str] = []

    if listings:
        post_children = (listings[0].get("data") or {}).get("children") or []
        if post_children:
            post = post_children[0].get("data") or {}
            title = str(post.get("title") or "")
            author = str(post.get("author") or "") or None
            created = post.get("created_utc")
            if isinstance(created, (int, float)):
                published_at = datetime.fromtimestamp(created, tz=timezone.utc).date().isoformat()
            selftext = str(post.get("selftext") or "").strip()
            parts.append(f"# {title}\nURL: {fallback_url}\nAuthor: u/{author or 'unknown'}\nDate: {published_at or 'unknown'}\n\n{selftext}")

    if len(listings) > 1:
        comment_children = (listings[1].get("data") or {}).get("children") or []
        comments = _flatten_comments(comment_children)
        if comments:
            parts.append("---\n## Comments\n\n" + "\n\n---\n\n".join(comments))

    return title, "\n\n".join(parts).strip(), author, published_at


def _normalize_reddit_json_url(url: str) -> str:
    clean = url.split("?", 1)[0].rstrip("/")
    if not clean.endswith(".json"):
        clean = f"{clean}.json"
    return clean


def _normalize_reddit_rss_url(url: str) -> str:
    clean = url.split("?", 1)[0].rstrip("/").removesuffix(".json")
    if not clean.endswith(".rss"):
        clean = f"{clean}.rss"
    return clean


class RedditCollector:
    """Fetches curated Reddit threads + SearXNG-discovered r/StrixHalo & r/LocalLLaMA threads."""

    def __init__(
        self,
        cache: DiskCache,
        settings: AppSettings,
        search_provider: SearchProvider | None = None,
        client: httpx.Client | None = None,
        request_delay_s: float = 0.0,
    ) -> None:
        self.cache = cache
        self.settings = settings
        self.search_provider = search_provider
        self.request_delay_s = request_delay_s
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers={"User-Agent": settings.reddit_user_agent},
            timeout=20.0,
            follow_redirects=True,
        )
        self._oauth_token: str | None = None

    def _maybe_get_oauth_token(self) -> str | None:
        if self._oauth_token:
            return self._oauth_token
        if not (self.settings.reddit_client_id and self.settings.reddit_client_secret):
            return None
        try:
            resp = self.client.post(
                "https://www.reddit.com/api/v1/access_token",
                auth=(self.settings.reddit_client_id, self.settings.reddit_client_secret),
                data={"grant_type": "client_credentials"},
                headers={"User-Agent": self.settings.reddit_user_agent},
            )
            if resp.status_code == 200:
                token = resp.json().get("access_token")
                if isinstance(token, str):
                    self._oauth_token = token
                    return token
        except (httpx.HTTPError, ValueError):
            return None
        return None

    def _fetch_thread(
        self,
        url: str,
        trust_tier: SourceTrustTier,
        refresh: bool = False,
        notes: str | None = None,
    ) -> tuple[CollectedDocument | None, str | None]:
        cache_key = f"reddit:{url}"
        if not refresh:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return (
                    CollectedDocument(
                        url=url,
                        source_type=SourceType.REDDIT,
                        source_trust_tier=trust_tier,
                        title=str(cached.metadata.get("title") or ""),
                        author=cached.metadata.get("author"),
                        published_at=cached.metadata.get("published_at"),
                        text=cached.body,
                        raw_cache_path=cached.path,
                        content_hash=cached.content_hash,
                        metadata={"notes": notes or "", "cached": True},
                    ),
                    None,
                )

        if self.request_delay_s > 0:
            time.sleep(self.request_delay_s)

        json_url = _normalize_reddit_json_url(url)
        headers = {"User-Agent": self.settings.reddit_user_agent}
        token = self._maybe_get_oauth_token()
        if token and "www.reddit.com" in json_url:
            json_url = json_url.replace("www.reddit.com", "oauth.reddit.com")
            headers["Authorization"] = f"Bearer {token}"

        try:
            resp = self.client.get(json_url, headers=headers)
            if resp.status_code == 200:
                payload = resp.json()
                title, text, author, published_at = parse_reddit_thread_json(payload, fallback_url=url)
                saved = self.cache.set(
                    cache_key,
                    url,
                    text,
                    content_type="text/markdown",
                    metadata={"title": title, "author": author, "published_at": published_at},
                )
                return (
                    CollectedDocument(
                        url=url,
                        source_type=SourceType.REDDIT,
                        source_trust_tier=trust_tier,
                        title=title,
                        author=author,
                        published_at=published_at,
                        text=text,
                        raw_cache_path=saved.path,
                        content_hash=saved.content_hash,
                        metadata={"notes": notes or "", "via": "json"},
                    ),
                    None,
                )
            if resp.status_code in (403, 429):
                # Fallback to .rss
                rss_url = _normalize_reddit_rss_url(url)
                rss_resp = self.client.get(rss_url, headers={"User-Agent": self.settings.reddit_user_agent})
                if rss_resp.status_code == 200:
                    parsed = feedparser.parse(rss_resp.text)
                    entries_text = "\n\n---\n\n".join(
                        f"### {e.get('title', '')}\n{e.get('summary', '')}" for e in parsed.entries
                    )
                    feed_title = str(parsed.feed.get("title") or url)
                    saved = self.cache.set(
                        cache_key,
                        url,
                        entries_text,
                        content_type="text/markdown",
                        metadata={"title": feed_title},
                    )
                    return (
                        CollectedDocument(
                            url=url,
                            source_type=SourceType.REDDIT,
                            source_trust_tier=trust_tier,
                            title=feed_title,
                            text=entries_text,
                            raw_cache_path=saved.path,
                            content_hash=saved.content_hash,
                            metadata={"notes": notes or "", "via": "rss_fallback"},
                        ),
                        f"Reddit JSON returned HTTP {resp.status_code} for {url}; used RSS fallback.",
                    )
            return None, f"Reddit fetch returned HTTP {resp.status_code} for {url}."
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            return None, f"Reddit fetch failed for {url}: {type(exc).__name__}"

    def collect(
        self,
        model: ModelRecord,
        reddit_cfg: RedditSourcesConfig,
        curated_threads: list[CuratedThreadSource],
        refresh: bool = False,
        max_discovered: int = 8,
    ) -> tuple[list[CollectedDocument], list[str], int]:
        docs: list[CollectedDocument] = []
        warnings: list[str] = []
        queries_run = 0
        seen_urls: set[str] = set()

        # 1. Always fetch curated verified mega-threads (e.g. r/StrixHalo 1ytdr0v)
        for thread in curated_threads:
            if thread.source_type != SourceType.REDDIT:
                continue
            seen_urls.add(thread.url.rstrip("/").lower())
            doc, warn = self._fetch_thread(
                thread.url,
                trust_tier=thread.trust_tier,
                refresh=refresh,
                notes=thread.notes,
            )
            if warn:
                warnings.append(warn)
            if doc:
                docs.append(doc)

        # 2. Discover new threads via SearchProvider (SearXNG)
        if self.search_provider is not None:
            model_term = model.display_name
            discovered: list[tuple[str, str, str, str | None]] = []
            for sub in reddit_cfg.primary_subreddits:
                queries_run += 1
                try:
                    hits = self.search_provider.search(
                        f'site:reddit.com/r/{sub} "{model_term}"',
                        limit=max_discovered,
                    )
                except httpx.HTTPError as exc:
                    warnings.append(f"Reddit search via provider failed for r/{sub}: {type(exc).__name__}")
                    continue
                for hit in hits:
                    norm = hit.url.rstrip("/").lower()
                    if "reddit.com/r/" in norm and "/comments/" in norm and norm not in seen_urls:
                        seen_urls.add(norm)
                        discovered.append((hit.url, hit.title, hit.snippet, hit.published_at))

            # Extra Windows-focused Reddit discovery query for dual-boot parity
            queries_run += 1
            try:
                win_hits = self.search_provider.search(
                    f'site:reddit.com/r/StrixHalo Windows "{model_term}"',
                    limit=4,
                )
                for hit in win_hits:
                    norm = hit.url.rstrip("/").lower()
                    if "reddit.com/r/" in norm and "/comments/" in norm and norm not in seen_urls:
                        seen_urls.add(norm)
                        discovered.append((hit.url, hit.title, hit.snippet, hit.published_at))
            except httpx.HTTPError as exc:
                warnings.append(f"Reddit Windows search failed: {type(exc).__name__}")

            for url, hit_title, hit_snippet, hit_pub in discovered[:max_discovered]:
                doc, warn = self._fetch_thread(
                    url,
                    trust_tier=SourceTrustTier.COMMUNITY_MEASURED,
                    refresh=refresh,
                )
                if warn:
                    warnings.append(warn)
                if doc:
                    docs.append(doc)
                elif hit_snippet or hit_title:
                    # Retain SearXNG snippet when Reddit blocks direct thread fetches
                    docs.append(
                        CollectedDocument(
                            url=url,
                            source_type=SourceType.REDDIT,
                            source_trust_tier=SourceTrustTier.COMMUNITY_MEASURED,
                            title=hit_title,
                            published_at=hit_pub,
                            text=f"# {hit_title}\n\n{hit_snippet}".strip(),
                            metadata={"via": "searxng_snippet_fallback"},
                        )
                    )

        return docs, warnings, queries_run
