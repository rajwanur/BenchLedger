"""RSS/Atom feed collector for inference engine blogs and announcements."""

from __future__ import annotations

import feedparser
import httpx

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.config import RSSFeedSource
from modelinfo.models import ModelRecord, SourceType


class FeedsCollector:
    """Fetches RSS/Atom feeds and keeps entries mentioning the model or Strix Halo."""

    def __init__(
        self,
        cache: DiskCache,
        client: httpx.Client | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.cache = cache
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers={"User-Agent": "benchledger/0.1"},
            timeout=timeout,
            follow_redirects=True,
        )

    def collect(
        self,
        feeds: list[RSSFeedSource],
        model: ModelRecord,
        refresh: bool = False,
        max_entries_per_feed: int = 5,
    ) -> tuple[list[CollectedDocument], list[str]]:
        docs: list[CollectedDocument] = []
        warnings: list[str] = []
        keywords = [a.lower() for a in (model.aliases or [model.display_name]) if len(a) >= 3]
        keywords.extend(["strix halo", "gfx1151", "dflash"])

        for feed in feeds:
            cache_key = f"rss:{feed.url}"
            xml_text = ""
            cache_path = ""
            content_hash = ""
            if not refresh:
                cached = self.cache.get(cache_key)
                if cached is not None:
                    xml_text = cached.body
                    cache_path = cached.path
                    content_hash = cached.content_hash

            if not xml_text:
                try:
                    resp = self.client.get(feed.url)
                    if resp.status_code != 200:
                        warnings.append(f"RSS feed '{feed.name}' returned HTTP {resp.status_code}.")
                        continue
                    saved = self.cache.set(cache_key, feed.url, resp.text, content_type="application/xml")
                    xml_text = saved.body
                    cache_path = saved.path
                    content_hash = saved.content_hash
                except httpx.HTTPError as exc:
                    warnings.append(f"RSS feed '{feed.name}' unreachable: {type(exc).__name__}")
                    continue

            parsed = feedparser.parse(xml_text)
            matched = 0
            for entry in parsed.entries:
                title = str(entry.get("title") or "")
                summary = str(entry.get("summary") or "")
                link = str(entry.get("link") or feed.url)
                blob = f"{title} {summary}".lower()
                if not any(kw in blob for kw in keywords):
                    continue
                pub = entry.get("published") or entry.get("updated")
                docs.append(
                    CollectedDocument(
                        url=link,
                        source_type=SourceType.BLOG,
                        source_trust_tier=feed.trust_tier,
                        title=title,
                        published_at=str(pub)[:10] if pub else None,
                        text=f"# {title}\n\n{summary}",
                        raw_cache_path=cache_path,
                        content_hash=content_hash,
                        metadata={"feed_name": feed.name},
                    )
                )
                matched += 1
                if matched >= max_entries_per_feed:
                    break

        return docs, warnings
