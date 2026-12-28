"""Orchestrates multi-source discovery, caching, and source persistence in SQLite."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.collectors.feeds import FeedsCollector
from modelinfo.collectors.github import GitHubCollector
from modelinfo.collectors.gufo_loom import GufoCollector, LoomCollector
from modelinfo.collectors.halogen_arena import HalogenCollector, RadeonArenaCollector
from modelinfo.collectors.reddit import RedditCollector
from modelinfo.collectors.strix_benchmarks import StrixBenchmarksCollector
from modelinfo.collectors.strix_hubs import StrixHubsCollector
from modelinfo.collectors.webpage import WebPageFetcher, extract_clean_text
from modelinfo.config import RuntimeConfig
from modelinfo.db import Database
from modelinfo.extractor.llm_client import LLMExtractor
from modelinfo.models import BenchmarkEntry, ModelRecord, SourceRecord, SourceTrustTier, SourceType
from modelinfo.search import SearchProvider, build_search_provider


class CollectionResult(BaseModel):
    documents: list[CollectedDocument] = Field(default_factory=list)
    pre_extracted_entries: list[BenchmarkEntry] = Field(default_factory=list)
    providers_status: dict[str, Any] = Field(default_factory=dict)
    queries_executed: int = 0
    warnings: list[str] = Field(default_factory=list)


def persist_documents(db: Database, documents: list[CollectedDocument]) -> dict[str, int]:
    """Upsert collected documents into sources + FTS5 and return {url: source_id}."""
    url_to_id: dict[str, int] = {}
    for doc in documents:
        excerpt = doc.text[:2000] if doc.text else ""
        src_id = db.upsert_source(
            SourceRecord(
                url=doc.url,
                source_type=doc.source_type,
                source_trust_tier=doc.source_trust_tier,
                title=doc.title or None,
                author=doc.author,
                published_at=doc.published_at,
                raw_cache_path=doc.raw_cache_path,
                content_hash=doc.content_hash,
            ),
            excerpt=excerpt,
        )
        url_to_id[doc.url] = src_id
    return url_to_id


def collect_for_model(
    model: ModelRecord,
    cfg: RuntimeConfig,
    db: Database,
    refresh: bool = False,
    search_provider: SearchProvider | None = None,
) -> CollectionResult:
    """Run all configured collectors with fault isolation (one failing source never aborts the run)."""
    cache = DiskCache(cfg.settings.modelinfo_cache_dir)
    provider = search_provider or build_search_provider(cfg.settings)

    all_docs: list[CollectedDocument] = []
    pre_extracted: list[BenchmarkEntry] = []
    warnings: list[str] = []
    providers_status: dict[str, Any] = {}
    queries_executed = 0

    # 0. First-class deterministic collectors: Gufo & Loom official benchmarks
    gufo_docs, gufo_entries, gufo_warns = GufoCollector(cache=cache).collect(model, refresh=refresh)
    all_docs.extend(gufo_docs)
    pre_extracted.extend(gufo_entries)
    warnings.extend(gufo_warns)
    providers_status["gufo"] = {"docs": len(gufo_docs), "entries": len(gufo_entries), "warnings": len(gufo_warns)}

    loom_docs, loom_entries, loom_warns = LoomCollector(cache=cache).collect(model, refresh=refresh)
    all_docs.extend(loom_docs)
    pre_extracted.extend(loom_entries)
    warnings.extend(loom_warns)
    providers_status["loom"] = {"docs": len(loom_docs), "entries": len(loom_entries), "warnings": len(loom_warns)}

    halogen_docs, halogen_entries, halogen_warns = HalogenCollector(cache=cache).collect(model, refresh=refresh)
    all_docs.extend(halogen_docs)
    pre_extracted.extend(halogen_entries)
    warnings.extend(halogen_warns)
    providers_status["halogen"] = {"docs": len(halogen_docs), "entries": len(halogen_entries), "warnings": len(halogen_warns)}

    arena_docs, arena_entries, arena_warns = RadeonArenaCollector(cache=cache).collect(model, refresh=refresh)
    all_docs.extend(arena_docs)
    pre_extracted.extend(arena_entries)
    warnings.extend(arena_warns)
    providers_status["radeon_arena"] = {"docs": len(arena_docs), "entries": len(arena_entries), "warnings": len(arena_warns)}

    sb_docs, sb_entries, sb_warns = StrixBenchmarksCollector(
        cache=cache,
        github_token=cfg.settings.github_token,
    ).collect(model, refresh=refresh)
    all_docs.extend(sb_docs)
    pre_extracted.extend(sb_entries)
    warnings.extend(sb_warns)
    providers_status["strix_benchmarks"] = {"docs": len(sb_docs), "entries": len(sb_entries), "warnings": len(sb_warns)}

    # 1. Search healthcheck + query pack discovery (fetch real page text for top hits)
    search_health = provider.healthcheck()
    providers_status["search"] = search_health.model_dump()
    if search_health.ok:
        page_fetcher = WebPageFetcher(cache=cache)
        seen_web_urls: set[str] = set()
        fetched_pages = 0
        fetched_windows_pages = 0
        _win_markers = ("windows", "vulkan", "lm studio", "lemonade", "adrenalin", "win11")
        queries_to_run = [template.format(model=model.display_name) for template in cfg.sources.query_packs]
        extra_llm_queries: list[str] = []
        if cfg.settings.llm_search_expansion:
            extra_llm_queries = LLMExtractor(cfg.settings).expand_search_queries(
                model, cache=cache, refresh=refresh
            )
            seen_q = {q.lower() for q in queries_to_run}
            for eq in extra_llm_queries:
                if eq.lower() not in seen_q:
                    seen_q.add(eq.lower())
                    queries_to_run.append(eq)
        providers_status["llm_search_queries"] = extra_llm_queries

        for query in queries_to_run:
            queries_executed += 1
            try:
                hits = provider.search(query, limit=6)
                for hit in hits:
                    if hit.url in seen_web_urls or "reddit.com" in hit.url.lower():
                        continue
                    seen_web_urls.add(hit.url)
                    text = f"{hit.title}\n{hit.snippet}".strip()
                    cache_path: str | None = None
                    content_hash: str | None = None
                    skip_ext = hit.url.lower().endswith((".pdf", ".mp4", ".png", ".jpg", ".zip"))
                    blob_low = f"{query} {hit.title} {hit.snippet}".lower()
                    is_win_hit = any(m in blob_low for m in _win_markers)
                    can_fetch = (fetched_pages < 6) or (is_win_hit and fetched_windows_pages < 4)
                    if can_fetch and not skip_ext and "youtube.com" not in hit.url.lower():
                        try:
                            html, cache_path, content_hash = page_fetcher.fetch_html(hit.url, refresh=refresh)
                            _, cleaned = extract_clean_text(html, url=hit.url)
                            if len(cleaned) > 120:
                                text = cleaned[:15000]
                                if fetched_pages < 6:
                                    fetched_pages += 1
                                else:
                                    fetched_windows_pages += 1
                        except Exception:
                            pass
                    all_docs.append(
                        CollectedDocument(
                            url=hit.url,
                            source_type=SourceType.SEARXNG_WEB,
                            source_trust_tier=SourceTrustTier.COMMUNITY_MEASURED,
                            title=hit.title,
                            published_at=hit.published_at,
                            text=text,
                            raw_cache_path=cache_path,
                            content_hash=content_hash,
                            metadata={"query": query, "search_engine": hit.engine},
                        )
                    )
            except Exception as exc:  # pragma: no cover - defensive fault isolation
                warnings.append(f"Search query failed: {type(exc).__name__}")
    else:
        warnings.append(f"Search degraded ({search_health.status}): {search_health.detail}")

    # 2. Strix Halo hubs & leaderboards
    hubs_collector = StrixHubsCollector(cache=cache)
    hub_docs, hub_warns = hubs_collector.collect(cfg.sources.strix_hubs, model=model, refresh=refresh)
    all_docs.extend(hub_docs)
    warnings.extend(hub_warns)
    providers_status["strix_hubs"] = {"docs": len(hub_docs), "warnings": len(hub_warns)}

    # 3. Reddit curated mega-threads + discovered threads
    reddit_collector = RedditCollector(
        cache=cache,
        settings=cfg.settings,
        search_provider=provider if search_health.ok else None,
    )
    rd_docs, rd_warns, rd_queries = reddit_collector.collect(
        model=model,
        reddit_cfg=cfg.sources.reddit,
        curated_threads=cfg.sources.curated_threads,
        refresh=refresh,
    )
    all_docs.extend(rd_docs)
    warnings.extend(rd_warns)
    queries_executed += rd_queries
    providers_status["reddit"] = {"docs": len(rd_docs), "warnings": len(rd_warns)}

    # 4. GitHub repos, issues, releases & halogen/radiance keyword discovery
    gh_collector = GitHubCollector(cache=cache, github_token=cfg.settings.github_token)
    gh_docs, gh_warns, gh_queries = gh_collector.collect(
        model=model,
        repos_cfg=cfg.sources.github_repos,
        keyword_engines=cfg.sources.github_keyword_engines,
        refresh=refresh,
    )
    all_docs.extend(gh_docs)
    warnings.extend(gh_warns)
    queries_executed += gh_queries
    providers_status["github"] = {"docs": len(gh_docs), "warnings": len(gh_warns)}

    # 5. Engine blogs / RSS feeds
    feeds_collector = FeedsCollector(cache=cache)
    feed_docs, feed_warns = feeds_collector.collect(cfg.sources.rss_feeds, model=model, refresh=refresh)
    all_docs.extend(feed_docs)
    warnings.extend(feed_warns)
    providers_status["rss_feeds"] = {"docs": len(feed_docs), "warnings": len(feed_warns)}

    url_to_id = persist_documents(db, all_docs)
    resolved_pre = [
        e.model_copy(update={"source_id": url_to_id.get(e.source_url or "")})
        for e in pre_extracted
    ]

    return CollectionResult(
        documents=all_docs,
        pre_extracted_entries=resolved_pre,
        providers_status=providers_status,
        queries_executed=queries_executed,
        warnings=warnings,
    )
