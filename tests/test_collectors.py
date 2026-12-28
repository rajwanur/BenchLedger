"""Unit tests for cache, SearXNG provider, Strix Halo hubs, Reddit, GitHub, RSS, and orchestrator."""

from __future__ import annotations

import base64
from pathlib import Path

import httpx
import respx

from modelinfo.cache import DiskCache
from modelinfo.collectors.feeds import FeedsCollector
from modelinfo.collectors.github import GitHubCollector
from modelinfo.collectors.orchestrator import collect_for_model
from modelinfo.collectors.reddit import RedditCollector, parse_reddit_thread_json
from modelinfo.collectors.strix_hubs import StrixHubsCollector, parse_html_tables
from modelinfo.config import (
    AppSettings,
    GitHubReposConfig,
    RSSFeedSource,
    RedditSourcesConfig,
    StrixHubSource,
    load_runtime_config,
)
from modelinfo.db import Database
from modelinfo.models import ModelArchitecture, ModelRecord, SourceTrustTier
from modelinfo.search.base import SearchHealth, SearchHit
from modelinfo.search.searxng import SearXNGProvider


def _demo_model() -> ModelRecord:
    return ModelRecord(
        hf_repo_id="org/Muse-Glimmer-30B",
        display_name="Muse-Glimmer-30B",
        aliases=["Muse-Glimmer-30B", "Muse Glimmer 30B"],
        architecture=ModelArchitecture.DENSE,
        total_params_b=30.0,
        active_params_b=30.0,
    )


def test_disk_cache_roundtrip_and_expiry(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache", default_ttl_hours=24.0)
    assert cache.get("missing") is None
    saved = cache.set("k1", "https://example.com", "hello world", metadata={"title": "Test"})
    assert Path(saved.path).is_file()
    loaded = cache.get("k1")
    assert loaded is not None
    assert loaded.body == "hello world"
    assert loaded.metadata["title"] == "Test"


@respx.mock
def test_searxng_health_and_search() -> None:
    respx.get("http://searx.local/search", params={"q": "strix halo", "format": "json"}).mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Strix Halo Guide",
                        "url": "https://example.com/guide",
                        "content": "Fast benchmarks",
                        "engine": "duckduckgo",
                    }
                ]
            },
        )
    )
    provider = SearXNGProvider("http://searx.local")
    health = provider.healthcheck()
    assert health.ok is True
    assert health.status == "ok"

    hits = provider.search("strix halo", limit=5)
    assert len(hits) == 1
    assert hits[0].url == "https://example.com/guide"

    # JSON disabled error
    respx.get("http://searx-nojson.local/search", params={"q": "strix halo", "format": "json"}).mock(
        return_value=httpx.Response(403, text="Forbidden")
    )
    bad = SearXNGProvider("http://searx-nojson.local").healthcheck()
    assert bad.ok is False
    assert bad.status == "json_disabled"
    assert "settings.yml" in bad.detail


@respx.mock
def test_strix_hubs_html_table_parser(tmp_path: Path) -> None:
    html = """
    <html><head><title>Radeon Arena Leaderboard</title></head><body>
    <table>
      <thead><tr><th>Model</th><th>Engine</th><th>OS</th><th>Quant</th><th>TG</th></tr></thead>
      <tbody>
        <tr><td>Muse-Glimmer-30B</td><td>Gufo</td><td>Linux</td><td>Q4_K_M</td><td>70 t/s</td></tr>
        <tr><td>Other-7B</td><td>llama.cpp</td><td>Windows</td><td>Q8_0</td><td>40 t/s</td></tr>
      </tbody>
    </table>
    </body></html>
    """
    rows = parse_html_tables(html)
    assert len(rows) == 2
    assert rows[0]["Engine"] == "Gufo"

    respx.get("https://radeon-arena.com/strix/leaderboard").mock(
        return_value=httpx.Response(200, text=html)
    )
    collector = StrixHubsCollector(DiskCache(tmp_path / "cache"))
    docs, warns = collector.collect(
        [StrixHubSource(name="radeon_arena", url="https://radeon-arena.com/strix/leaderboard", trust_tier=SourceTrustTier.LEADERBOARD)],
        model=_demo_model(),
    )
    assert not warns
    assert len(docs) == 1
    assert len(docs[0].tables) == 1
    assert docs[0].metadata["model_mentioned"] is True


def test_parse_reddit_thread_json_nested_comments() -> None:
    payload = [
        {
            "data": {
                "children": [
                    {
                        "kind": "t3",
                        "data": {
                            "title": "My Strix Halo models & speeds",
                            "author": "halouser",
                            "created_utc": 1766620800,
                            "selftext": "Muse-Glimmer-30B gets 17 tok/s vanilla on Windows Vulkan.",
                        },
                    }
                ]
            }
        },
        {
            "data": {
                "children": [
                    {
                        "kind": "t1",
                        "data": {
                            "author": "dflashfan",
                            "score": 42,
                            "body": "With 4-bit + DFlash 2 I hit 70 tok/s on Linux ROCm.",
                            "replies": {
                                "data": {
                                    "children": [
                                        {
                                            "kind": "t1",
                                            "data": {
                                                "author": "op_reply",
                                                "score": 12,
                                                "body": "Good tip, adding Samsung 9100 Pro SSD streaming notes.",
                                            },
                                        }
                                    ]
                                }
                            },
                        },
                    }
                ]
            }
        },
    ]
    title, text, author, published = parse_reddit_thread_json(payload, "https://www.reddit.com/r/StrixHalo/comments/1ytdr0v/")
    assert title == "My Strix Halo models & speeds"
    assert author == "halouser"
    assert published is not None
    assert "DFlash 2" in text
    assert "Samsung 9100 Pro" in text


@respx.mock
def test_reddit_rss_fallback_on_403(tmp_path: Path) -> None:
    url = "https://www.reddit.com/r/StrixHalo/comments/abc123/test_post"
    respx.get(f"{url}.json").mock(return_value=httpx.Response(403, text="blocked"))
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>r/StrixHalo test</title>
      <entry><title>Test Post</title><summary>Muse-Glimmer-30B 17 tok/s Vulkan</summary></entry>
    </feed>"""
    respx.get(f"{url}.rss").mock(return_value=httpx.Response(200, text=rss_xml))

    collector = RedditCollector(DiskCache(tmp_path / "cache"), AppSettings())
    doc, warn = collector._fetch_thread(url, SourceTrustTier.VERIFIED_CURATED)
    assert doc is not None
    assert warn is not None and "RSS fallback" in warn
    assert "17 tok/s" in doc.text


@respx.mock
def test_github_and_feeds_collectors(tmp_path: Path) -> None:
    readme_b64 = base64.b64encode(b"# Gufo\nMuse-Glimmer-30B hits 70 t/s with DFlash 2.").decode()
    respx.get("https://api.github.com/repos/gufo-org/gufo/readme").mock(
        return_value=httpx.Response(
            200,
            json={"content": readme_b64, "html_url": "https://github.com/gufo-org/gufo/blob/main/README.md"},
        )
    )
    respx.get("https://api.github.com/repos/gufo-org/gufo/releases/latest").mock(
        return_value=httpx.Response(404)
    )
    respx.get("https://api.github.com/search/issues").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    respx.get("https://api.github.com/search/repositories").mock(
        return_value=httpx.Response(
            200,
            json={"items": [{"full_name": "org/halogen", "html_url": "https://github.com/org/halogen", "description": "Strix Halo flash engine"}]},
        )
    )

    gh = GitHubCollector(DiskCache(tmp_path / "cache"))
    docs, warns, queries = gh.collect(
        _demo_model(),
        GitHubReposConfig(strix_halo_specialized=["gufo-org/gufo"], general_engines=[]),
        keyword_engines=["halogen"],
    )
    assert not warns
    assert queries == 2
    assert len(docs) == 2

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Gufo Blog</title>
      <item><title>Muse-Glimmer-30B on Strix Halo</title><link>https://gufo.blog/post1</link><description>70 tok/s Linux ROCm</description></item>
    </channel></rss>"""
    respx.get("https://gufo.blog/rss.xml").mock(return_value=httpx.Response(200, text=rss_xml))
    fc = FeedsCollector(DiskCache(tmp_path / "cache"))
    fdocs, fwarns = fc.collect([RSSFeedSource(name="gufo_blog", url="https://gufo.blog/rss.xml")], _demo_model())
    assert not fwarns
    assert len(fdocs) == 1
    assert fdocs[0].url == "https://gufo.blog/post1"


class _FakeSearch:
    def healthcheck(self) -> SearchHealth:
        return SearchHealth(provider="fake", ok=True, status="ok", detail="ok")

    def search(self, query: str, limit: int = 10, time_range: str | None = None) -> list[SearchHit]:
        return [SearchHit(title="Hit", url="https://example.org/bench", snippet=f"for {query}", engine="fake")]


@respx.mock
def test_orchestrator_isolates_failures(tmp_path: Path) -> None:
    cfg = load_runtime_config()
    cfg.settings = cfg.settings.model_copy(
        update={
            "modelinfo_cache_dir": tmp_path / "cache",
            "modelinfo_db_path": tmp_path / "db.sqlite",
            "llm_search_expansion": False,
        }
    )
    # Fail all remote HTTP calls to prove fault isolation still saves search hits
    respx.route().mock(return_value=httpx.Response(503))

    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()
    model = _demo_model()
    model.id = db.upsert_model(model)

    result = collect_for_model(model, cfg, db, search_provider=_FakeSearch())
    assert result.providers_status["search"]["ok"] is True
    assert any(d.url == "https://example.org/bench" for d in result.documents)
    assert len(result.warnings) >= 1
    assert db.get_source_by_url("https://example.org/bench") is not None


@respx.mock
def test_github_collector_follows_linked_model_and_strix_docs(tmp_path: Path) -> None:
    readme_md = "\n".join(
        [
            "# Strata",
            "- [NemoChonk guide](docs/NEMOCHONK.md)",
            "- [Strix Halo Linux](docs/STRIX_HALO.md)",
            "- [Strix Halo Windows](docs/STRIX_HALO_WINDOWS.md)",
            "- [Unrelated guide](docs/OTHER_MODEL.md)",
        ]
    )
    respx.get("https://api.github.com/repos/Niko1221/Strata/readme").mock(
        return_value=httpx.Response(
            200,
            json={
                "content": base64.b64encode(readme_md.encode("utf-8")).decode("ascii"),
                "html_url": "https://github.com/Niko1221/Strata/blob/main/README.md",
            },
        )
    )
    respx.get("https://api.github.com/repos/Niko1221/Strata/releases/latest").mock(
        return_value=httpx.Response(404)
    )
    respx.get("https://raw.githubusercontent.com/Niko1221/Strata/HEAD/docs/NEMOCHONK.md").mock(
        return_value=httpx.Response(200, text="# NemoChonk Nano\nRTX 3090 benchmarks only.")
    )
    respx.get("https://raw.githubusercontent.com/Niko1221/Strata/HEAD/docs/STRIX_HALO.md").mock(
        return_value=httpx.Response(200, text="# Strix Halo Linux\nUD-Q4_K_XL 50 tok/s.")
    )
    respx.get("https://raw.githubusercontent.com/Niko1221/Strata/HEAD/docs/STRIX_HALO_WINDOWS.md").mock(
        return_value=httpx.Response(200, text="# Strix Halo Windows\nIQ3_S 44 tok/s.")
    )
    respx.get("https://api.github.com/search/issues").mock(
        return_value=httpx.Response(200, json={"items": []})
    )

    model = ModelRecord(
        hf_repo_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        display_name="NemoChonk-Nano-95B-A7B-Preview",
        aliases=["NemoChonk Nano", "NemoChonk-Nano-95B-A7B-Preview"],
    )
    gh = GitHubCollector(DiskCache(tmp_path / "cache"))
    docs, warns, _ = gh.collect(
        model,
        GitHubReposConfig(strix_halo_specialized=["Niko1221/Strata"], general_engines=[]),
        keyword_engines=[],
    )
    assert not warns
    urls = {d.url for d in docs}
    assert "https://github.com/Niko1221/Strata/blob/main/docs/NEMOCHONK.md" in urls
    assert "https://github.com/Niko1221/Strata/blob/main/docs/STRIX_HALO.md" in urls
    assert "https://github.com/Niko1221/Strata/blob/main/docs/STRIX_HALO_WINDOWS.md" in urls
    assert "https://github.com/Niko1221/Strata/blob/main/docs/OTHER_MODEL.md" not in urls
