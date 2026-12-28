"""Tests for hardware_profile.yaml, sources.yaml, and settings loading."""

from __future__ import annotations

from modelinfo.config import load_runtime_config
from modelinfo.models import OSType


def test_runtime_config_loads_strix_halo_defaults() -> None:
    cfg = load_runtime_config()

    assert cfg.hardware.profile_id == "strix_halo_128gb"
    assert cfg.hardware.architecture.gpu_target == "gfx1151"
    assert cfg.hardware.architecture.total_unified_ram_gb == 128
    assert cfg.hardware.architecture.node_count == 1
    assert cfg.hardware.os_preferences.primary == OSType.WINDOWS
    assert cfg.hardware.os_preferences.secondary == OSType.LINUX
    assert "balanced_96gb" in cfg.hardware.memory_presets
    assert "max_model_112gb" in cfg.hardware.memory_presets
    assert "linux_dynamic_gtt" in cfg.hardware.memory_presets


def test_sources_config_contains_curated_strix_halo_ecosystem() -> None:
    cfg = load_runtime_config()
    hub_urls = {h.url for h in cfg.sources.strix_hubs}
    assert "https://radeon-arena.com/strix/leaderboard" in hub_urls
    assert "https://strixhalo.wiki/" in hub_urls
    assert "https://strix-halo-toolboxes.com/" in hub_urls
    assert "https://gufo.blog/" in hub_urls

    curated_urls = {c.url for c in cfg.sources.curated_threads}
    assert any("1ytdr0v" in url for url in curated_urls)

    assert "StrixHalo" in cfg.sources.reddit.primary_subreddits
    assert "LocalLLaMA" in cfg.sources.reddit.primary_subreddits

    specialized = set(cfg.sources.github_repos.strix_halo_specialized)
    assert "gufo-org/gufo" in specialized
    assert "jaedync/crucible-strix-halo" in specialized
    assert "hyukudan/strix-halo-engine-lab" in specialized
    assert "Niko1221/Strata" in specialized

    assert "halogen" in cfg.sources.github_keyword_engines
    assert "radiance" in cfg.sources.github_keyword_engines
