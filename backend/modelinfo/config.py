"""Environment settings and YAML config loaders for BenchLedger."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from modelinfo.models import OSType, SourceTrustTier, SourceType


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing config/hardware_profile.yaml."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(start.resolve())
    candidates.append(Path(__file__).resolve())
    candidates.append(Path.cwd().resolve())

    for base in candidates:
        current = base if base.is_dir() else base.parent
        for directory in (current, *current.parents):
            if (directory / "config" / "hardware_profile.yaml").is_file():
                return directory
    return Path.cwd().resolve()


class ArchitectureConfig(BaseModel):
    gpu_target: str
    family: str
    total_unified_ram_gb: float
    node_count: int = 1
    est_bandwidth_gb_s_low: float
    est_bandwidth_gb_s_high: float
    est_bandwidth_gb_s_typical: float


class MemoryPresetConfig(BaseModel):
    uma_vram_gb: float
    os_system_reserve_gb: float


class StorageContextConfig(BaseModel):
    primary_library: str = "network_nas"
    fast_local: str = "local_nvme_ssd"
    local_ssd_recommended_min_gb: float = 50.0
    ssd_streaming_threshold_gb: float = 112.0


class OSPreferencesConfig(BaseModel):
    primary: OSType = OSType.WINDOWS
    secondary: OSType = OSType.LINUX
    windows_preference_bonus: float = 0.15
    dual_boot_recommend_threshold_pct: float = 20.0


class RankingWeightsConfig(BaseModel):
    single_user_decode: float = 0.45
    prefill_speed: float = 0.25
    multi_user_throughput: float = 0.10
    reproducibility_confidence: float = 0.20


class HardwareProfile(BaseModel):
    profile_id: str
    display_name: str
    architecture: ArchitectureConfig
    memory_presets: dict[str, MemoryPresetConfig]
    storage_context: StorageContextConfig = Field(default_factory=StorageContextConfig)
    os_preferences: OSPreferencesConfig = Field(default_factory=OSPreferencesConfig)
    ranking_weights: RankingWeightsConfig = Field(default_factory=RankingWeightsConfig)
    min_quant_quality_floor: str = "IQ3_XS"


class StrixHubSource(BaseModel):
    name: str
    url: str
    trust_tier: SourceTrustTier = SourceTrustTier.VERIFIED_CURATED


class CuratedThreadSource(BaseModel):
    name: str
    url: str
    source_type: SourceType = SourceType.REDDIT
    trust_tier: SourceTrustTier = SourceTrustTier.VERIFIED_CURATED
    notes: str | None = None


class RedditSourcesConfig(BaseModel):
    primary_subreddits: list[str] = Field(default_factory=list)
    secondary_subreddits: list[str] = Field(default_factory=list)


class GitHubReposConfig(BaseModel):
    strix_halo_specialized: list[str] = Field(default_factory=list)
    general_engines: list[str] = Field(default_factory=list)


class RSSFeedSource(BaseModel):
    name: str
    url: str
    trust_tier: SourceTrustTier = SourceTrustTier.OFFICIAL_ENGINE


class SourcesConfig(BaseModel):
    strix_hubs: list[StrixHubSource] = Field(default_factory=list)
    curated_threads: list[CuratedThreadSource] = Field(default_factory=list)
    reddit: RedditSourcesConfig = Field(default_factory=RedditSourcesConfig)
    github_repos: GitHubReposConfig = Field(default_factory=GitHubReposConfig)
    github_keyword_engines: list[str] = Field(default_factory=list)
    hf_quantizers: list[str] = Field(default_factory=list)
    rss_feeds: list[RSSFeedSource] = Field(default_factory=list)
    query_packs: list[str] = Field(default_factory=list)


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file_encoding="utf-8", extra="ignore")

    search_base_url: str = ""
    extractor_mode: Literal["heuristic_only", "cloud_api", "local_openai_compat"] = (
        "heuristic_only"
    )
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_max_calls_per_run: int = 8
    llm_search_expansion: bool = True

    hf_token: str = ""
    github_token: str = ""
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "benchledger/0.1 (local Strix Halo research tool)"

    modelinfo_db_path: Path = Path("data/modelinfo.db")
    modelinfo_cache_dir: Path = Path("data/cache")
    modelinfo_reports_dir: Path = Path("data/reports")

    def resolve_paths(self, repo_root: Path) -> AppSettings:
        def _resolve(p: Path) -> Path:
            return p if p.is_absolute() else (repo_root / p).resolve()

        return self.model_copy(
            update={
                "modelinfo_db_path": _resolve(self.modelinfo_db_path),
                "modelinfo_cache_dir": _resolve(self.modelinfo_cache_dir),
                "modelinfo_reports_dir": _resolve(self.modelinfo_reports_dir),
            }
        )


class RuntimeConfig(BaseModel):
    repo_root: Path
    settings: AppSettings
    hardware: HardwareProfile
    sources: SourcesConfig


def load_hardware_profile(path: Path) -> HardwareProfile:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return HardwareProfile.model_validate(raw)


def load_sources_config(path: Path) -> SourcesConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return SourcesConfig.model_validate(raw)


def load_runtime_config(repo_root: Path | None = None) -> RuntimeConfig:
    root = find_repo_root(repo_root)
    env_file = root / ".env"
    settings = AppSettings(_env_file=env_file if env_file.is_file() else None).resolve_paths(root)
    hardware = load_hardware_profile(root / "config" / "hardware_profile.yaml")
    sources = load_sources_config(root / "config" / "sources.yaml")
    return RuntimeConfig(repo_root=root, settings=settings, hardware=hardware, sources=sources)
