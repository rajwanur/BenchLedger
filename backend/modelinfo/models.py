"""Shared Pydantic v2 domain models and strict provenance enums for BenchLedger."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ModelArchitecture(StrEnum):
    DENSE = "dense"
    MOE = "moe"
    HYBRID = "hybrid"
    UNKNOWN = "unknown"


class ArtifactType(StrEnum):
    WEIGHTS = "weights"
    SHARD = "shard"
    MMPROJ = "mmproj"
    SPEC_DRAFT = "spec_draft"
    CONFIG = "config"
    OTHER = "other"


class HardwareMatch(StrEnum):
    EXACT_STRIX_HALO = "exact_strix_halo"
    SIMILAR_UNIFIED_MEM = "similar_unified_mem"
    OTHER_GPU = "other_gpu"
    UNKNOWN = "unknown"


class MemoryMode(StrEnum):
    FULL_UNIFIED_RAM = "full_unified_ram"
    SSD_STREAMING = "ssd_streaming"
    RAM_PLUS_SSD_OFFLOAD = "ram_plus_ssd_offload"
    UNKNOWN = "unknown"


class OSType(StrEnum):
    WINDOWS = "windows"
    LINUX = "linux"
    MACOS = "macos"
    UNKNOWN = "unknown"


class EngineName(StrEnum):
    GUFO = "gufo"
    LOOM = "loom"
    CRUCIBLE = "crucible"
    STRATA = "strata"
    STRIX_HALO_ENGINE_LAB = "strix_halo_engine_lab"
    HALOGEN = "halogen"
    RADIANCE = "radiance"
    LLAMA_CPP = "llama.cpp"
    IK_LLAMA_CPP = "ik_llama.cpp"
    VLLM = "vllm"
    SGLANG = "sglang"
    LEMONADE = "lemonade"
    OLLAMA = "ollama"
    LM_STUDIO = "lm_studio"
    KOBOLDCPP = "koboldcpp"
    OTHER = "other"


class BackendType(StrEnum):
    VULKAN = "vulkan"
    ROCM_HIP = "rocm_hip"
    CPU = "cpu"
    NPU_HYBRID = "npu_hybrid"
    UNKNOWN = "unknown"


class SpecDecodingMethod(StrEnum):
    NONE = "none"
    DFLASH = "dflash"
    DFLASH2 = "dflash2"
    EAGLE3 = "eagle3"
    MTP = "mtp"
    NGRAM = "ngram"
    DRAFT_MODEL = "draft_model"
    UNKNOWN = "unknown"


class SourceType(StrEnum):
    HUGGINGFACE = "huggingface"
    STRIX_HUB = "strix_hub"
    REDDIT = "reddit"
    GITHUB = "github"
    BLOG = "blog"
    SEARXNG_WEB = "searxng_web"
    DISCORD_MANUAL = "discord_manual"


class SourceTrustTier(StrEnum):
    VERIFIED_CURATED = "verified_curated"
    OFFICIAL_ENGINE = "official_engine"
    LEADERBOARD = "leaderboard"
    COMMUNITY_MEASURED = "community_measured"
    COMMUNITY_UNVERIFIED = "community_unverified"


class RecordKind(StrEnum):
    MEASURED = "measured"
    PHYSICS_ESTIMATE = "physics_estimate"


class PhysicsFlag(StrEnum):
    CONSISTENT = "consistent"
    SPEC_DECODING_LIKELY = "spec_decoding_likely"
    SSD_STREAMING_BOUND = "ssd_streaming_bound"
    MULTI_NODE_USB4 = "multi_node_usb4"
    MULTI_USER_OR_OTHER_HW = "multi_user_or_other_hw"
    BANDWIDTH_EXCEEDED_UNKNOWN = "bandwidth_exceeded_unknown"
    INCOMPLETE_ENV = "incomplete_env"


class StorageRecommendation(StrEnum):
    NAS_OK = "nas_ok"
    LOCAL_SSD_RECOMMENDED = "local_ssd_recommended"
    LOCAL_NVME_REQUIRED = "local_nvme_required"


class FitStatus(StrEnum):
    FITS_COMFORTABLY = "fits_comfortably"
    TIGHT_REDUCE_CTX_OR_KV = "tight_reduce_ctx_or_kv"
    EXCEEDS_PRESET_USE_112GB_OR_GTT = "exceeds_preset_use_112gb_or_gtt"
    REQUIRES_SSD_STREAMING = "requires_ssd_streaming"


class ModelRecord(BaseModel):
    id: int | None = None
    hf_repo_id: str
    display_name: str
    aliases: list[str] = Field(default_factory=list)
    architecture: ModelArchitecture = ModelArchitecture.UNKNOWN
    total_params_b: float | None = None
    active_params_b: float | None = None
    num_hidden_layers: int | None = None
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    hidden_size: int | None = None
    native_context_len: int | None = None
    modality: str = "text"
    release_date: str | None = None
    license: str | None = None
    last_researched_at: datetime | None = None


class ModelArtifact(BaseModel):
    id: int | None = None
    model_id: int | None = None
    hf_repo_id: str
    filename: str
    filenames: list[str] = Field(default_factory=list)
    artifact_type: ArtifactType = ArtifactType.WEIGHTS
    quantization: str | None = None
    quantizer: str | None = None
    format: str = "unknown"
    disk_size_gb: float = Field(ge=0.0)
    shard_count: int = Field(default=1, ge=1)
    sha256: str | None = None
    url: str


class SourceRecord(BaseModel):
    id: int | None = None
    url: str
    source_type: SourceType
    source_trust_tier: SourceTrustTier = SourceTrustTier.COMMUNITY_MEASURED
    title: str | None = None
    author: str | None = None
    published_at: str | None = None
    fetched_at: datetime = Field(default_factory=utc_now)
    raw_cache_path: str | None = None
    content_hash: str | None = None


class BenchmarkEntry(BaseModel):
    id: int | None = None
    model_id: int | None = None

    # Hardware, node & storage mode
    hardware_name: str | None = None
    hardware_match: HardwareMatch = HardwareMatch.UNKNOWN
    node_count: int = Field(default=1, ge=1)
    ram_gb: float | None = None
    uma_vram_gb: float | None = None
    memory_mode: MemoryMode = MemoryMode.UNKNOWN
    storage_note: str | None = None
    os: OSType = OSType.UNKNOWN
    os_detail: str | None = None
    driver_rocm_vulkan_version: str | None = None

    # Engine & config
    engine: EngineName = EngineName.OTHER
    backend: BackendType = BackendType.UNKNOWN
    engine_version: str | None = None
    quantization: str | None = None
    quant_source: str | None = None
    kv_cache_quant: str | None = None
    flash_attention: bool | None = None
    context_length: int | None = None

    # Speculative decoding / acceleration
    spec_decoding_method: SpecDecodingMethod = SpecDecodingMethod.UNKNOWN
    draft_model_repo: str | None = None
    draft_model_file: str | None = None
    acceptance_rate: float | None = None

    # Performance metrics
    concurrency: int | None = Field(default=None, ge=1)
    prefill_tok_s: float | None = Field(default=None, ge=0.0)
    prefill_prompt_len: int | None = Field(default=None, ge=1)
    decode_tok_s_single: float | None = Field(default=None, ge=0.0)
    decode_tok_s_total: float | None = Field(default=None, ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    disk_size_gb: float | None = Field(default=None, ge=0.0)
    memory_used_gb: float | None = Field(default=None, ge=0.0)

    # Provenance & validation
    record_kind: RecordKind = RecordKind.MEASURED
    source_id: int | None = None
    source_url: str | None = None
    source_trust_tier: SourceTrustTier = SourceTrustTier.COMMUNITY_MEASURED
    published_at: str | None = None
    evidence_quote: str | None = None
    cli_or_config_snippet: str | None = None
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)
    physics_flag: PhysicsFlag = PhysicsFlag.INCOMPLETE_ENV

    @model_validator(mode="after")
    def validate_measured_provenance(self) -> BenchmarkEntry:
        if self.record_kind == RecordKind.MEASURED:
            if not self.evidence_quote or not self.evidence_quote.strip():
                raise ValueError(
                    "Measured benchmark entries must include a non-empty verbatim evidence_quote."
                )
            if self.source_id is None and (not self.source_url or not self.source_url.strip()):
                raise ValueError(
                    "Measured benchmark entries must reference a source_id or source_url."
                )
        return self


class QuantFitEstimate(BaseModel):
    quantization: str
    quantizer: str | None = None
    hf_repo_id: str
    filename: str
    shard_count: int = 1
    disk_size_gb: float
    active_weight_gb: float | None = None
    kv_cache_gb_by_ctx: dict[int, float] = Field(default_factory=dict)
    kv_cache_is_approx: bool = False
    total_ram_gb_by_ctx: dict[int, float] = Field(default_factory=dict)
    fit_by_preset: dict[str, FitStatus] = Field(default_factory=dict)
    storage_recommendation: StorageRecommendation
    storage_reason: str
    decode_ceiling_tok_s_low: float | None = None
    decode_ceiling_tok_s_typical: float | None = None
    decode_ceiling_tok_s_high: float | None = None
    kv_quant: str = "q8_0"
    record_kind: RecordKind = RecordKind.PHYSICS_ESTIMATE


class ResearchRun(BaseModel):
    id: int | None = None
    model_id: int
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    providers_status: dict[str, Any] = Field(default_factory=dict)
    queries_executed: int = 0
    sources_fetched: int = 0
    entries_extracted: int = 0
    warnings: list[str] = Field(default_factory=list)
