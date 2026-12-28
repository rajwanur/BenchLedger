"""Strix Halo memory-fit, NAS/NVMe storage placement, and bandwidth physics engine."""

from __future__ import annotations

from modelinfo.config import HardwareProfile
from modelinfo.models import (
    BenchmarkEntry,
    FitStatus,
    HardwareMatch,
    MemoryMode,
    ModelArchitecture,
    ModelArtifact,
    ModelRecord,
    OSType,
    PhysicsFlag,
    QuantFitEstimate,
    RecordKind,
    SpecDecodingMethod,
    StorageRecommendation,
)

# Approximate effective bits-per-weight (including metadata/scales overhead)
QUANT_BPW_MAP: dict[str, float] = {
    "F32": 32.0,
    "BF16": 16.0,
    "F16": 16.0,
    "FP16": 16.0,
    "FP8": 8.5,
    "Q8_0": 8.5,
    "Q6_K": 6.56,
    "Q5_K_M": 5.68,
    "Q5_K_S": 5.54,
    "UD-Q4_K_XL": 4.95,
    "Q4_K_M": 4.85,
    "Q4_K_S": 4.58,
    "Q4_0": 4.5,
    "MXFP4": 4.5,
    "NVFP4": 4.5,
    "AWQ": 4.5,
    "GPTQ": 4.5,
    "IQ4_XS": 4.25,
    "IQ4_NL": 4.5,
    "Q3_K_M": 3.89,
    "Q3_K_S": 3.5,
    "IQ3_XS": 3.3,
    "IQ3_XXS": 3.06,
    "Q2_K": 2.8,
    "IQ2_XXS": 2.2,
    "IQ2_XS": 2.4,
    "IQ1_M": 1.75,
    "IQ1_S": 1.56,
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}

COMPUTE_OVERHEAD_GB = 2.5

_SPEC_ACTIVE_METHODS = {
    SpecDecodingMethod.DFLASH,
    SpecDecodingMethod.DFLASH2,
    SpecDecodingMethod.EAGLE3,
    SpecDecodingMethod.MTP,
    SpecDecodingMethod.NGRAM,
    SpecDecodingMethod.DRAFT_MODEL,
}


def infer_bpw(quant: str | None) -> float | None:
    """Return effective bits-per-weight for a quantization label."""
    if not quant:
        return None
    normalized = quant.strip().upper().replace("_XL", "_XL")
    if normalized in QUANT_BPW_MAP:
        return QUANT_BPW_MAP[normalized]
    # Substring fallback matching longest keys first (e.g. UD-Q4_K_XL before Q4_K)
    for key in sorted(QUANT_BPW_MAP, key=len, reverse=True):
        if key in normalized:
            return QUANT_BPW_MAP[key]
    return None


def estimate_kv_cache_gb(
    model: ModelRecord,
    context_len: int,
    kv_quant: str = "q8_0",
) -> tuple[float, bool]:
    """Estimate KV cache size in GiB. Returns (size_gb, is_approx)."""
    bytes_per_elem = KV_BYTES_PER_ELEM.get(kv_quant.lower(), 1.0625)
    if model.num_hidden_layers and model.num_key_value_heads and model.head_dim:
        total_bytes = (
            2
            * model.num_hidden_layers
            * model.num_key_value_heads
            * model.head_dim
            * context_len
            * bytes_per_elem
        )
        return round(total_bytes / (1024**3), 2), False

    # Graceful heuristic fallback when architecture dimensions are missing
    params_b = model.total_params_b or 8.0
    if model.architecture == ModelArchitecture.MOE and model.active_params_b:
        scale_b = max(model.active_params_b * 1.5, params_b * 0.25)
    else:
        scale_b = params_b
    # Rough GQA baseline (~0.00018 GiB/token at q8_0 for ~32B dense ≈ ~5.9 GiB @ 32K)
    f16_equiv = scale_b * 0.00011 * context_len / 32.0
    scaled = f16_equiv * (bytes_per_elem / 2.0) * 16.0
    return round(max(0.05, scaled), 2), True


def estimate_active_weight_gb(
    model: ModelRecord,
    disk_size_gb: float,
    quant: str | None,
) -> float | None:
    """Estimate weight bytes read per generated token (active parameters only for MoE)."""
    bpw = infer_bpw(quant)

    if (
        model.architecture == ModelArchitecture.MOE
        and model.active_params_b
        and model.total_params_b
        and model.total_params_b > 0
    ):
        # Ratio estimate from actual file size preserves shared/unquantized tensors better
        min_active_gb = model.active_params_b * (bpw or 4.5) / 8.0 * 0.9
        if disk_size_gb > 0:
            ratio_gb = disk_size_gb * (model.active_params_b / model.total_params_b)
            return round(max(ratio_gb, min_active_gb), 2)
        return round(model.active_params_b * (bpw or 4.5) / 8.0, 2)

    if model.active_params_b and model.architecture == ModelArchitecture.MOE:
        return round(model.active_params_b * (bpw or 4.5) / 8.0, 2)

    if disk_size_gb > 0:
        return round(disk_size_gb, 2)
    if model.total_params_b and bpw:
        return round(model.total_params_b * bpw / 8.0, 2)
    return None


def estimate_decode_ceiling(
    active_weight_gb: float | None,
    profile: HardwareProfile,
) -> tuple[float | None, float | None, float | None]:
    """Compute theoretical single-user autoregressive decode ceiling (tok/s)."""
    if not active_weight_gb or active_weight_gb <= 0:
        return (None, None, None)
    arch = profile.architecture
    return (
        round(arch.est_bandwidth_gb_s_low / active_weight_gb, 1),
        round(arch.est_bandwidth_gb_s_typical / active_weight_gb, 1),
        round(arch.est_bandwidth_gb_s_high / active_weight_gb, 1),
    )


def classify_storage(
    disk_size_gb: float,
    profile: HardwareProfile,
    memory_mode: MemoryMode = MemoryMode.UNKNOWN,
) -> tuple[StorageRecommendation, str]:
    """Recommend NAS vs local SSD vs mandatory fast local NVMe."""
    sc = profile.storage_context
    if memory_mode == MemoryMode.SSD_STREAMING or disk_size_gb > sc.ssd_streaming_threshold_gb:
        return (
            StorageRecommendation.LOCAL_NVME_REQUIRED,
            "Exceeds unified RAM threshold or uses SSD streaming; requires fast local NVMe (never NAS).",
        )
    if disk_size_gb >= sc.local_ssd_recommended_min_gb:
        return (
            StorageRecommendation.LOCAL_SSD_RECOMMENDED,
            f"Large footprint ({disk_size_gb:.1f} GB >= {sc.local_ssd_recommended_min_gb:.0f} GB); local NVMe speeds up cold loads.",
        )
    return (
        StorageRecommendation.NAS_OK,
        f"Fits easily in unified RAM ({disk_size_gb:.1f} GB); cold-loading from LAN NAS is fine.",
    )


def evaluate_quant_fit(
    model: ModelRecord,
    artifact: ModelArtifact,
    profile: HardwareProfile,
    kv_quant: str = "q8_0",
    contexts: tuple[int, ...] = (8192, 32768, 131072),
) -> QuantFitEstimate:
    """Evaluate Strix Halo memory fit, storage placement, and theoretical decode ceiling."""
    disk_gb = artifact.disk_size_gb
    quant_label = artifact.quantization or artifact.format.upper()
    active_gb = estimate_active_weight_gb(model, disk_gb, quant_label)
    low, typical, high = estimate_decode_ceiling(active_gb, profile)

    kv_by_ctx: dict[int, float] = {}
    ram_by_ctx: dict[int, float] = {}
    is_approx = False
    for ctx in contexts:
        kv_gb, approx = estimate_kv_cache_gb(model, ctx, kv_quant=kv_quant)
        is_approx = is_approx or approx
        kv_by_ctx[ctx] = kv_gb
        ram_by_ctx[ctx] = round(disk_gb + kv_gb + COMPUTE_OVERHEAD_GB, 2)

    fit_by_preset: dict[str, FitStatus] = {}
    ssd_threshold = profile.storage_context.ssd_streaming_threshold_gb
    ram_8k = ram_by_ctx.get(8192, disk_gb + COMPUTE_OVERHEAD_GB)
    ram_32k = ram_by_ctx.get(32768, ram_8k)

    for preset_name, preset in profile.memory_presets.items():
        if disk_gb > ssd_threshold:
            fit_by_preset[preset_name] = FitStatus.REQUIRES_SSD_STREAMING
        elif ram_32k <= preset.uma_vram_gb * 0.90:
            fit_by_preset[preset_name] = FitStatus.FITS_COMFORTABLY
        elif ram_8k <= preset.uma_vram_gb:
            fit_by_preset[preset_name] = FitStatus.TIGHT_REDUCE_CTX_OR_KV
        else:
            fit_by_preset[preset_name] = FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT

    storage_rec, storage_reason = classify_storage(disk_gb, profile)

    return QuantFitEstimate(
        quantization=quant_label,
        quantizer=artifact.quantizer,
        hf_repo_id=artifact.hf_repo_id,
        filename=artifact.filename,
        shard_count=artifact.shard_count,
        disk_size_gb=round(disk_gb, 2),
        active_weight_gb=active_gb,
        kv_cache_gb_by_ctx=kv_by_ctx,
        kv_cache_is_approx=is_approx,
        total_ram_gb_by_ctx=ram_by_ctx,
        fit_by_preset=fit_by_preset,
        storage_recommendation=storage_rec,
        storage_reason=storage_reason,
        decode_ceiling_tok_s_low=low,
        decode_ceiling_tok_s_typical=typical,
        decode_ceiling_tok_s_high=high,
        kv_quant=kv_quant,
        record_kind=RecordKind.PHYSICS_ESTIMATE,
    )


def check_benchmark_physics(
    entry: BenchmarkEntry,
    model: ModelRecord,
    profile: HardwareProfile,
) -> PhysicsFlag:
    """Run Strix Halo mode/bandwidth sanity checks on an extracted benchmark record."""
    if entry.node_count > profile.architecture.node_count:
        return PhysicsFlag.MULTI_NODE_USB4

    if entry.memory_mode == MemoryMode.SSD_STREAMING:
        return PhysicsFlag.SSD_STREAMING_BOUND

    if entry.hardware_match == HardwareMatch.OTHER_GPU:
        return PhysicsFlag.MULTI_USER_OR_OTHER_HW

    if entry.decode_tok_s_single is not None:
        disk_gb = entry.disk_size_gb or 0.0
        active_gb = estimate_active_weight_gb(model, disk_gb, entry.quantization)
        _, _, ceiling_high = estimate_decode_ceiling(active_gb, profile)
        if ceiling_high is not None and entry.decode_tok_s_single > ceiling_high * 1.25:
            if entry.spec_decoding_method in _SPEC_ACTIVE_METHODS:
                return PhysicsFlag.CONSISTENT
            if entry.concurrency is not None and entry.concurrency > 1:
                return PhysicsFlag.MULTI_USER_OR_OTHER_HW
            return PhysicsFlag.SPEC_DECODING_LIKELY

    if entry.os == OSType.UNKNOWN or not entry.quantization:
        return PhysicsFlag.INCOMPLETE_ENV

    return PhysicsFlag.CONSISTENT
