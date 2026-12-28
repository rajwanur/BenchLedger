"""Exact Download, Storage (NAS vs Local NVMe), and Reproducibility Manifest builder."""

from __future__ import annotations

from pydantic import BaseModel, Field

from modelinfo.config import HardwareProfile
from modelinfo.models import (
    ArtifactType,
    BackendType,
    BenchmarkEntry,
    EngineName,
    MemoryMode,
    ModelArtifact,
    ModelRecord,
    OSType,
    SpecDecodingMethod,
    StorageRecommendation,
)
from modelinfo.physics import classify_storage
from modelinfo.reporting.analyzer import ModelVerdict


class DownloadManifest(BaseModel):
    recommended_setup_label: str
    target_os: OSType
    engine: EngineName
    backend: BackendType
    engine_version: str | None = None
    quantization: str
    spec_decoding_method: SpecDecodingMethod = SpecDecodingMethod.UNKNOWN
    main_files: list[ModelArtifact] = Field(default_factory=list)
    mmproj_files: list[ModelArtifact] = Field(default_factory=list)
    draft_files: list[ModelArtifact] = Field(default_factory=list)
    total_disk_gb: float = 0.0
    storage_recommendation: StorageRecommendation = StorageRecommendation.NAS_OK
    storage_reason: str = ""
    uma_note: str = "Balanced preset: 96 GB VRAM / 32 GB OS RAM (switch to 112 GB or dynamic GTT for larger quants)."
    launch_command: str = ""
    launch_command_origin: str = "inferred_template"


def _match_weight_artifact(artifacts: list[ModelArtifact], quant: str | None) -> ModelArtifact | None:
    weights = [a for a in artifacts if a.artifact_type in (ArtifactType.WEIGHTS, ArtifactType.SHARD)]
    if not weights:
        return None
    if quant:
        q_up = quant.upper()
        exact = [a for a in weights if (a.quantization or "").upper() == q_up]
        if exact:
            # Prefer known community quantizers
            return sorted(exact, key=lambda a: (a.quantizer not in ("unsloth", "bartowski", "ggml-org"), a.disk_size_gb))[0]
        partial = [a for a in weights if q_up in (a.quantization or "").upper() or q_up in a.filename.upper()]
        if partial:
            return partial[0]
    # Fallback: prefer Q4_K_M / UD-Q4_K_XL / IQ4_XS
    for pref in ("UD-Q4_K_XL", "Q4_K_M", "IQ4_XS", "Q6_K", "Q8_0"):
        hit = [a for a in weights if (a.quantization or "").upper() == pref]
        if hit:
            return hit[0]
    return weights[len(weights) // 2]


def _manifest_for_entry(
    label: str,
    entry: BenchmarkEntry | None,
    model: ModelRecord,
    artifacts: list[ModelArtifact],
    profile: HardwareProfile,
) -> DownloadManifest:
    quant = entry.quantization if entry and entry.quantization else "Q4_K_M"
    main = _match_weight_artifact(artifacts, quant)
    main_files = [main] if main else []
    mmproj_files = [a for a in artifacts if a.artifact_type == ArtifactType.MMPROJ][:1] if model.modality == "vision-language" else []
    draft_files: list[ModelArtifact] = []
    if entry and entry.spec_decoding_method in {SpecDecodingMethod.DFLASH, SpecDecodingMethod.DFLASH2, SpecDecodingMethod.EAGLE3, SpecDecodingMethod.DRAFT_MODEL}:
        draft_files = [a for a in artifacts if a.artifact_type == ArtifactType.SPEC_DRAFT][:1]

    all_files = main_files + mmproj_files + draft_files
    total_gb = round(sum(a.disk_size_gb for a in all_files), 2)
    mem_mode = entry.memory_mode if entry else MemoryMode.UNKNOWN
    storage_rec, storage_reason = classify_storage(total_gb, profile, memory_mode=mem_mode)

    engine = entry.engine if entry else EngineName.LLAMA_CPP
    backend = entry.backend if entry else BackendType.VULKAN
    os_type = entry.os if entry and entry.os != OSType.UNKNOWN else profile.os_preferences.primary

    uma_note = (
        f"Recommended BIOS UMA carve-out: 96 GB VRAM / 32 GB OS RAM"
        if total_gb < 75
        else f"Recommended BIOS UMA carve-out: 112 GB VRAM / 16 GB OS RAM (or dynamic GTT on Linux)"
    )

    if entry and entry.cli_or_config_snippet:
        cmd = entry.cli_or_config_snippet
        origin = "copied_from_source"
    else:
        fname = main.filename if main else f"{model.display_name}-{quant}.gguf"
        draft_flag = f" --draft {draft_files[0].filename}" if draft_files else ""
        if engine == EngineName.LLAMA_CPP:
            cmd = f"llama-server -m {fname} -c 32768 -fa on{draft_flag}"
        elif engine == EngineName.GUFO:
            cmd = f"gufo serve --model {fname}{draft_flag}"
        elif engine == EngineName.CRUCIBLE:
            cmd = f"crucible-server --model {fname}{draft_flag}"
        elif engine == EngineName.VLLM:
            cmd = f"vllm serve {model.hf_repo_id} --max-model-len 32768"
        else:
            cmd = f"# Launch {engine.value} ({backend.value}) with {fname}{draft_flag}"
        origin = "inferred_template"

    return DownloadManifest(
        recommended_setup_label=label,
        target_os=os_type,
        engine=engine,
        backend=backend,
        engine_version=entry.engine_version if entry else None,
        quantization=main.quantization or quant if main else quant,
        spec_decoding_method=entry.spec_decoding_method if entry else SpecDecodingMethod.UNKNOWN,
        main_files=main_files,
        mmproj_files=mmproj_files,
        draft_files=draft_files,
        total_disk_gb=total_gb,
        storage_recommendation=storage_rec,
        storage_reason=storage_reason,
        uma_note=uma_note,
        launch_command=cmd,
        launch_command_origin=origin,
    )


def build_manifest(
    model: ModelRecord,
    artifacts: list[ModelArtifact],
    verdict: ModelVerdict,
    profile: HardwareProfile,
) -> list[DownloadManifest]:
    manifests: list[DownloadManifest] = []
    if verdict.recommended_os == OSType.LINUX and verdict.best_linux:
        manifests.append(_manifest_for_entry("Primary Recommended (Linux)", verdict.best_linux, model, artifacts, profile))
        if verdict.best_windows:
            manifests.append(_manifest_for_entry("Alternative (Windows)", verdict.best_windows, model, artifacts, profile))
    elif verdict.best_windows:
        manifests.append(_manifest_for_entry("Primary Recommended (Windows)", verdict.best_windows, model, artifacts, profile))
        if verdict.best_linux:
            manifests.append(_manifest_for_entry("Alternative (Linux)", verdict.best_linux, model, artifacts, profile))
    elif verdict.best_linux:
        manifests.append(_manifest_for_entry("Primary Recommended (Linux)", verdict.best_linux, model, artifacts, profile))
    else:
        manifests.append(_manifest_for_entry("Physics-Estimated Starter Setup (No Measured Data Yet)", None, model, artifacts, profile))
    return manifests
