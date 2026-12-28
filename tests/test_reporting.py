"""Tests for analyzer verdict, dual-boot trigger, 'Why Numbers Differ', manifests, and Markdown reports."""

from __future__ import annotations

from pathlib import Path

from modelinfo.config import load_runtime_config
from modelinfo.models import (
    ArtifactType,
    BackendType,
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelArchitecture,
    ModelArtifact,
    ModelRecord,
    OSType,
    PhysicsFlag,
    SourceTrustTier,
    SpecDecodingMethod,
    StorageRecommendation,
)
from modelinfo.reporting.analyzer import analyze_model
from modelinfo.reporting.manifest import build_manifest
from modelinfo.reporting.markdown import (
    deduplicate_quant_artifacts,
    render_comparison_report,
    render_model_report,
    save_report,
)


def _sample_setup():
    cfg = load_runtime_config()
    model = ModelRecord(
        id=1,
        hf_repo_id="org/Muse-Glimmer-30B",
        display_name="Muse-Glimmer-30B",
        architecture=ModelArchitecture.DENSE,
        total_params_b=30.0,
        active_params_b=30.0,
        num_hidden_layers=64,
        num_key_value_heads=8,
        head_dim=128,
        native_context_len=32768,
    )
    artifacts = [
        ModelArtifact(
            hf_repo_id="bartowski/Muse-Glimmer-30B-GGUF",
            filename="Muse-Q2_K.gguf",
            artifact_type=ArtifactType.WEIGHTS,
            quantization="Q2_K",
            quantizer="bartowski",
            format="gguf",
            disk_size_gb=11.0,
            url="https://hf/q2",
        ),
        ModelArtifact(
            hf_repo_id="unsloth/Muse-Glimmer-30B-GGUF",
            filename="Muse-Q4_K_M.gguf",
            artifact_type=ArtifactType.WEIGHTS,
            quantization="Q4_K_M",
            quantizer="unsloth",
            format="gguf",
            disk_size_gb=18.2,
            url="https://hf/q4",
        ),
        ModelArtifact(
            hf_repo_id="bartowski/Muse-Glimmer-30B-GGUF",
            filename="Muse-Q4_K_M.gguf",
            artifact_type=ArtifactType.WEIGHTS,
            quantization="Q4_K_M",
            quantizer="bartowski",
            format="gguf",
            disk_size_gb=18.4,
            url="https://hf/q4b",
        ),
        ModelArtifact(
            hf_repo_id="z-lab/Muse-Glimmer-30B-DFlash2-GGUF",
            filename="Muse-DFlash2.gguf",
            artifact_type=ArtifactType.SPEC_DRAFT,
            quantization="Q8_0",
            quantizer="z-lab",
            format="gguf",
            disk_size_gb=1.2,
            url="https://hf/dflash2",
        ),
    ]
    entries = [
        BenchmarkEntry(
            source_url="https://reddit.com/win",
            evidence_quote="17 tok/s vanilla Windows Vulkan",
            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
            memory_mode=MemoryMode.FULL_UNIFIED_RAM,
            os=OSType.WINDOWS,
            engine=EngineName.LLAMA_CPP,
            backend=BackendType.VULKAN,
            quantization="Q4_K_M",
            spec_decoding_method=SpecDecodingMethod.NONE,
            prefill_tok_s=810.0,
            decode_tok_s_single=17.0,
            confidence_score=0.85,
            physics_flag=PhysicsFlag.CONSISTENT,
        ),
        BenchmarkEntry(
            source_url="https://gufo.blog/post",
            source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
            evidence_quote="70 tok/s Linux ROCm Gufo Q4_K_M DFlash 2",
            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
            memory_mode=MemoryMode.FULL_UNIFIED_RAM,
            os=OSType.LINUX,
            engine=EngineName.GUFO,
            backend=BackendType.ROCM_HIP,
            quantization="Q4_K_M",
            spec_decoding_method=SpecDecodingMethod.DFLASH2,
            prefill_tok_s=1250.0,
            decode_tok_s_single=70.0,
            confidence_score=0.92,
            physics_flag=PhysicsFlag.CONSISTENT,
        ),
        BenchmarkEntry(
            source_url="https://reddit.com/ssd",
            evidence_quote="8.5 tok/s SSD streaming Samsung 9100 Pro",
            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
            memory_mode=MemoryMode.SSD_STREAMING,
            storage_note="Samsung 9100 Pro 1TB NVMe",
            os=OSType.LINUX,
            engine=EngineName.STRATA,
            backend=BackendType.ROCM_HIP,
            quantization="Q4_K_M",
            decode_tok_s_single=8.5,
            confidence_score=0.8,
            physics_flag=PhysicsFlag.SSD_STREAMING_BOUND,
        ),
        BenchmarkEntry(
            source_url="https://github.com/hyukudan/strix-halo-engine-lab",
            evidence_quote="19.5 tok/s 2x Strix Halo USB4",
            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
            node_count=2,
            memory_mode=MemoryMode.FULL_UNIFIED_RAM,
            os=OSType.LINUX,
            engine=EngineName.STRIX_HALO_ENGINE_LAB,
            backend=BackendType.ROCM_HIP,
            quantization="Q4_K_M",
            decode_tok_s_single=19.5,
            confidence_score=0.85,
            physics_flag=PhysicsFlag.MULTI_NODE_USB4,
        ),
    ]
    return cfg, model, artifacts, entries


def test_dedup_quant_artifacts_filters_ultra_low_and_picks_preferred() -> None:
    _, _, artifacts, _ = _sample_setup()
    dedup = deduplicate_quant_artifacts(artifacts)
    assert len(dedup) == 1
    assert dedup[0].quantization == "Q4_K_M"
    assert dedup[0].quantizer == "unsloth"


def test_analyzer_verdict_dual_boot_and_differences() -> None:
    cfg, model, _, entries = _sample_setup()
    verdict, diffs = analyze_model(model, entries, cfg.hardware)

    assert verdict.recommended_os == OSType.LINUX
    assert verdict.dual_boot_recommended is True
    assert verdict.best_windows is not None and verdict.best_windows.decode_tok_s_single == 17.0
    assert verdict.best_linux is not None and verdict.best_linux.decode_tok_s_single == 70.0
    assert len(verdict.single_node_ram_entries) == 2
    assert len(verdict.ssd_streaming_entries) == 1
    assert len(verdict.multi_node_entries) == 1

    categories = {d.category for d in diffs}
    assert "speculative_decoding" in categories
    assert "ssd_streaming" in categories
    assert "multi_node_usb4" in categories
    assert "os_backend" in categories


def test_manifest_includes_dflash_draft_and_storage() -> None:
    cfg, model, artifacts, entries = _sample_setup()
    verdict, _ = analyze_model(model, entries, cfg.hardware)
    manifests = build_manifest(model, artifacts, verdict, cfg.hardware)

    assert len(manifests) == 2
    primary = manifests[0]
    assert primary.target_os == OSType.LINUX
    assert primary.engine == EngineName.GUFO
    assert len(primary.main_files) == 1
    assert len(primary.draft_files) == 1
    assert primary.storage_recommendation == StorageRecommendation.NAS_OK
    assert primary.total_disk_gb == 19.4


def test_render_and_save_reports(tmp_path: Path) -> None:
    cfg, model, artifacts, entries = _sample_setup()
    md = render_model_report(model, artifacts, entries, [], cfg.hardware)
    assert "## 1. Best Verified Setups (Strix Halo 128GB)" in md
    assert "## 2. Quantizations & Measured Speeds" in md
    assert "## 3. Measured Strix Halo Benchmarks" in md
    assert "| Storage |" not in md
    assert "SSD-Streamed Runs" in md
    assert "Multi-Node USB4 Runs" in md
    assert "## 4. Why Numbers Differ" in md
    assert "## 5. Quick Download & Launch Manifest" in md
    assert "## 6. Verified Evidence Quotes" in md
    assert "DFlash" in md

    saved = save_report(tmp_path / "reports", model, md)
    assert saved.is_file()
    assert (saved.parent / "latest.md").is_file()

    comp = render_comparison_report([(model, artifacts, entries)], cfg.hardware)
    assert "Side-by-Side Model Comparison" in comp
    assert "org/Muse-Glimmer-30B" in comp
