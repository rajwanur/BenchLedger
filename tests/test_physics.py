"""Tests for Strix Halo memory fit, NAS/NVMe placement, and physics anomaly checks."""

from __future__ import annotations

from modelinfo.config import load_runtime_config
from modelinfo.models import (
    ArtifactType,
    BenchmarkEntry,
    FitStatus,
    HardwareMatch,
    MemoryMode,
    ModelArchitecture,
    ModelArtifact,
    ModelRecord,
    OSType,
    PhysicsFlag,
    RecordKind,
    SpecDecodingMethod,
    StorageRecommendation,
)
from modelinfo.physics import check_benchmark_physics, evaluate_quant_fit


def _profile():
    return load_runtime_config().hardware


def test_dense_30b_q4_fit_and_spec_decoding_anomaly() -> None:
    profile = _profile()
    model = ModelRecord(
        hf_repo_id="org/Muse-Glimmer-30B",
        display_name="Muse-Glimmer-30B",
        architecture=ModelArchitecture.DENSE,
        total_params_b=30.0,
        active_params_b=30.0,
        num_hidden_layers=64,
        num_key_value_heads=8,
        head_dim=128,
    )
    artifact = ModelArtifact(
        hf_repo_id="unsloth/Muse-Glimmer-30B-GGUF",
        filename="Muse-Glimmer-30B-Q4_K_M.gguf",
        artifact_type=ArtifactType.WEIGHTS,
        quantization="Q4_K_M",
        format="gguf",
        disk_size_gb=18.2,
        url="https://example.com/model.gguf",
    )

    est = evaluate_quant_fit(model, artifact, profile)
    assert est.record_kind == RecordKind.PHYSICS_ESTIMATE
    assert est.storage_recommendation == StorageRecommendation.NAS_OK
    assert est.fit_by_preset["balanced_96gb"] == FitStatus.FITS_COMFORTABLY
    assert est.decode_ceiling_tok_s_typical is not None
    assert 10.0 <= est.decode_ceiling_tok_s_typical <= 16.0
    assert est.kv_cache_is_approx is False

    # 70 tok/s WITHOUT speculative decoding -> flagged SPEC_DECODING_LIKELY
    unexplained = BenchmarkEntry(
        source_url="https://example.com/claim",
        evidence_quote="70 tok/s single user Q4_K_M on Strix Halo Windows",
        hardware_match=HardwareMatch.EXACT_STRIX_HALO,
        memory_mode=MemoryMode.FULL_UNIFIED_RAM,
        os=OSType.WINDOWS,
        quantization="Q4_K_M",
        disk_size_gb=18.2,
        spec_decoding_method=SpecDecodingMethod.NONE,
        decode_tok_s_single=70.0,
        concurrency=1,
    )
    assert check_benchmark_physics(unexplained, model, profile) == PhysicsFlag.SPEC_DECODING_LIKELY

    # 70 tok/s WITH DFlash 2 -> CONSISTENT
    explained = unexplained.model_copy(
        update={"spec_decoding_method": SpecDecodingMethod.DFLASH2}
    )
    assert check_benchmark_physics(explained, model, profile) == PhysicsFlag.CONSISTENT


def test_moe_122b_local_ssd_recommended_and_fast_ceiling() -> None:
    profile = _profile()
    model = ModelRecord(
        hf_repo_id="org/MegaMoE-122B-A10B",
        display_name="MegaMoE-122B-A10B",
        architecture=ModelArchitecture.MOE,
        total_params_b=122.0,
        active_params_b=10.0,
    )
    artifact = ModelArtifact(
        hf_repo_id="unsloth/MegaMoE-122B-A10B-GGUF",
        filename="MegaMoE-IQ4_XS.gguf",
        artifact_type=ArtifactType.WEIGHTS,
        quantization="IQ4_XS",
        format="gguf",
        disk_size_gb=65.0,
        url="https://example.com/moe.gguf",
    )

    est = evaluate_quant_fit(model, artifact, profile)
    assert est.storage_recommendation == StorageRecommendation.LOCAL_SSD_RECOMMENDED
    assert est.decode_ceiling_tok_s_typical is not None
    assert est.decode_ceiling_tok_s_typical > 30.0
    assert est.kv_cache_is_approx is True


def test_ssd_streaming_and_multi_node_usb4_isolation() -> None:
    profile = _profile()
    model = ModelRecord(
        hf_repo_id="org/Giant-250B-A20B",
        display_name="Giant-250B-A20B",
        architecture=ModelArchitecture.MOE,
        total_params_b=250.0,
        active_params_b=20.0,
    )
    artifact = ModelArtifact(
        hf_repo_id="org/Giant-250B-A20B-GGUF",
        filename="Giant-Q4_K_M.gguf",
        artifact_type=ArtifactType.WEIGHTS,
        quantization="Q4_K_M",
        format="gguf",
        disk_size_gb=145.0,
        url="https://example.com/giant.gguf",
    )

    est = evaluate_quant_fit(model, artifact, profile)
    assert est.storage_recommendation == StorageRecommendation.LOCAL_NVME_REQUIRED
    assert est.fit_by_preset["balanced_96gb"] == FitStatus.REQUIRES_SSD_STREAMING

    ssd_entry = BenchmarkEntry(
        source_url="https://example.com/ssd",
        evidence_quote="8 tok/s SSD streaming from Samsung 9100 Pro",
        hardware_match=HardwareMatch.EXACT_STRIX_HALO,
        memory_mode=MemoryMode.SSD_STREAMING,
        storage_note="Samsung 9100 Pro 1TB NVMe",
        os=OSType.LINUX,
        quantization="Q4_K_M",
        decode_tok_s_single=8.0,
    )
    assert check_benchmark_physics(ssd_entry, model, profile) == PhysicsFlag.SSD_STREAMING_BOUND

    usb4_entry = BenchmarkEntry(
        source_url="https://example.com/usb4",
        evidence_quote="2x Strix Halo USB4 pair running Q4_K_M at 19 tok/s",
        hardware_match=HardwareMatch.EXACT_STRIX_HALO,
        node_count=2,
        memory_mode=MemoryMode.FULL_UNIFIED_RAM,
        os=OSType.LINUX,
        quantization="Q4_K_M",
        decode_tok_s_single=19.0,
    )
    assert check_benchmark_physics(usb4_entry, model, profile) == PhysicsFlag.MULTI_NODE_USB4
