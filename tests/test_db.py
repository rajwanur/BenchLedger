"""Tests for SQLite schema, FTS5, artifacts, and provenance enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from modelinfo.db import Database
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
    RecordKind,
    SourceRecord,
    SourceTrustTier,
    SourceType,
    SpecDecodingMethod,
)


def test_measured_benchmark_requires_quote_and_source() -> None:
    with pytest.raises(ValidationError, match="evidence_quote"):
        BenchmarkEntry(
            record_kind=RecordKind.MEASURED,
            source_url="https://example.com/post",
            decode_tok_s_single=42.0,
        )

    with pytest.raises(ValidationError, match="source_id or source_url"):
        BenchmarkEntry(
            record_kind=RecordKind.MEASURED,
            evidence_quote="42 tok/s on Strix Halo",
            decode_tok_s_single=42.0,
        )


def test_db_roundtrip_and_fts_search(tmp_path: Path) -> None:
    db = Database(tmp_path / "test_modelinfo.db")
    db.initialize()

    model_id = db.upsert_model(
        ModelRecord(
            hf_repo_id="org/Demo-30B",
            display_name="Demo-30B",
            aliases=["Demo 30B"],
            architecture=ModelArchitecture.DENSE,
            total_params_b=30.0,
            active_params_b=30.0,
            num_hidden_layers=64,
            num_key_value_heads=8,
            head_dim=128,
            native_context_len=32768,
        )
    )
    loaded = db.get_model_by_repo("org/Demo-30B")
    assert loaded is not None
    assert loaded.id == model_id
    assert loaded.total_params_b == 30.0

    db.replace_model_artifacts(
        model_id,
        [
            ModelArtifact(
                hf_repo_id="unsloth/Demo-30B-GGUF",
                filename="Demo-30B-UD-Q4_K_XL.gguf",
                filenames=["Demo-30B-UD-Q4_K_XL.gguf"],
                artifact_type=ArtifactType.WEIGHTS,
                quantization="UD-Q4_K_XL",
                quantizer="unsloth",
                format="gguf",
                disk_size_gb=18.5,
                url="https://huggingface.co/unsloth/Demo-30B-GGUF/resolve/main/Demo-30B-UD-Q4_K_XL.gguf",
            )
        ],
    )
    artifacts = db.get_model_artifacts(model_id)
    assert len(artifacts) == 1
    assert artifacts[0].quantization == "UD-Q4_K_XL"

    src_id = db.upsert_source(
        SourceRecord(
            url="https://www.reddit.com/r/StrixHalo/comments/demo123/",
            source_type=SourceType.REDDIT,
            source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
            title="Strix Halo Demo-30B DFlash 2 benchmark",
        ),
        excerpt="70 tok/s with 4-bit quantization and DFlash 2 on Linux ROCm",
    )
    fts_hits = db.search_sources_fts("DFlash")
    assert len(fts_hits) == 1
    assert fts_hits[0].id == src_id

    entry_id = db.insert_benchmark_entry(
        BenchmarkEntry(
            model_id=model_id,
            source_id=src_id,
            source_url="https://www.reddit.com/r/StrixHalo/comments/demo123/",
            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
            node_count=1,
            memory_mode=MemoryMode.FULL_UNIFIED_RAM,
            os=OSType.LINUX,
            engine=EngineName.GUFO,
            backend=BackendType.ROCM_HIP,
            quantization="UD-Q4_K_XL",
            spec_decoding_method=SpecDecodingMethod.DFLASH2,
            decode_tok_s_single=70.0,
            prefill_tok_s=1100.0,
            evidence_quote="70 tok/s with 4-bit quantization and DFlash 2 on Linux ROCm",
            confidence_score=0.9,
            physics_flag=PhysicsFlag.CONSISTENT,
        )
    )
    assert entry_id > 0

    benches = db.get_benchmarks_for_model(model_id)
    assert len(benches) == 1
    assert benches[0].engine == EngineName.GUFO
    assert benches[0].spec_decoding_method == SpecDecodingMethod.DFLASH2
    assert benches[0].decode_tok_s_single == 70.0
