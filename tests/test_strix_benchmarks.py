"""Golden fixture tests for JohannesBertens/strix-benchmarks deterministic collector."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import httpx
import respx

from modelinfo.cache import DiskCache
from modelinfo.collectors.strix_benchmarks import (
    RAW_BASE,
    TREE_API_URL,
    StrixBenchmarksCollector,
)
from modelinfo.models import (
    BackendType,
    EngineName,
    HardwareMatch,
    ModelArchitecture,
    ModelRecord,
    OSType,
    SourceTrustTier,
    SpecDecodingMethod,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _nemochonk() -> ModelRecord:
    return ModelRecord(
        hf_repo_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        display_name="NemoChonk-Nano-95B-A7B-Preview",
        aliases=["NemoChonk Nano", "NemoChonk-Nano", "NemoChonk-Nano-95B-A7B-Preview"],
        architecture=ModelArchitecture.MOE,
        total_params_b=95.0,
        active_params_b=7.0,
    )


def _qwen38_flash_next() -> ModelRecord:
    return ModelRecord(
        hf_repo_id="Qwen/Qwen3.8-Flash-Next",
        display_name="Qwen3.8-Flash-Next",
        aliases=["Qwen3.8-Flash-Next", "Qwen3.8 Flash Next"],
        architecture=ModelArchitecture.MOE,
        total_params_b=80.0,
        active_params_b=3.0,
    )


def _tree_payload() -> dict:
    return {
        "tree": [
            # Older timestamp — must be ignored in favor of 20261223T083832.570411Z
            {"path": "results/nemochonk/crucible/20261220T010101.000000Z/speed/summary.json"},
            {"path": "results/nemochonk/crucible/20261220T010101.000000Z/run.json"},
            # Latest timestamp for nemochonk/crucible
            {"path": "results/nemochonk/crucible/20261223T083832.570411Z/speed/summary.json"},
            {"path": "results/nemochonk/crucible/20261223T083832.570411Z/run.json"},
            # Unrelated model speed.json
            {"path": "results/qwen3.8-flash-next/speed.json"},
        ]
    }


@respx.mock
def test_strix_benchmarks_layout_b_picks_latest_and_checks_model(tmp_path: Path) -> None:
    run_text = (FIXTURES / "strix_benchmarks_nemochonk_crucible_run.json").read_text(encoding="utf-8")
    summary_text = (FIXTURES / "strix_benchmarks_nemochonk_crucible_summary.json").read_text(encoding="utf-8")
    summary_cases = json.loads(summary_text)
    expected_pp = round(float(statistics.median([c["prefill_tps"] for c in summary_cases])), 2)
    expected_tg = round(float(statistics.median([c["decode_tps"] for c in summary_cases])), 2)

    respx.get(TREE_API_URL).mock(return_value=httpx.Response(200, json=_tree_payload()))
    older_route = respx.get(f"{RAW_BASE}/results/nemochonk/crucible/20261220T010101.000000Z/speed/summary.json").mock(
        return_value=httpx.Response(200, text="[]")
    )
    respx.get(f"{RAW_BASE}/results/nemochonk/crucible/20261223T083832.570411Z/speed/summary.json").mock(
        return_value=httpx.Response(200, text=summary_text)
    )
    respx.get(f"{RAW_BASE}/results/nemochonk/crucible/20261223T083832.570411Z/run.json").mock(
        return_value=httpx.Response(200, text=run_text)
    )

    collector = StrixBenchmarksCollector(DiskCache(tmp_path / "cache"))
    docs, entries, warns = collector.collect(_nemochonk())
    assert not warns
    assert not older_route.called
    assert len(docs) == 1
    assert len(entries) == 1

    entry = entries[0]
    assert entry.engine == EngineName.CRUCIBLE
    assert entry.engine_version == "0.51.2"
    assert entry.quantization == "4.41 bpw"
    assert entry.spec_decoding_method == SpecDecodingMethod.MTP
    assert entry.os == OSType.LINUX
    assert entry.backend == BackendType.ROCM_HIP
    assert entry.hardware_match == HardwareMatch.EXACT_STRIX_HALO
    assert entry.source_trust_tier == SourceTrustTier.VERIFIED_CURATED
    assert entry.published_at == "2026-12-23"
    assert entry.prefill_tok_s == expected_pp
    assert entry.decode_tok_s_single == expected_tg


@respx.mock
def test_strix_benchmarks_layout_a_qwen38_speed_json(tmp_path: Path) -> None:
    speed_text = (FIXTURES / "strix_benchmarks_qwen38_speed.json").read_text(encoding="utf-8")
    respx.get(TREE_API_URL).mock(return_value=httpx.Response(200, json=_tree_payload()))
    respx.get(f"{RAW_BASE}/results/qwen3.8-flash-next/speed.json").mock(
        return_value=httpx.Response(200, text=speed_text)
    )

    collector = StrixBenchmarksCollector(DiskCache(tmp_path / "cache"))
    docs, entries, warns = collector.collect(_qwen38_flash_next())
    assert not warns
    assert len(docs) == 1
    assert len(entries) >= 1
    assert any(e.engine == EngineName.CRUCIBLE for e in entries)
    assert all(e.hardware_match == HardwareMatch.EXACT_STRIX_HALO for e in entries)
    assert all(e.source_trust_tier == SourceTrustTier.VERIFIED_CURATED for e in entries)


@respx.mock
def test_strix_benchmarks_skips_unrelated_models_and_mismatched_run_model(tmp_path: Path) -> None:
    # 1. Completely unrelated model gets 0 docs and 0 entries.
    respx.get(TREE_API_URL).mock(return_value=httpx.Response(200, json=_tree_payload()))
    unrelated = ModelRecord(
        hf_repo_id="Qwen/Qwen2.5-32B-Instruct",
        display_name="Qwen2.5-32B-Instruct",
        aliases=["Qwen2.5-32B-Instruct", "Qwen2.5-32B"],
        architecture=ModelArchitecture.DENSE,
        total_params_b=32.0,
        active_params_b=32.0,
    )
    collector = StrixBenchmarksCollector(DiskCache(tmp_path / "cache"))
    docs, entries, warns = collector.collect(unrelated)
    assert not warns
    assert docs == []
    assert entries == []

    # 2. If run.json names a different model, reject even if slug matched.
    mismatched_run = json.dumps({"model": "org/Some-Other-Model", "engine": "crucible", "version": "0.51.2"})
    summary_text = (FIXTURES / "strix_benchmarks_nemochonk_crucible_summary.json").read_text(encoding="utf-8")
    respx.get(f"{RAW_BASE}/results/nemochonk/crucible/20261223T083832.570411Z/speed/summary.json").mock(
        return_value=httpx.Response(200, text=summary_text)
    )
    respx.get(f"{RAW_BASE}/results/nemochonk/crucible/20261223T083832.570411Z/run.json").mock(
        return_value=httpx.Response(200, text=mismatched_run)
    )
    collector2 = StrixBenchmarksCollector(DiskCache(tmp_path / "cache2"))
    docs2, entries2, warns2 = collector2.collect(_nemochonk())
    assert not warns2
    assert docs2 == []
    assert entries2 == []
