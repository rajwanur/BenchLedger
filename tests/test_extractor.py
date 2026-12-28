"""Golden fixture tests for Tier 1 tables, Tier 2 heuristic/LLM extraction, verifier & Discord inbox."""

from __future__ import annotations

from pathlib import Path

from modelinfo.collectors.base import CollectedDocument
from modelinfo.collectors.manual import ingest_manual_evidence
from modelinfo.config import load_runtime_config
from modelinfo.db import Database
from modelinfo.extractor.verifier import deduplicate_entries, extract_from_document, verify_entry
from modelinfo.models import (
    BackendType,
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelArchitecture,
    ModelRecord,
    OSType,
    PhysicsFlag,
    RecordKind,
    SourceTrustTier,
    SourceType,
    SpecDecodingMethod,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _muse_model() -> ModelRecord:
    return ModelRecord(
        hf_repo_id="org/Muse-Glimmer-30B",
        display_name="Muse-Glimmer-30B",
        aliases=["Muse-Glimmer-30B", "Muse Glimmer 30B"],
        architecture=ModelArchitecture.DENSE,
        total_params_b=30.0,
        active_params_b=30.0,
        num_hidden_layers=64,
        num_key_value_heads=8,
        head_dim=128,
    )


def _giant_model() -> ModelRecord:
    return ModelRecord(
        hf_repo_id="org/Giant-250B",
        display_name="Giant-250B",
        aliases=["Giant-250B"],
        architecture=ModelArchitecture.MOE,
        total_params_b=250.0,
        active_params_b=20.0,
    )


def _heuristic_cfg():
    cfg = load_runtime_config()
    cfg.settings = cfg.settings.model_copy(update={"extractor_mode": "heuristic_only"})
    return cfg


def test_tier1_markdown_table_extraction() -> None:
    cfg = _heuristic_cfg()
    text = (FIXTURES / "reddit_strix_table.md").read_text(encoding="utf-8")

    doc = CollectedDocument(
        url="https://www.reddit.com/r/StrixHalo/comments/1ytdr0v/",
        source_type=SourceType.REDDIT,
        source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
        text=text,
    )
    entries = extract_from_document(doc, _muse_model(), cfg)
    assert len(entries) == 3

    gufo = next(e for e in entries if e.engine == EngineName.GUFO)
    assert gufo.os == OSType.LINUX
    assert gufo.backend == BackendType.ROCM_HIP
    assert gufo.spec_decoding_method == SpecDecodingMethod.DFLASH2
    assert gufo.decode_tok_s_single == 70.0
    assert gufo.prefill_tok_s == 1250.0
    assert gufo.physics_flag == PhysicsFlag.CONSISTENT

    llama = next(e for e in entries if e.engine == EngineName.LLAMA_CPP)
    assert llama.os == OSType.WINDOWS
    assert llama.backend == BackendType.VULKAN
    assert llama.decode_tok_s_single == 17.0

    # Verify SSD streaming detection on Giant-250B
    giant_entries = extract_from_document(doc, _giant_model(), cfg)
    assert len(giant_entries) == 1
    assert giant_entries[0].engine == EngineName.STRATA
    assert giant_entries[0].memory_mode == MemoryMode.SSD_STREAMING
    assert giant_entries[0].physics_flag == PhysicsFlag.SSD_STREAMING_BOUND


def test_tier2_dflash2_vs_vanilla_and_anomaly_flag() -> None:
    cfg = _heuristic_cfg()
    text = (FIXTURES / "dflash2_vs_vanilla.txt").read_text(encoding="utf-8")
    doc = CollectedDocument(
        url="https://example.com/compare",
        source_type=SourceType.SEARXNG_WEB,
        text=text,
    )
    entries = extract_from_document(doc, _muse_model(), cfg)
    assert len(entries) == 3

    vanilla = next(e for e in entries if e.decode_tok_s_single == 17.0)
    assert vanilla.spec_decoding_method == SpecDecodingMethod.NONE
    assert vanilla.os == OSType.WINDOWS
    assert vanilla.backend == BackendType.VULKAN
    assert vanilla.physics_flag == PhysicsFlag.CONSISTENT

    dflash = next(e for e in entries if e.spec_decoding_method == SpecDecodingMethod.DFLASH2)
    assert dflash.engine == EngineName.GUFO
    assert dflash.decode_tok_s_single == 70.0
    assert dflash.physics_flag == PhysicsFlag.CONSISTENT

    unexplained = next(
        e for e in entries if e.decode_tok_s_single == 70.0 and e.spec_decoding_method != SpecDecodingMethod.DFLASH2
    )
    assert unexplained.physics_flag == PhysicsFlag.SPEC_DECODING_LIKELY


def test_usb4_two_node_isolated() -> None:
    cfg = _heuristic_cfg()
    text = (FIXTURES / "usb4_two_node.txt").read_text(encoding="utf-8")
    doc = CollectedDocument(
        url="https://github.com/hyukudan/strix-halo-engine-lab",
        source_type=SourceType.GITHUB,
        source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
        text=text,
    )
    entries = extract_from_document(doc, _muse_model(), cfg, assume_model_match=True)
    assert len(entries) == 1
    assert entries[0].engine == EngineName.STRIX_HALO_ENGINE_LAB
    assert entries[0].node_count == 2
    assert entries[0].physics_flag == PhysicsFlag.MULTI_NODE_USB4


def test_verifier_rejects_hallucinated_number_and_quote() -> None:
    cfg = load_runtime_config()
    raw = "Muse-Glimmer-30B runs at 17 tok/s on Strix Halo Windows Vulkan Q4_K_M."

    bad_num = BenchmarkEntry(
        source_url="https://example.com",
        evidence_quote=raw,
        decode_tok_s_single=999.0,
        record_kind=RecordKind.MEASURED,
    )
    assert verify_entry(bad_num, raw, _muse_model(), cfg.hardware) is None

    bad_quote = BenchmarkEntry(
        source_url="https://example.com",
        evidence_quote="Totally fabricated quote 55 tok/s",
        decode_tok_s_single=55.0,
        record_kind=RecordKind.MEASURED,
    )
    assert verify_entry(bad_quote, raw, _muse_model(), cfg.hardware) is None


def test_deduplicate_entries_merges_near_duplicates() -> None:
    base = BenchmarkEntry(
        source_url="https://a.example",
        source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
        engine=EngineName.GUFO,
        backend=BackendType.ROCM_HIP,
        os=OSType.LINUX,
        quantization="Q4_K_M",
        spec_decoding_method=SpecDecodingMethod.DFLASH2,
        memory_mode=MemoryMode.FULL_UNIFIED_RAM,
        decode_tok_s_single=70.0,
        confidence_score=0.9,
        evidence_quote="70 tok/s",
    )
    dup = base.model_copy(
        update={
            "source_url": "https://b.example",
            "source_trust_tier": SourceTrustTier.COMMUNITY_MEASURED,
            "decode_tok_s_single": 70.5,
            "confidence_score": 0.6,
        }
    )
    kept = deduplicate_entries([dup, base])
    assert len(kept) == 1
    assert kept[0].source_url == "https://a.example"


def test_manual_discord_inbox_end_to_end(tmp_path: Path) -> None:
    cfg = _heuristic_cfg()
    cfg.settings = cfg.settings.model_copy(
        update={
            "modelinfo_db_path": tmp_path / "db.sqlite",
            "modelinfo_cache_dir": tmp_path / "cache",
        }
    )
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()
    model = _muse_model()
    model.id = db.upsert_model(model)

    snippet = (FIXTURES / "discord_snippet.txt").read_text(encoding="utf-8")
    source, entries = ingest_manual_evidence(
        db=db,
        model=model,
        cfg=cfg,
        text=snippet,
        channel="strix-halo-bench",
        author="tester",
    )
    assert source.source_type == SourceType.DISCORD_MANUAL
    assert len(entries) == 1
    assert entries[0].engine == EngineName.CRUCIBLE
    assert entries[0].spec_decoding_method == SpecDecodingMethod.DFLASH2
    assert entries[0].prefill_tok_s == 1350.0
    assert entries[0].decode_tok_s_single == 64.2
    assert entries[0].cli_or_config_snippet is not None
    assert "crucible-server" in entries[0].cli_or_config_snippet
    assert len(db.get_benchmarks_for_model(model.id)) == 1


def test_non_benchmark_table_and_after_arrow_speed_parsing() -> None:
    from modelinfo.extractor.patterns import parse_speed_cell

    assert parse_speed_cell("`662` → **`1,204`** (**+82%**)") == 1204.0
    assert parse_speed_cell("BF16 / EXL3 4.09") is None

    cfg = _heuristic_cfg()
    model = ModelRecord(
        hf_repo_id="thinkingmachines/Inkling-2-Mini",
        display_name="Inkling-2-Mini",
        aliases=["Inkling-2-Mini", "Inkling 2 Mini"],
        architecture=ModelArchitecture.MOE,
        total_params_b=26.39,
        active_params_b=3.0,
    )
    mixed_md = """
# Strata Benchmarks

| Hardware | Setup Guide |
| --- | --- |
| AMD Radeon RX 9060 / 9070 · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 | [NV setup](docs/NV.md) |

| Hardware | Quant | PP | TG |
| --- | --- | --- | --- |
| AMD Strix Halo 8060S (128 GB UMA) | IQ2_XXS | `662` → **`1,204`** (+82%) | `48.7` → **`80.7`** |
| NVIDIA RTX 5090 (32 GB) | IQ2_XXS | `4,236` → **`3,941`** | `280.5` → **`355.0`** |
"""
    doc = CollectedDocument(
        url="https://github.com/Niko1221/Strata/releases/tag/v0.2.44",
        source_type=SourceType.GITHUB,
        source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
        text=mixed_md,
    )
    entries = extract_from_document(doc, model, cfg, assume_model_match=True)
    # Setup guide rows MUST be ignored; only the 2 speed rows survive
    assert len(entries) == 2
    strix = next(e for e in entries if e.hardware_match == HardwareMatch.EXACT_STRIX_HALO)
    assert strix.engine == EngineName.STRATA
    assert strix.prefill_tok_s == 1204.0
    assert strix.decode_tok_s_single == 80.7
    rtx = next(e for e in entries if e.hardware_match == HardwareMatch.OTHER_GPU)
    assert rtx.decode_tok_s_single == 355.0


def test_verifier_rejects_zero_speed_and_infers_engine_from_url() -> None:
    cfg = load_runtime_config()
    model = ModelRecord(
        hf_repo_id="thinkingmachines/Inkling-2-Mini",
        display_name="Inkling-2-Mini",
        total_params_b=26.39,
    )
    raw = "Inkling-2-Mini runs great on Linux ROCm with DFlash 2"
    zero_speed = BenchmarkEntry(
        source_url="https://github.com/jaedync/crucible-strix-halo/blob/main/README.md",
        evidence_quote=raw,
        record_kind=RecordKind.MEASURED,
    )
    assert verify_entry(zero_speed, raw, model, cfg.hardware) is None

    raw2 = "Inkling-2-Mini DFlash2 92.1 tok/s prefill 1025"
    good = BenchmarkEntry(
        source_url="https://github.com/jaedync/crucible-strix-halo/blob/main/README.md",
        evidence_quote=raw2,
        prefill_tok_s=1025.0,
        decode_tok_s_single=92.1,
        quantization="UD- (truncated in source)",
        record_kind=RecordKind.MEASURED,
    )
    checked = verify_entry(good, raw2, model, cfg.hardware)
    assert checked is not None
    assert checked.engine == EngineName.CRUCIBLE
    assert checked.hardware_match == HardwareMatch.EXACT_STRIX_HALO
    assert checked.quantization is None


def test_tier1_first_skips_llm_and_respects_signal_and_allow_llm() -> None:
    cfg = _heuristic_cfg()

    class _SpyLLM:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def enabled(self) -> bool:
            return True

        def extract(self, *args, **kwargs):
            self.calls += 1
            return []

    # 1. Markdown table doc already parsed by Tier 1 -> LLM is NOT called.
    spy = _SpyLLM()
    table_doc = CollectedDocument(
        url="https://www.reddit.com/r/StrixHalo/comments/1ytdr0v/",
        source_type=SourceType.REDDIT,
        source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
        text=(FIXTURES / "reddit_strix_table.md").read_text(encoding="utf-8"),
    )
    entries = extract_from_document(table_doc, _muse_model(), cfg, llm_extractor=spy)
    assert len(entries) == 3
    assert spy.calls == 0

    # 2. Document mentioning model with NO speed/benchmark signal -> LLM is NOT called.
    no_signal_doc = CollectedDocument(
        url="https://example.com/overview",
        source_type=SourceType.SEARXNG_WEB,
        text="Muse-Glimmer-30B is an open-weight model released with Apache-2.0 license and vision support.",
    )
    assert extract_from_document(no_signal_doc, _muse_model(), cfg, llm_extractor=spy) == []
    assert spy.calls == 0

    # 3. Prose with speed signal and allow_llm=False -> skips LLM, runs heuristic fallback.
    prose_doc = CollectedDocument(
        url="https://example.com/compare",
        source_type=SourceType.SEARXNG_WEB,
        text=(FIXTURES / "dflash2_vs_vanilla.txt").read_text(encoding="utf-8"),
    )
    h_entries = extract_from_document(prose_doc, _muse_model(), cfg, llm_extractor=spy, allow_llm=False)
    assert len(h_entries) == 3
    assert spy.calls == 0

    # 4. Same prose with allow_llm=True -> calls LLM once (and falls back to heuristic since spy returns []).
    h_entries2 = extract_from_document(prose_doc, _muse_model(), cfg, llm_extractor=spy, allow_llm=True)
    assert len(h_entries2) == 3
    assert spy.calls == 1


def test_expand_search_queries_caches_and_caps_to_three(tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace

    from modelinfo.cache import DiskCache
    from modelinfo.config import AppSettings
    from modelinfo.extractor.llm_client import LLMExtractor

    settings = AppSettings(
        extractor_mode="cloud_api",
        llm_api_key="sk-test",
        llm_model="test-model",
    )
    extractor = LLMExtractor(settings)
    calls = 0

    class _FakeCompletions:
        def create(self, **kwargs):
            nonlocal calls
            calls += 1
            payload = {
                "queries": [
                    '"NemoChonk Nano" "Strix Halo" Strata',
                    '"Mistral 5 Nano" gfx1151 Crucible benchmark',
                    '"NemoChonk-Nano" Windows Vulkan tok/s',
                    "extra fourth query should be dropped",
                ]
            }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

    extractor._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cache = DiskCache(tmp_path / "cache")
    model = ModelRecord(
        hf_repo_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        display_name="NemoChonk-Nano-95B-A7B-Preview",
        aliases=["NemoChonk Nano", "NemoChonk-Nano-95B-A7B-Preview"],
    )

    q1 = extractor.expand_search_queries(model, cache=cache)
    q2 = extractor.expand_search_queries(model, cache=cache)
    assert len(q1) == 3
    assert q1 == q2
    assert calls == 1
