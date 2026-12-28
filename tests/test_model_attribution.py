"""Golden fixture tests for model attribution: a benchmark row may only be created from evidence about the researched model.

Fixtures are verbatim excerpts of upstream READMEs BenchLedger actually parsed on 2026-12-28:
peonist-ai/halogen-server, peonist-ai/halogen-flash-server and Niko1221/Strata. They previously produced
`engine=halogen` rows for NemoChonk (a model neither Halogen README mentions) and "9060 tok/s prefill" rows
for every model from Strata's supported-hardware table.
"""

from __future__ import annotations

from pathlib import Path

from modelinfo.collectors.base import CollectedDocument
from modelinfo.config import load_runtime_config
from modelinfo.extractor.patterns import parse_speed_cell
from modelinfo.extractor.tables import extract_from_markdown_tables
from modelinfo.extractor.verifier import extract_from_document, verify_entry
from modelinfo.models import (
    BenchmarkEntry,
    EngineName,
    ModelArchitecture,
    ModelRecord,
    RecordKind,
    SourceTrustTier,
    SourceType,
)

FIXTURES = Path(__file__).parent / "fixtures"

HALOGEN_SERVER_URL = "https://github.com/peonist-ai/halogen-server/blob/main/README.md"
HALOGEN_FLASH_URL = "https://github.com/peonist-ai/halogen-flash-server/blob/main/README.md"
STRATA_README_URL = "https://github.com/Niko1221/Strata/blob/main/README.md"


def _nemochonk() -> ModelRecord:
    return ModelRecord(
        hf_repo_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        display_name="NemoChonk-Nano-95B-A7B-Preview",
        aliases=["NemoChonk Nano 95B A7B Preview", "NemoChonk-Nano-95B-A7B", "NemoChonk-Nano-95B-A7B-Preview"],
        architecture=ModelArchitecture.MOE,
        total_params_b=95.0,
        active_params_b=7.0,
    )


def _qwen38_27b() -> ModelRecord:
    return ModelRecord(
        hf_repo_id="Qwen/Qwen3.8-27B",
        display_name="Qwen3.8-27B",
        aliases=["Qwen3.8-27B", "Qwen3.8 27B"],
        architecture=ModelArchitecture.DENSE,
        total_params_b=27.0,
        active_params_b=27.0,
    )


def _heuristic_cfg():
    cfg = load_runtime_config()
    cfg.settings = cfg.settings.model_copy(update={"extractor_mode": "heuristic_only"})
    return cfg


def _readme_doc(name: str, url: str) -> CollectedDocument:
    return CollectedDocument(
        url=url,
        source_type=SourceType.GITHUB,
        source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
        text=(FIXTURES / name).read_text(encoding="utf-8"),
    )


def test_halogen_readme_yields_nothing_for_a_model_it_never_mentions() -> None:
    cfg = _heuristic_cfg()
    for name, url in (
        ("halogen_server_readme_excerpt.md", HALOGEN_SERVER_URL),
        ("halogen_flash_server_readme_excerpt.md", HALOGEN_FLASH_URL),
    ):
        entries = extract_from_document(_readme_doc(name, url), _nemochonk(), cfg, source_id=1)
        assert entries == [], f"{name}: {[(e.engine.value, e.decode_tok_s_single, e.evidence_quote) for e in entries]}"


def test_document_gate_also_holds_for_the_markdown_table_extractor_called_directly() -> None:
    text = (FIXTURES / "halogen_server_readme_excerpt.md").read_text(encoding="utf-8")
    entries = extract_from_markdown_tables(
        text,
        model=_nemochonk(),
        source_url=HALOGEN_SERVER_URL,
        trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
        source_id=1,
    )
    assert entries == []


def test_manual_inbox_can_still_assume_model_match() -> None:
    # Pasted Discord evidence is attributed by the user, so the document gate stays an explicit opt-out.
    cfg = _heuristic_cfg()
    entries = extract_from_document(
        _readme_doc("halogen_server_readme_excerpt.md", HALOGEN_SERVER_URL),
        _nemochonk(),
        cfg,
        source_id=1,
        assume_model_match=True,
    )
    assert entries


def test_engine_name_in_a_column_header_is_not_a_speed_column() -> None:
    # `| 0.20.7, the default configuration | halogen-flash |` matched "gen" inside "halogen-flash" as a decode column.
    cfg = _heuristic_cfg()
    flash_next = ModelRecord(
        hf_repo_id="Qwen/Qwen3.8-Flash-Next",
        display_name="Qwen3.8-Flash-Next",
        aliases=["Qwen3.8-Flash-Next", "Qwen3.8 Flash Next"],
        architecture=ModelArchitecture.MOE,
        total_params_b=80.0,
        active_params_b=4.0,
    )
    entries = extract_from_document(
        _readme_doc("halogen_flash_server_readme_excerpt.md", HALOGEN_FLASH_URL),
        flash_next,
        cfg,
        source_id=1,
        assume_model_match=True,
    )
    assert entries == []


def test_supported_hardware_table_is_not_a_benchmark_table() -> None:
    # "Su*pp*orted hardware" was treated as a prefill column: "RX 9060 / 9070" became a 9060 tok/s Strix Halo prefill.
    cfg = _heuristic_cfg()
    text = (FIXTURES / "strata_readme_excerpt.md").read_text(encoding="utf-8")
    assert "NemoChonk-Nano-95B-A7B-Preview" in text  # the document does mention the model, so the row gate must catch it

    entries = extract_from_document(_readme_doc("strata_readme_excerpt.md", STRATA_README_URL), _nemochonk(), cfg, source_id=1)
    assert entries == [], [(e.engine.value, e.prefill_tok_s, e.evidence_quote) for e in entries]


def test_speed_cells_in_time_units_are_not_tokens_per_second() -> None:
    # Wall-clock latencies from the Halogen comparison table were stored as tok/s.
    assert parse_speed_cell("**57.9 s**") is None
    assert parse_speed_cell("8.1 s") is None
    assert parse_speed_cell("**19 s**") is None
    assert parse_speed_cell("**2.1 s** (first token in **1.2 s**)") is None
    assert parse_speed_cell("6.8 min") is None
    assert parse_speed_cell("410 ms") is None

    # Genuine rates and unit-less table cells keep parsing.
    assert parse_speed_cell("**566 t/s**") == 566.0
    assert parse_speed_cell("**100 tok/s** writing code") == 100.0
    assert parse_speed_cell("31.71") == 31.71
    assert parse_speed_cell("`662` → **`1,204`** (**+82%**)") == 1204.0


def test_seconds_comparison_rows_do_not_become_benchmarks() -> None:
    cfg = _heuristic_cfg()
    entries = extract_from_document(
        _readme_doc("halogen_server_readme_excerpt.md", HALOGEN_SERVER_URL),
        _qwen38_27b(),
        cfg,
        source_id=1,
    )
    assert not any(e.prefill_tok_s in (57.9, 84.0, 133.7) for e in entries)
    assert not any("KyaniteLabs" in (e.evidence_quote or "") or "q38rocm" in (e.evidence_quote or "") for e in entries)
    # The genuine decode table for the model Halogen actually serves still yields its rows.
    assert {e.decode_tok_s_single for e in entries if e.engine == EngineName.HALOGEN} >= {31.71, 26.88, 10.58}


def test_row_naming_another_project_never_inherits_the_source_engine() -> None:
    cfg = _heuristic_cfg()
    comparison = """
On a 32K prompt, against the fastest numbers anyone else has published for this model:

| | prefill tok/s | decode tok/s |
|---|---|---|
| **halogen** (6.32 bpw) | 566 | 30.98 |
| [KyaniteLabs](https://github.com/KyaniteLabs/qwen38-27b-strix-halo) (Q4_K_XL) | 390 | 14.02 |
| [q38rocm](https://github.com/julianmb/q38rocm) (4.26 bpw) | 245 | 30.56 |
| [Qwen3.8-27B HT4](https://huggingface.co/peonist-ai/halogen-qwen3.8-27b-ht4) | 560 | 30.1 |
"""
    doc = CollectedDocument(
        url=HALOGEN_SERVER_URL,
        source_type=SourceType.GITHUB,
        source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
        text=comparison,
    )
    entries = extract_from_document(doc, _qwen38_27b(), cfg, source_id=1, assume_model_match=True)
    by_decode = {e.decode_tok_s_single: e.engine for e in entries}

    assert by_decode[30.98] == EngineName.HALOGEN
    assert by_decode[14.02] == EngineName.OTHER
    assert by_decode[30.56] == EngineName.OTHER
    # A link to the engine's own checkpoint is not another implementation; the URL engine still applies.
    assert by_decode[30.1] == EngineName.HALOGEN

    # The verifier's URL fallback must not undo the guard either.
    draft = BenchmarkEntry(
        source_url=HALOGEN_SERVER_URL,
        evidence_quote="| [q38rocm](https://github.com/julianmb/q38rocm) (4.26 bpw) | 245 tok/s | 30.56 tok/s |",
        prefill_tok_s=245.0,
        decode_tok_s_single=30.56,
        record_kind=RecordKind.MEASURED,
    )
    checked = verify_entry(draft, draft.evidence_quote or "", _qwen38_27b(), cfg.hardware)
    assert checked is not None
    assert checked.engine == EngineName.OTHER


def test_speed_column_headers_observed_in_real_sources() -> None:
    from modelinfo.extractor.tables import _speed_col_kind

    # Genuine speed columns keep their kind (headers seen in cached upstream tables).
    assert _speed_col_kind("decode (tok/s)") == "tg"
    assert _speed_col_kind("prefill 32k (tok/s)") == "pp"
    assert _speed_col_kind("16k prefill<br>(tok/s)") == "pp"
    assert _speed_col_kind("1 stream<br>t=0 / sampled (tok/s)") == "tg"
    assert _speed_col_kind("aggregate (tok/s)") == "tg"
    assert _speed_col_kind("mean t/s") == "tg"
    assert _speed_col_kind("PP") == "pp"
    assert _speed_col_kind("Prompt processing") == "pp"
    assert _speed_col_kind("tg128") == "tg"

    # Headers that merely contain a keyword substring are not speed columns.
    for header in (
        "Supported hardware",
        "halogen-flash",
        "halogen",
        "what happens",
        "llama.cpp hip",
        "generation and serving",
        "decode mode",
        "prompt (tokens)",
        "content / prompt",
        "**total**",
        "col_0",
    ):
        assert _speed_col_kind(header) is None, header


def test_prose_naming_another_project_does_not_take_the_page_engine() -> None:
    cfg = _heuristic_cfg()
    prose = "\n".join(
        [
            "# halogen",
            "",
            "halogen is the fastest way to run Qwen3.8-27B on AMD Strix Halo.",
            "",
            "KyaniteLabs (https://github.com/KyaniteLabs/qwen38-27b-strix-halo) reaches 14.02 tok/s decode on the same machine.",
            "",
        ]
    )
    doc = CollectedDocument(
        url=HALOGEN_SERVER_URL,
        source_type=SourceType.GITHUB,
        source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
        text=prose,
    )
    entries = extract_from_document(doc, _qwen38_27b(), cfg, source_id=1)
    assert [e.engine for e in entries] == [EngineName.OTHER]


def test_crucible_readme_matches_nemochonk_nano_via_generated_aliases() -> None:
    from modelinfo.hf_profiler import _generate_aliases

    aliases = _generate_aliases("mistralai/NemoChonk-Nano-95B-A7B-Preview")
    assert "NemoChonk Nano" in aliases
    assert "NemoChonk-Nano" in aliases
    # Family-only names must stay excluded when stripping trailing parameter counts.
    assert "Qwen2.5" not in _generate_aliases("Qwen/Qwen2.5-32B-Instruct")
    assert "Qwen4" not in _generate_aliases("Qwen/Qwen4-35B-A3B")

    model = _nemochonk().model_copy(update={"aliases": aliases})
    doc = CollectedDocument(
        url="https://github.com/jaedync/crucible-strix-halo/blob/main/README.md",
        source_type=SourceType.GITHUB,
        source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
        text=(FIXTURES / "crucible_readme_excerpt.md").read_text(encoding="utf-8"),
    )
    entries = extract_from_document(doc, model, _heuristic_cfg(), source_id=1)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.engine == EngineName.CRUCIBLE
    assert entry.prefill_tok_s == 3472.0
    assert entry.decode_tok_s_single == 91.6
    assert entry.context_length is None
