"""Golden fixture tests for model attribution: a benchmark row may only be created from evidence about the researched model.

Fixtures are verbatim excerpts of upstream READMEs Modelinfo actually parsed on 2026-12-28:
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
