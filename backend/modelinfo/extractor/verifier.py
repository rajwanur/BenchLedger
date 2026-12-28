"""Citation verifier, physics sanity-flagger, confidence scorer, and deduplicator."""

from __future__ import annotations

import re

from modelinfo.collectors.base import CollectedDocument
from modelinfo.config import HardwareProfile, RuntimeConfig
from modelinfo.extractor.heuristic import extract_heuristic
from modelinfo.extractor.llm_client import LLMExtractor
from modelinfo.extractor.patterns import (
    clean_quant_label,
    detect_hardware_match,
    document_mentions_model,
    infer_engine_from_url,
    infer_hardware_from_url,
    row_names_other_project,
)
from modelinfo.extractor.tables import extract_from_markdown_tables, extract_from_structured_tables
from modelinfo.models import (
    BackendType,
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    ModelRecord,
    OSType,
    PhysicsFlag,
    SourceTrustTier,
    SpecDecodingMethod,
)
from modelinfo.physics import check_benchmark_physics

_TRUST_WEIGHT: dict[SourceTrustTier, float] = {
    SourceTrustTier.VERIFIED_CURATED: 0.35,
    SourceTrustTier.OFFICIAL_ENGINE: 0.32,
    SourceTrustTier.LEADERBOARD: 0.30,
    SourceTrustTier.COMMUNITY_MEASURED: 0.22,
    SourceTrustTier.COMMUNITY_UNVERIFIED: 0.12,
}

_BENCHMARK_SIGNAL_RE = re.compile(
    r"\b(?:tok/s|t/s|tps|tokens/s|tokens\s+per\s+second|prefill|decode|pp\d+|tg\d+|prompt\s+processing|generation)\b",
    re.IGNORECASE,
)


def has_benchmark_signal(text: str) -> bool:
    """True when text contains at least one number and a throughput/benchmark keyword."""
    return bool(text and re.search(r"\d", text) and _BENCHMARK_SIGNAL_RE.search(text))


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _number_in_quote(value: float | None, quote: str) -> bool:
    if value is None:
        return True
    cleaned_quote = quote.replace(",", "")
    if str(int(value)) == str(value).rstrip(".0") and re.search(rf"(?<!\d){int(value)}(?:\.0+)?(?!\d)", cleaned_quote):
        return True
    for candidate in (f"{value:g}", f"{value:.1f}", f"{value:.2f}", str(int(round(value))) if value.is_integer() else ""):
        if candidate and re.search(rf"(?<!\d){re.escape(candidate)}(?!\d)", cleaned_quote):
            return True
    return False


def compute_confidence(entry: BenchmarkEntry) -> float:
    score = _TRUST_WEIGHT.get(entry.source_trust_tier, 0.20)
    if entry.hardware_match == HardwareMatch.EXACT_STRIX_HALO:
        score += 0.20
    elif entry.hardware_match == HardwareMatch.SIMILAR_UNIFIED_MEM:
        score += 0.08

    if entry.os != OSType.UNKNOWN:
        score += 0.08
    if entry.engine != EngineName.OTHER:
        score += 0.08
    if entry.backend != BackendType.UNKNOWN:
        score += 0.06
    if entry.quantization:
        score += 0.08
    if entry.spec_decoding_method != SpecDecodingMethod.UNKNOWN:
        score += 0.06
    if entry.cli_or_config_snippet:
        score += 0.05
    if entry.physics_flag == PhysicsFlag.CONSISTENT:
        score += 0.04
    elif entry.physics_flag == PhysicsFlag.SPEC_DECODING_LIKELY:
        score -= 0.10
    elif entry.physics_flag == PhysicsFlag.INCOMPLETE_ENV:
        score -= 0.08

    return round(max(0.05, min(1.0, score)), 2)


def verify_entry(
    entry: BenchmarkEntry,
    raw_text: str,
    model: ModelRecord,
    profile: HardwareProfile,
    require_quote_in_text: bool = True,
) -> BenchmarkEntry | None:
    """Validate verbatim quote & reported speed numbers, attach URL context, physics flag, and confidence."""
    if not entry.evidence_quote or not entry.evidence_quote.strip():
        return None
    if entry.prefill_tok_s is None and entry.decode_tok_s_single is None and entry.decode_tok_s_total is None:
        return None

    if require_quote_in_text and _norm_ws(entry.evidence_quote) not in _norm_ws(raw_text):
        return None
    if not _number_in_quote(entry.decode_tok_s_single, entry.evidence_quote):
        return None
    if not _number_in_quote(entry.decode_tok_s_total, entry.evidence_quote):
        return None
    if not _number_in_quote(entry.prefill_tok_s, entry.evidence_quote):
        return None

    cleaned_quant = clean_quant_label(entry.quantization)

    engine = entry.engine
    if (
        engine == EngineName.OTHER
        and entry.source_url
        and not row_names_other_project(entry.evidence_quote or "", entry.source_url)
    ):
        engine = infer_engine_from_url(entry.source_url) or engine

    hw_from_quote = detect_hardware_match(entry.evidence_quote)
    hw_match = entry.hardware_match
    if hw_from_quote in (HardwareMatch.OTHER_GPU, HardwareMatch.SIMILAR_UNIFIED_MEM):
        hw_match = hw_from_quote
    elif hw_match == HardwareMatch.UNKNOWN:
        if hw_from_quote != HardwareMatch.UNKNOWN:
            hw_match = hw_from_quote
        elif entry.source_url:
            hw_match = infer_hardware_from_url(entry.source_url) or hw_match

    # Reject obvious PP-as-TG mixups on Strix Halo (> 500 tok/s single-user decode for >10B models)
    if (
        hw_match == HardwareMatch.EXACT_STRIX_HALO
        and entry.decode_tok_s_single is not None
        and entry.decode_tok_s_single > 500.0
        and (model.total_params_b or 0.0) > 10.0
    ):
        return None

    normalized = entry.model_copy(
        update={
            "engine": engine,
            "hardware_match": hw_match,
            "quantization": cleaned_quant,
        }
    )
    flag = check_benchmark_physics(normalized, model, profile)
    updated = normalized.model_copy(update={"physics_flag": flag})
    updated = updated.model_copy(update={"confidence_score": compute_confidence(updated)})
    return updated


def deduplicate_entries(entries: list[BenchmarkEntry]) -> list[BenchmarkEntry]:
    """Deduplicate identical benchmark configurations whose speeds agree within 2%."""
    kept: list[BenchmarkEntry] = []
    sorted_entries = sorted(
        entries,
        key=lambda e: (_TRUST_WEIGHT.get(e.source_trust_tier, 0.0), e.confidence_score),
        reverse=True,
    )
    for cand in sorted_entries:
        cand_key = (
            cand.engine,
            cand.backend,
            cand.os,
            (cand.quantization or "").upper(),
            cand.spec_decoding_method,
            cand.memory_mode,
            cand.node_count,
            cand.concurrency or 1,
        )
        is_dup = False
        for existing in kept:
            ex_key = (
                existing.engine,
                existing.backend,
                existing.os,
                (existing.quantization or "").upper(),
                existing.spec_decoding_method,
                existing.memory_mode,
                existing.node_count,
                existing.concurrency or 1,
            )
            if cand_key != ex_key:
                continue
            a = cand.decode_tok_s_single or cand.decode_tok_s_total
            b = existing.decode_tok_s_single or existing.decode_tok_s_total
            if a is not None and b is not None and max(a, b) > 0:
                if abs(a - b) / max(a, b) <= 0.02:
                    is_dup = True
                    break
            elif a is None and b is None and cand.prefill_tok_s == existing.prefill_tok_s:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


def extract_from_document(
    doc: CollectedDocument,
    model: ModelRecord,
    cfg: RuntimeConfig,
    source_id: int | None = None,
    llm_extractor: LLMExtractor | None = None,
    assume_model_match: bool = False,
    allow_llm: bool = True,
) -> list[BenchmarkEntry]:
    """Tier 1 deterministic tables first; Tier 2 LLM only when tables yield 0 and speed signals exist; heuristic fallback."""
    raw_blob = doc.text
    structured_drafts: list[BenchmarkEntry] = []

    if doc.tables:
        table_rows_text = "\n".join(
            " | ".join(f"{k}: {v}" for k, v in r.items()) for r in doc.tables
        )
        raw_blob = f"{doc.text}\n{table_rows_text}"

    # A document that never names the model (e.g. another model's engine README) cannot hold a benchmark of it.
    doc_mentions_model = assume_model_match or document_mentions_model(raw_blob, model)
    if not doc_mentions_model:
        return []

    if doc.tables:
        structured_drafts.extend(
            extract_from_structured_tables(
                doc.tables,
                model=model,
                source_url=doc.url,
                trust_tier=doc.source_trust_tier,
                source_id=source_id,
                published_at=doc.published_at,
                doc_context=doc.text[:800],
                assume_model_match=assume_model_match,
            )
        )

    md_table_drafts = extract_from_markdown_tables(
        doc.text,
        model=model,
        source_url=doc.url,
        trust_tier=doc.source_trust_tier,
        source_id=source_id,
        published_at=doc.published_at,
        assume_model_match=assume_model_match,
    )
    tier1_verified = [
        c
        for d in (*structured_drafts, *md_table_drafts)
        if (c := verify_entry(d, raw_blob, model, cfg.hardware)) is not None
    ]
    if tier1_verified:
        return deduplicate_entries(tier1_verified)

    extractor = llm_extractor if llm_extractor is not None else LLMExtractor(cfg.settings)
    if allow_llm and extractor.enabled and has_benchmark_signal(raw_blob):
        llm_drafts = extractor.extract(
            doc.text,
            model=model,
            source_url=doc.url,
            trust_tier=doc.source_trust_tier,
            source_id=source_id,
            published_at=doc.published_at,
        )
        llm_verified = [
            c
            for draft in llm_drafts
            if (c := verify_entry(draft, raw_blob, model, cfg.hardware)) is not None
        ]
        if llm_verified:
            return deduplicate_entries(llm_verified)

    heuristic_drafts = extract_heuristic(
        doc.text,
        model=model,
        source_url=doc.url,
        trust_tier=doc.source_trust_tier,
        source_id=source_id,
        published_at=doc.published_at,
        assume_model_match=assume_model_match,
    )
    verified = [
        c
        for d in heuristic_drafts
        if (c := verify_entry(d, raw_blob, model, cfg.hardware)) is not None
    ]
    return deduplicate_entries(verified)
