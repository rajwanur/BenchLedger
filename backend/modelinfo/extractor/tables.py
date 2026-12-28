"""Tier 1 deterministic Markdown and HTML table benchmark extractor (zero LLM)."""

from __future__ import annotations

import re

from modelinfo.extractor.patterns import (
    detect_backend,
    detect_concurrency,
    detect_context_len,
    detect_engine,
    detect_hardware_match,
    detect_memory_mode,
    detect_node_count,
    detect_os,
    detect_quant,
    detect_spec_decoding,
    detect_storage_note,
    document_mentions_model,
    infer_engine_from_url,
    infer_hardware_from_url,
    parse_first_float,
    parse_speed_cell,
)
from modelinfo.models import (
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelRecord,
    RecordKind,
    SourceTrustTier,
)

_MD_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
_PP_COL_KWS = ("pp", "prefill", "prompt")
_TG_COL_KWS = ("tg", "decode", "gen", "tok/s", "t/s", "speed", "throughput")


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def parse_markdown_tables(text: str) -> list[list[dict[str, str]]]:
    """Parse all GFM Markdown tables in text into lists of row dicts."""
    lines = text.splitlines()
    tables: list[list[dict[str, str]]] = []
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _MD_SEP_RE.match(lines[i + 1]):
            headers = _split_md_row(lines[i])
            rows: list[dict[str, str]] = []
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                cells = _split_md_row(lines[j])
                row_dict = {
                    (headers[k] if k < len(headers) and headers[k] else f"col_{k}"): cells[k]
                    for k in range(len(cells))
                }
                row_dict["__raw_row__"] = lines[j].strip()
                rows.append(row_dict)
                j += 1
            if rows:
                tables.append(rows)
            i = j
            continue
        i += 1
    return tables


def _table_has_speed_header(row: dict[str, str]) -> bool:
    for key in row:
        if key == "__raw_row__":
            continue
        kl = key.lower()
        if any(kw in kl for kw in _PP_COL_KWS) or any(kw in kl for kw in _TG_COL_KWS):
            return True
    return False


def _find_col_key(row: dict[str, str], keywords: tuple[str, ...], exclude: set[str] | None = None) -> str | None:
    excl = exclude or set()
    for key in row:
        if key == "__raw_row__" or key in excl:
            continue
        k_low = key.lower()
        if any(kw in k_low for kw in keywords):
            return key
    return None


def _find_col(row: dict[str, str], keywords: tuple[str, ...]) -> str:
    key = _find_col_key(row, keywords)
    return row[key] if key else ""


def _row_to_entry(
    row: dict[str, str],
    model: ModelRecord,
    source_url: str,
    trust_tier: SourceTrustTier,
    source_id: int | None,
    published_at: str | None,
    doc_context: str,
    assume_model_match: bool = False,
) -> BenchmarkEntry | None:
    if not _table_has_speed_header(row):
        return None

    raw_row = row.get("__raw_row__") or " | ".join(f"{k}: {v}" for k, v in row.items() if k != "__raw_row__")
    model_col = _find_col(row, ("model", "name", "weights"))
    if not assume_model_match and model_col:
        aliases = [a.lower() for a in (model.aliases or [model.display_name]) if len(a) >= 3]
        if aliases and not any(a in model_col.lower() or a in raw_row.lower() for a in aliases):
            return None

    pp_key = _find_col_key(row, _PP_COL_KWS)
    tg_key = _find_col_key(row, _TG_COL_KWS, exclude={pp_key} if pp_key else set())

    prefill_val = parse_speed_cell(row[pp_key]) if pp_key else None
    decode_val = parse_speed_cell(row[tg_key]) if tg_key else None
    if decode_val is None and prefill_val is None:
        return None

    row_text = " ".join(v for k, v in row.items() if k != "__raw_row__")
    engine = detect_engine(row_text)
    if engine == EngineName.OTHER:
        engine = infer_engine_from_url(source_url) or detect_engine(doc_context)

    backend = detect_backend(row_text)
    if backend.value == "unknown":
        backend = detect_backend(doc_context)

    os_type = detect_os(row_text)
    if os_type.value == "unknown":
        os_type = detect_os(doc_context)

    hw_match = detect_hardware_match(row_text)
    if hw_match == HardwareMatch.UNKNOWN:
        hw_match = infer_hardware_from_url(source_url) or detect_hardware_match(doc_context)

    mem_mode = detect_memory_mode(row_text)
    if mem_mode == MemoryMode.UNKNOWN:
        mem_mode = detect_memory_mode(doc_context)

    node_count = detect_node_count(row_text)
    if node_count == 1:
        node_count = detect_node_count(doc_context)

    quant_col = _find_col(row, ("quant", "bpw", "precision", "format"))
    quant = detect_quant(quant_col) if quant_col else detect_quant(row_text)
    spec_col = _find_col(row, ("spec", "dflash", "draft", "accel", "note"))
    spec = detect_spec_decoding(spec_col) if spec_col else detect_spec_decoding(row_text)
    if spec.value == "unknown":
        spec = detect_spec_decoding(row_text)
    ctx_col = _find_col(row, ("ctx", "context"))
    ctx_len = detect_context_len(ctx_col or row_text)
    conc_col = _find_col(row, ("user", "conc", "batch"))
    concurrency = detect_concurrency(conc_col) or 1
    size_col = _find_col(row, ("size", "disk", "gb", "vram", "ram"))
    disk_gb = parse_first_float(size_col) if size_col else None

    return BenchmarkEntry(
        model_id=model.id,
        hardware_match=hw_match,
        node_count=node_count,
        memory_mode=mem_mode,
        storage_note=detect_storage_note(row_text),
        os=os_type,
        engine=engine,
        backend=backend,
        quantization=quant,
        context_length=ctx_len,
        spec_decoding_method=spec,
        concurrency=concurrency,
        prefill_tok_s=prefill_val,
        decode_tok_s_single=decode_val if concurrency == 1 else None,
        decode_tok_s_total=decode_val if concurrency > 1 else None,
        disk_size_gb=disk_gb,
        record_kind=RecordKind.MEASURED,
        source_id=source_id,
        source_url=source_url,
        source_trust_tier=trust_tier,
        published_at=published_at,
        evidence_quote=raw_row[:600],
    )


def extract_from_markdown_tables(
    text: str,
    model: ModelRecord,
    source_url: str,
    trust_tier: SourceTrustTier,
    source_id: int | None = None,
    published_at: str | None = None,
    assume_model_match: bool = False,
) -> list[BenchmarkEntry]:
    entries: list[BenchmarkEntry] = []
    if not assume_model_match and not document_mentions_model(text, model):
        return entries
    doc_context = text[:1200]
    for table in parse_markdown_tables(text):
        for row in table:
            entry = _row_to_entry(
                row,
                model=model,
                source_url=source_url,
                trust_tier=trust_tier,
                source_id=source_id,
                published_at=published_at,
                doc_context=doc_context,
                assume_model_match=assume_model_match,
            )
            if entry is not None:
                entries.append(entry)
    return entries


def extract_from_structured_tables(
    rows: list[dict[str, str]],
    model: ModelRecord,
    source_url: str,
    trust_tier: SourceTrustTier,
    source_id: int | None = None,
    published_at: str | None = None,
    doc_context: str = "",
    assume_model_match: bool = False,
) -> list[BenchmarkEntry]:
    entries: list[BenchmarkEntry] = []
    for row in rows:
        entry = _row_to_entry(
            row,
            model=model,
            source_url=source_url,
            trust_tier=trust_tier,
            source_id=source_id,
            published_at=published_at,
            doc_context=doc_context,
            assume_model_match=assume_model_match,
        )
        if entry is not None:
            entries.append(entry)
    return entries
