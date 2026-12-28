"""Tier 2 zero-LLM heuristic extractor for unstructured Reddit, GitHub, blog, and Discord prose."""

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
    row_names_other_project,
)
from modelinfo.models import BenchmarkEntry, HardwareMatch, MemoryMode, ModelRecord, RecordKind, SourceTrustTier

_PP_RE = re.compile(
    r"\bpp(?P<plen>\d{2,5})?\s*[:=]?\s*(?P<pp>\d+(?:\.\d+)?)\s*(?:tok(?:en)?s?/s|t/s)?\b"
    r"|(?P<pp2>\d+(?:\.\d+)?)\s*(?:tok(?:en)?s?/s|t/s)\s*(?:pp|prefill)\b"
    r"|\bprefill\s*(?:of|at|:|=)?\s*(?P<pp3>\d+(?:\.\d+)?)\s*(?:tok(?:en)?s?/s|t/s)\b",
    re.I,
)
_TG_RE = re.compile(
    r"\btg(?:\d{2,5})?\s*[:=]?\s*(?P<tg>\d+(?:\.\d+)?)\s*(?:tok(?:en)?s?/s|t/s)?\b"
    r"|(?P<tg2>\d+(?:\.\d+)?)\s*(?:tok(?:en)?s?/s|t/s)\s*(?:tg|decode|gen(?:eration)?)?\b"
    r"|\bdecode\s*(?:of|at|:|=)?\s*(?P<tg3>\d+(?:\.\d+)?)\s*(?:tok(?:en)?s?/s|t/s)\b",
    re.I,
)
_CLI_RE = re.compile(r"(`[^`]*(?:llama-server|llama-bench|vllm|gufo|crucible|strata|lemonade)[^`]*`)", re.I)


def _split_blocks(text: str) -> list[str]:
    raw_blocks = re.split(r"\n\s*---+\s*\n|\n{2,}", text)
    blocks: list[str] = []
    for b in raw_blocks:
        cleaned = b.strip()
        # Skip raw markdown table rows (handled deterministically by Tier 1 tables.py)
        if not cleaned or cleaned.count("|") >= 3:
            continue
        blocks.append(cleaned)
    return blocks


def extract_heuristic(
    text: str,
    model: ModelRecord,
    source_url: str,
    trust_tier: SourceTrustTier,
    source_id: int | None = None,
    published_at: str | None = None,
    assume_model_match: bool = False,
) -> list[BenchmarkEntry]:
    entries: list[BenchmarkEntry] = []
    aliases = [a.lower() for a in (model.aliases or [model.display_name]) if len(a) >= 3]
    doc_header = text[:600]

    for block in _split_blocks(text):
        lower = block.lower()
        if not assume_model_match and aliases:
            doc_mentions_model = any(a in doc_header.lower() for a in aliases)
            if not any(a in lower for a in aliases) and not doc_mentions_model:
                continue

        # Parse prefill
        prefill_val: float | None = None
        prefill_len: int | None = None
        pp_match = _PP_RE.search(block)
        if pp_match:
            raw_pp = pp_match.group("pp") or pp_match.group("pp2") or pp_match.group("pp3")
            if raw_pp:
                prefill_val = float(raw_pp)
            if pp_match.group("plen"):
                prefill_len = int(pp_match.group("plen"))

        # Parse decode (avoid reusing the prefill number if matched as generic tok/s)
        decode_val: float | None = None
        for tg_match in _TG_RE.finditer(block):
            if pp_match and tg_match.start() >= pp_match.start() and tg_match.end() <= pp_match.end():
                continue
            raw_tg = tg_match.group("tg") or tg_match.group("tg2") or tg_match.group("tg3")
            if raw_tg:
                candidate = float(raw_tg)
                if candidate == prefill_val and ("pp" in tg_match.group(0).lower() or "prefill" in tg_match.group(0).lower()):
                    continue
                decode_val = candidate
                break

        if decode_val is None and prefill_val is None:
            continue

        engine = detect_engine(block)
        if engine.value == "other" and not row_names_other_project(block, source_url):
            engine = detect_engine(doc_header)
        backend = detect_backend(block)
        if backend.value == "unknown":
            backend = detect_backend(doc_header)
        os_type = detect_os(block)
        if os_type.value == "unknown":
            os_type = detect_os(doc_header)
        hw_match = detect_hardware_match(block)
        if hw_match == HardwareMatch.UNKNOWN:
            hw_match = detect_hardware_match(doc_header)
        mem_mode = detect_memory_mode(block)
        if mem_mode == MemoryMode.UNKNOWN:
            mem_mode = detect_memory_mode(doc_header)
        node_count = detect_node_count(block)
        if node_count == 1:
            node_count = detect_node_count(doc_header)

        concurrency = detect_concurrency(block) or 1
        cli_match = _CLI_RE.search(block)

        entries.append(
            BenchmarkEntry(
                model_id=model.id,
                hardware_match=hw_match,
                node_count=node_count,
                memory_mode=mem_mode,
                storage_note=detect_storage_note(block),
                os=os_type,
                engine=engine,
                backend=backend,
                quantization=detect_quant(block),
                context_length=detect_context_len(block),
                spec_decoding_method=detect_spec_decoding(block),
                concurrency=concurrency,
                prefill_tok_s=prefill_val,
                prefill_prompt_len=prefill_len,
                decode_tok_s_single=decode_val if concurrency == 1 else None,
                decode_tok_s_total=decode_val if concurrency > 1 else None,
                record_kind=RecordKind.MEASURED,
                source_id=source_id,
                source_url=source_url,
                source_trust_tier=trust_tier,
                published_at=published_at,
                evidence_quote=block[:600],
                cli_or_config_snippet=cli_match.group(1).strip("`") if cli_match else None,
            )
        )

    return entries
