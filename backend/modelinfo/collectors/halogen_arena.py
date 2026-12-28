"""Deterministic Tier-1 collectors for Halogen (peonist-ai) docs and Radeon Arena (bundle.json)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.collectors.gufo_loom import _cached_get, _matches_model
from modelinfo.extractor.patterns import (
    clean_quant_label,
    detect_backend,
    detect_engine,
    detect_os,
    detect_spec_decoding,
)
from modelinfo.models import (
    BackendType,
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelRecord,
    OSType,
    PhysicsFlag,
    RecordKind,
    SourceTrustTier,
    SourceType,
    SpecDecodingMethod,
)

HALOGEN_SOURCES: list[tuple[str, str, str, str]] = [
    (
        "Inkling-2-Mini",
        "https://raw.githubusercontent.com/peonist-ai/halogen-flash-server/HEAD/docs/inkling-preview.md",
        "https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/inkling-preview.md",
        "inkling_preview",
    ),
    (
        "Qwen3.8-Flash-Next",
        "https://raw.githubusercontent.com/peonist-ai/halogen-flash-server/HEAD/README.md",
        "https://github.com/peonist-ai/halogen-flash-server/blob/main/README.md",
        "flash_readme",
    ),
    (
        "Qwen3.8-27B",
        "https://raw.githubusercontent.com/peonist-ai/halogen-flash-server/HEAD/docs/qwen3.8-27b.md",
        "https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/qwen3.8-27b.md",
        "generic_md",
    ),
    (
        "Qwen4-35B-A3B",
        "https://raw.githubusercontent.com/peonist-ai/halogen-flash-server/HEAD/docs/qwen4-35b-a3b.md",
        "https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/qwen4-35b-a3b.md",
        "generic_md",
    ),
    (
        "Flint",
        "https://raw.githubusercontent.com/peonist-ai/halogen-flash-server/HEAD/docs/flint-preview.md",
        "https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/flint-preview.md",
        "generic_md",
    ),
    (
        "Qwen3.8-27B",
        "https://raw.githubusercontent.com/peonist-ai/halogen-server/HEAD/README.md",
        "https://github.com/peonist-ai/halogen-server/blob/main/README.md",
        "generic_md",
    ),
]
HALOGEN_PERF_RAW_URL = "https://raw.githubusercontent.com/peonist-ai/halogen-flash-server/HEAD/docs/performance.md"
HALOGEN_PERF_BLOB_URL = "https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/performance.md"

RADEON_ARENA_BUNDLE_URL = "https://radeon-arena.com/data/bundle.json"
RADEON_ARENA_LEADERBOARD_URL = "https://radeon-arena.com/strix/leaderboard"

_LOW_BIT_SKIP_PREFIXES = ("UD-IQ1_", "UD-IQ2_")


def _parse_num_or_range_midpoint(text: str) -> float | None:
    """Parse '~1,850-2,150' -> 2000.0, '~54' -> 54.0, '1,983' -> 1983.0."""
    cleaned = text.replace(",", "").replace("*", "").replace("`", "").strip()
    range_m = re.search(r"~?\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", cleaned)
    if range_m:
        lo, hi = float(range_m.group(1)), float(range_m.group(2))
        return round((lo + hi) / 2.0, 2)
    single_m = re.search(r"~?\s*(\d+(?:\.\d+)?)", cleaned)
    if single_m:
        return float(single_m.group(1))
    return None


def _extract_podman_snippet(md: str) -> str | None:
    m = re.search(r"```(?:bash|sh)?\s*((?:hf download|podman run)[\s\S]*?)```", md)
    if not m:
        return None
    return m.group(1).strip()[:800]


def _extract_disk_gb(md: str) -> float | None:
    m = re.search(r"download\s+is\s+(?:about|roughly|~)?\s*(\d+(?:\.\d+)?)\s*GB", md, re.I)
    return float(m.group(1)) if m else None


def _extract_table_rows(md: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in md.splitlines():
        s = line.strip()
        if not s.startswith("|") or not s.endswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells if c):
            continue
        rows.append(cells)
    return rows


def _map_arena_runtime(runtime: str, fallback_text: str) -> EngineName:
    rt = runtime.strip().lower()
    mapping = {
        "strata": EngineName.STRATA,
        "llamacpp": EngineName.LLAMA_CPP,
        "llama.cpp": EngineName.LLAMA_CPP,
        "ik_llama.cpp": EngineName.IK_LLAMA_CPP,
        "vllm": EngineName.VLLM,
        "sglang": EngineName.SGLANG,
        "gufo": EngineName.GUFO,
        "loom": EngineName.LOOM,
        "halogen": EngineName.HALOGEN,
        "crucible": EngineName.CRUCIBLE,
        "lemonade": EngineName.LEMONADE,
    }
    if rt in mapping:
        return mapping[rt]
    return detect_engine(f"{runtime} {fallback_text}")


class HalogenCollector:
    """Collects official Strix Halo 128GB benchmarks from peonist-ai/halogen-* GitHub docs."""

    def __init__(
        self,
        cache: DiskCache,
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.cache = cache
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers={"User-Agent": "benchledger/0.1"},
            timeout=timeout,
            follow_redirects=True,
        )

    def _parse_inkling_preview(
        self,
        md: str,
        blob_url: str,
        model: ModelRecord,
    ) -> tuple[list[BenchmarkEntry], list[str]]:
        disk_gb = _extract_disk_gb(md)
        ctx_len = 1_048_576 if "1,048,576" in md else None
        cli = _extract_podman_snippet(md)
        has_draft_head = "draft head" in md.lower()
        spec_method = SpecDecodingMethod.DRAFT_MODEL if has_draft_head else SpecDecodingMethod.UNKNOWN

        greedy_short: tuple[float, str] | None = None
        sampled_mean: tuple[float, str] | None = None
        sampled_code: tuple[float, str] | None = None
        prefill_val: tuple[float, str] | None = None
        conc4: tuple[float, str] | None = None
        conc8: tuple[float, str] | None = None

        for cells in _extract_table_rows(md):
            if len(cells) < 2:
                continue
            label = cells[0].lower()
            raw_val = cells[1]
            num = _parse_num_or_range_midpoint(raw_val)
            if num is None:
                continue
            quote = f"| {cells[0]} | {cells[1]} |"
            if "decode, greedy" in label and "short prompt" in label:
                greedy_short = (num, quote)
            elif "decode, sampled" in label and "mean" in label:
                sampled_mean = (num, quote)
            elif "sampled" in label and "code" in label:
                sampled_code = (num, quote)
            elif label.startswith("prefill"):
                prefill_val = (num, quote)
            elif "four requests" in label:
                conc4 = (num, quote)
            elif "eight requests" in label:
                conc8 = (num, quote)

        entries: list[BenchmarkEntry] = []
        summaries: list[str] = []
        base_kwargs: dict[str, Any] = dict(
            model_id=model.id,
            hardware_name="AMD Ryzen AI Max+ 395 (Strix Halo 128GB)",
            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
            node_count=1,
            memory_mode=MemoryMode.FULL_UNIFIED_RAM,
            os=OSType.LINUX,
            engine=EngineName.HALOGEN,
            backend=BackendType.ROCM_HIP,
            quantization="4/8-bit HGN",
            context_length=ctx_len,
            spec_decoding_method=spec_method,
            disk_size_gb=disk_gb,
            cli_or_config_snippet=cli,
            record_kind=RecordKind.MEASURED,
            source_url=blob_url,
            source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
            physics_flag=PhysicsFlag.CONSISTENT,
        )

        if greedy_short is not None or prefill_val is not None:
            tg = greedy_short[0] if greedy_short else None
            pp = prefill_val[0] if prefill_val else None
            parts = [p for p in [greedy_short[1] if greedy_short else "", prefill_val[1] if prefill_val else ""] if p]
            quote = "Halogen Inkling-2-Mini preview (Strix Halo 128GB): " + " ; ".join(parts)
            summaries.append(quote)
            entries.append(
                BenchmarkEntry(
                    **base_kwargs,
                    concurrency=1,
                    prefill_tok_s=pp,
                    decode_tok_s_single=tg,
                    evidence_quote=quote,
                )
            )

        if sampled_mean is not None:
            quote = f"Halogen Inkling-2-Mini preview (sampled mean, Strix Halo 128GB): {sampled_mean[1]}"
            summaries.append(quote)
            entries.append(
                BenchmarkEntry(
                    **base_kwargs,
                    concurrency=1,
                    prefill_tok_s=prefill_val[0] if prefill_val else None,
                    decode_tok_s_single=sampled_mean[0],
                    evidence_quote=quote,
                )
            )

        if sampled_code is not None:
            quote = f"Halogen Inkling-2-Mini preview (sampled code/reasoning, Strix Halo 128GB): {sampled_code[1]}"
            summaries.append(quote)
            entries.append(
                BenchmarkEntry(
                    **base_kwargs,
                    concurrency=1,
                    prefill_tok_s=prefill_val[0] if prefill_val else None,
                    decode_tok_s_single=sampled_code[0],
                    evidence_quote=quote,
                )
            )

        for conc_n, tup in ((4, conc4), (8, conc8)):
            if tup is not None:
                quote = f"Halogen Inkling-2-Mini preview ({conc_n} concurrent, Strix Halo 128GB): {tup[1]}"
                summaries.append(quote)
                entries.append(
                    BenchmarkEntry(
                        **base_kwargs,
                        concurrency=conc_n,
                        decode_tok_s_total=tup[0],
                        evidence_quote=quote,
                    )
                )

        return entries, summaries

    def _parse_flash_readme(
        self,
        md: str,
        blob_url: str,
        model: ModelRecord,
    ) -> tuple[list[BenchmarkEntry], list[str]]:
        tg_code: tuple[float, str] | None = None
        pp_8k: tuple[float, str] | None = None
        for cells in _extract_table_rows(md):
            if len(cells) < 2:
                continue
            label = cells[0].lower()
            val = cells[1]
            if label == "decode":
                num = _parse_num_or_range_midpoint(val)
                if num is not None:
                    tg_code = (num, f"| {cells[0]} | {val} |")
            elif label.startswith("prefill"):
                first_part = val.split("/")[0]
                num = _parse_num_or_range_midpoint(first_part)
                if num is not None:
                    pp_8k = (num, f"| {cells[0]} | {val} |")

        if tg_code is None and pp_8k is None:
            return [], []
        quote = "Halogen Qwen3.8-Flash-Next (Strix Halo 128GB): " + " ; ".join(
            p for p in [tg_code[1] if tg_code else "", pp_8k[1] if pp_8k else ""] if p
        )
        return (
            [
                BenchmarkEntry(
                    model_id=model.id,
                    hardware_name="AMD Ryzen AI Max+ 395 (Strix Halo 128GB)",
                    hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                    node_count=1,
                    memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                    os=OSType.LINUX,
                    engine=EngineName.HALOGEN,
                    backend=BackendType.ROCM_HIP,
                    concurrency=1,
                    prefill_tok_s=pp_8k[0] if pp_8k else None,
                    decode_tok_s_single=tg_code[0] if tg_code else None,
                    cli_or_config_snippet=_extract_podman_snippet(md),
                    record_kind=RecordKind.MEASURED,
                    source_url=blob_url,
                    source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                    evidence_quote=quote,
                    physics_flag=PhysicsFlag.CONSISTENT,
                )
            ],
            [quote],
        )

    def _parse_performance_md(
        self,
        md: str,
        blob_url: str,
        model: ModelRecord,
    ) -> tuple[list[BenchmarkEntry], list[str]]:
        """Extract matching model prefill tables from docs/performance.md."""
        entries: list[BenchmarkEntry] = []
        summaries: list[str] = []
        sections = re.split(r"(?m)^##\s+", md)
        for sec in sections[1:]:
            heading = sec.splitlines()[0].strip()
            if not _matches_model(heading, model):
                continue
            rows = _extract_table_rows(sec)
            if len(rows) < 2:
                continue
            headers = [h.lower() for h in rows[0]]
            if "prompt tokens" in headers[0] and len(headers) >= 3:
                data_row = rows[1]
                # Use the newest column (last non-change numeric column)
                pp_val = None
                for i in range(len(headers) - 1, 0, -1):
                    if "change" in headers[i]:
                        continue
                    if i < len(data_row):
                        pp_val = _parse_num_or_range_midpoint(data_row[i])
                        if pp_val is not None:
                            break
                if pp_val is not None:
                    quote = f"Halogen performance.md ({heading}): | {' | '.join(data_row[:4])} |"
                    summaries.append(quote)
                    entries.append(
                        BenchmarkEntry(
                            model_id=model.id,
                            hardware_name="AMD Ryzen AI Max+ 395 (Strix Halo 128GB)",
                            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                            node_count=1,
                            memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                            os=OSType.LINUX,
                            engine=EngineName.HALOGEN,
                            backend=BackendType.ROCM_HIP,
                            concurrency=1,
                            prefill_tok_s=pp_val,
                            record_kind=RecordKind.MEASURED,
                            source_url=blob_url,
                            source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                            evidence_quote=quote,
                            physics_flag=PhysicsFlag.CONSISTENT,
                        )
                    )
                    break
        return entries, summaries

    def collect(
        self,
        model: ModelRecord,
        refresh: bool = False,
    ) -> tuple[list[CollectedDocument], list[BenchmarkEntry], list[str]]:
        docs: list[CollectedDocument] = []
        entries: list[BenchmarkEntry] = []
        warnings: list[str] = []

        for model_label, raw_url, blob_url, mode in HALOGEN_SOURCES:
            if not _matches_model(model_label, model):
                continue
            try:
                md, c_path, c_hash = _cached_get(
                    self.client, self.cache, f"halogen:{raw_url}", raw_url, "text/markdown", refresh=refresh
                )
            except httpx.HTTPError as exc:
                warnings.append(f"Halogen doc {raw_url} failed: {type(exc).__name__}")
                continue

            if mode == "inkling_preview":
                doc_entries, summaries = self._parse_inkling_preview(md, blob_url, model)
            elif mode == "flash_readme":
                doc_entries, summaries = self._parse_flash_readme(md, blob_url, model)
            else:
                doc_entries, summaries = [], []

            entries.extend(doc_entries)
            docs.append(
                CollectedDocument(
                    url=blob_url,
                    source_type=SourceType.GITHUB,
                    source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                    title=f"Halogen Official Benchmarks: {model_label}",
                    text="\n".join(summaries) if summaries else md[:12000],
                    raw_cache_path=c_path,
                    content_hash=c_hash,
                    metadata={"provider": "halogen", "structured_entries": len(doc_entries)},
                )
            )

        # Also check docs/performance.md for Qwen4-35B-A3B / Qwen3.8-Flash-Next etc.
        if any(_matches_model(lbl, model) for lbl in ("Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Qwen3.8-27B")):
            try:
                perf_md, c_path, c_hash = _cached_get(
                    self.client,
                    self.cache,
                    f"halogen:{HALOGEN_PERF_RAW_URL}",
                    HALOGEN_PERF_RAW_URL,
                    "text/markdown",
                    refresh=refresh,
                )
                p_entries, p_summaries = self._parse_performance_md(perf_md, HALOGEN_PERF_BLOB_URL, model)
                if p_entries:
                    entries.extend(p_entries)
                    docs.append(
                        CollectedDocument(
                            url=HALOGEN_PERF_BLOB_URL,
                            source_type=SourceType.GITHUB,
                            source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                            title=f"Halogen performance.md: {model.display_name}",
                            text="\n".join(p_summaries),
                            raw_cache_path=c_path,
                            content_hash=c_hash,
                            metadata={"provider": "halogen_perf", "structured_entries": len(p_entries)},
                        )
                    )
            except httpx.HTTPError as exc:
                warnings.append(f"Halogen performance.md failed: {type(exc).__name__}")

        return docs, entries, warnings


class RadeonArenaCollector:
    """Collects structured Strix Halo leaderboard benchmarks from radeon-arena.com/data/bundle.json."""

    def __init__(
        self,
        cache: DiskCache,
        client: httpx.Client | None = None,
        timeout: float = 25.0,
    ) -> None:
        self.cache = cache
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers={"User-Agent": "benchledger/0.1"},
            timeout=timeout,
            follow_redirects=True,
        )

    def _pick_primary_single_user_measurement(self, measurements: list[dict[str, Any]]) -> dict[str, Any] | None:
        single = [m for m in measurements if isinstance(m, dict) and m.get("concurrency", 1) == 1]
        if not single:
            return None

        def _sort_key(m: dict[str, Any]) -> tuple[int, int, int]:
            depth = int(m.get("depth") or 0)
            has_pp = 0 if isinstance(m.get("prefill_toks_per_s"), (int, float)) else 1
            pp_pref = 0 if m.get("pp") in (512, 1024, 2048) else 1
            return (depth, has_pp, pp_pref)

        return sorted(single, key=_sort_key)[0]

    def _parse_bundle(
        self,
        payload: dict[str, Any],
        model: ModelRecord,
    ) -> tuple[list[BenchmarkEntry], list[str]]:
        strix_records = (payload.get("records") or {}).get("strix") or []
        matched: list[dict[str, Any]] = []
        for rec in strix_records:
            if not isinstance(rec, dict):
                continue
            m_obj = rec.get("model") or {}
            blob = f"{rec.get('file', '')} {m_obj.get('name', '')} {m_obj.get('id', '')} {m_obj.get('source', '')}"
            if _matches_model(blob, model):
                matched.append(rec)

        if not matched:
            return [], []

        # Skip extreme UD-IQ1/UD-IQ2 quants when higher-quality quants exist
        has_higher_quant = any(
            not str((r.get("model") or {}).get("quantization") or "").upper().startswith(_LOW_BIT_SKIP_PREFIXES)
            for r in matched
        )

        entries: list[BenchmarkEntry] = []
        summaries: list[str] = []
        for rec in matched:
            m_obj = rec.get("model") or {}
            launch = rec.get("launch") or {}
            data = rec.get("data") or {}
            raw_quant = str(m_obj.get("quantization") or "").strip()
            if has_higher_quant and raw_quant.upper().startswith(_LOW_BIT_SKIP_PREFIXES):
                continue

            meas = self._pick_primary_single_user_measurement(data.get("measurements") or [])
            if meas is None:
                continue

            pp = meas.get("prefill_toks_per_s")
            tg = meas.get("decode_toks_per_s_per_req") or meas.get("decode_toks_per_s")
            if not isinstance(pp, (int, float)) and not isinstance(tg, (int, float)):
                continue

            pp_f = round(float(pp), 1) if isinstance(pp, (int, float)) else None
            tg_f = round(float(tg), 2) if isinstance(tg, (int, float)) else None

            runtime = str(launch.get("runtime") or "")
            engine = _map_arena_runtime(runtime, str(rec.get("file") or ""))
            backend_str = str(launch.get("backend") or "")
            backend = detect_backend(backend_str)
            if backend == BackendType.UNKNOWN:
                backend = BackendType.ROCM_HIP if "rocm" in str(launch.get("image") or "").lower() else BackendType.UNKNOWN

            os_blob = f"{launch.get('image', '')} {launch.get('container', '')} {rec.get('device', '')}"
            detected_os = detect_os(os_blob)
            if detected_os == OSType.UNKNOWN:
                detected_os = OSType.LINUX if ("rocm" in os_blob.lower() or "ghcr.io" in os_blob.lower()) else OSType.UNKNOWN

            spec_blob = f"{raw_quant} {m_obj.get('spec_args', '')} {rec.get('file', '')}"
            spec_method = detect_spec_decoding(spec_blob)
            if spec_method == SpecDecodingMethod.UNKNOWN:
                spec_method = SpecDecodingMethod.NONE

            quant = clean_quant_label(raw_quant)
            acc_obj = meas.get("acceptance")
            acc_rate = float(acc_obj["rate"]) if isinstance(acc_obj, dict) and isinstance(acc_obj.get("rate"), (int, float)) else None
            draft_path = (m_obj.get("draft") or {}).get("path") if isinstance(m_obj.get("draft"), dict) else None
            draft_file = str(draft_path).rsplit("/", 1)[-1] if draft_path else None
            topology = launch.get("topology") or {}
            node_count = int(topology.get("node_count") or 1)
            pub_at = data.get("generated_at") if isinstance(data.get("generated_at"), str) else None
            if pub_at and "T" in pub_at:
                pub_at = pub_at.split("T", 1)[0]

            quote = (
                f"Radeon Arena ({rec.get('file', '')}): {engine.value} {raw_quant or 'unknown'} "
                f"on Radeon 8060S (Strix Halo), depth={meas.get('depth', 0)}, concurrency=1, "
                f"PP={pp_f if pp_f is not None else 'n/a'} tok/s, TG={tg_f if tg_f is not None else 'n/a'} tok/s"
            )
            summaries.append(quote)
            entries.append(
                BenchmarkEntry(
                    model_id=model.id,
                    hardware_name="Radeon 8060S (Strix Halo)",
                    hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                    node_count=node_count,
                    memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                    os=detected_os,
                    engine=engine,
                    backend=backend,
                    quantization=quant,
                    quant_source=str(m_obj.get("source")) if m_obj.get("source") else None,
                    context_length=int(meas.get("prompt_tokens") or 0) or None,
                    spec_decoding_method=spec_method,
                    draft_model_file=draft_file,
                    acceptance_rate=acc_rate,
                    concurrency=1,
                    prefill_tok_s=pp_f,
                    decode_tok_s_single=tg_f,
                    cli_or_config_snippet=str(m_obj.get("spec_args")) if m_obj.get("spec_args") else None,
                    record_kind=RecordKind.MEASURED,
                    source_url=RADEON_ARENA_LEADERBOARD_URL,
                    source_trust_tier=SourceTrustTier.LEADERBOARD,
                    published_at=pub_at,
                    evidence_quote=quote,
                    physics_flag=PhysicsFlag.MULTI_NODE_USB4 if node_count > 1 else PhysicsFlag.CONSISTENT,
                )
            )

        return entries, summaries

    def collect(
        self,
        model: ModelRecord,
        refresh: bool = False,
    ) -> tuple[list[CollectedDocument], list[BenchmarkEntry], list[str]]:
        docs: list[CollectedDocument] = []
        entries: list[BenchmarkEntry] = []
        warnings: list[str] = []

        try:
            raw_json, c_path, c_hash = _cached_get(
                self.client,
                self.cache,
                "radeon_arena:bundle_v2",
                RADEON_ARENA_BUNDLE_URL,
                "application/json",
                refresh=refresh,
            )
            payload = json.loads(raw_json)
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            return docs, entries, [f"Radeon Arena bundle fetch failed: {type(exc).__name__}"]

        entries, summaries = self._parse_bundle(payload, model)
        if entries:
            docs.append(
                CollectedDocument(
                    url=RADEON_ARENA_LEADERBOARD_URL,
                    source_type=SourceType.STRIX_HUB,
                    source_trust_tier=SourceTrustTier.LEADERBOARD,
                    title=f"Radeon Arena Strix Halo Leaderboard: {model.display_name}",
                    text="\n".join(summaries),
                    raw_cache_path=c_path,
                    content_hash=c_hash,
                    metadata={"provider": "radeon_arena", "structured_entries": len(entries)},
                )
            )
        return docs, entries, warnings
