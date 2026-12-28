"""Optional Tier 2 OpenAI-compatible LLM extractor (supports cloud_api & local_openai_compat)."""

from __future__ import annotations

import json
import re
from typing import Any

from modelinfo.cache import DiskCache
from modelinfo.config import AppSettings
from modelinfo.extractor.patterns import (
    clean_quant_label,
    detect_backend,
    detect_context_len,
    detect_engine,
    detect_memory_mode,
    detect_os,
    detect_spec_decoding,
)
from modelinfo.extractor.prompts import SYSTEM_PROMPT, build_user_prompt
from modelinfo.models import (
    BackendType,
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelRecord,
    OSType,
    RecordKind,
    SourceTrustTier,
    SpecDecodingMethod,
)


def _safe_enum(enum_cls: Any, val: Any, default: Any) -> Any:
    if val is None:
        return default
    try:
        return enum_cls(str(val).lower().strip())
    except ValueError:
        return default


def _parse_context(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = int(val)
        return v if v > 0 else None
    text = str(val).strip()
    m_match = re.search(r"(\d+(?:\.\d+)?)\s*M\b", text, re.I)
    if m_match:
        return int(float(m_match.group(1)) * 1024 * 1024)
    return detect_context_len(text)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    match = re.search(r"(\d+(?:\.\d+)?)", str(val).replace(",", ""))
    return float(match.group(1)) if match else None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    match = re.search(r"(\d+)", str(val).replace(",", ""))
    return int(match.group(1)) if match else None


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.S | re.I)
    return match.group(1).strip() if match else text


class LLMExtractor:
    """Calls an OpenAI-compatible chat endpoint when EXTRACTOR_MODE != heuristic_only."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._client: Any | None = None

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError:
            return None
        self._client = OpenAI(
            api_key=self.settings.llm_api_key or "local-no-key",
            base_url=self.settings.llm_base_url or None,
            timeout=40.0,
            max_retries=1,
        )
        return self._client

    @property
    def enabled(self) -> bool:
        if self.settings.extractor_mode == "heuristic_only":
            return False
        if not self.settings.llm_model:
            return False
        if self.settings.extractor_mode == "cloud_api":
            return bool(self.settings.llm_api_key)
        return bool(self.settings.llm_base_url)

    def expand_search_queries(
        self,
        model: ModelRecord,
        cache: DiskCache,
        refresh: bool = False,
    ) -> list[str]:
        """Return up to 3 targeted Strix Halo search queries (cached per model, max 1 LLM call)."""
        if not self.enabled:
            return []
        cache_key = f"llm_queries:{model.hf_repo_id}"
        if not refresh:
            cached = cache.get(cache_key)
            if cached is not None:
                try:
                    data = json.loads(cached.body)
                    if isinstance(data, list):
                        return [str(q).strip()[:160] for q in data if str(q).strip()][:3]
                except Exception:
                    pass

        client = self._get_client()
        if client is None:
            return []

        alias_str = ", ".join(model.aliases or [model.display_name])
        prompt = (
            f"Target model: {model.hf_repo_id} (aliases: {alias_str}).\n"
            "Return JSON {\"queries\": [ ... ]} with at most 3 concise web search queries "
            "to find real AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S / gfx1151) LLM inference benchmarks "
            "across emerging engines (Strata, Crucible, Gufo, Loom, Halogen, llama.cpp, Windows Vulkan). "
            "Include any well-known alternate/family name (for example \"Mistral 5 Nano\" for NemoChonk-Nano). "
            "Each query must be under 140 characters."
        )
        try:
            resp = client.chat.completions.create(
                model=self.settings.llm_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": "You generate concise search queries for finding Strix Halo LLM benchmarks. Respond with strict JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            content = _strip_code_fences(resp.choices[0].message.content or "{}")
            payload = json.loads(content)
            raw_queries = payload.get("queries") if isinstance(payload, dict) else None
            if not isinstance(raw_queries, list):
                return []
            queries: list[str] = []
            seen: set[str] = set()
            for item in raw_queries:
                q = str(item).strip()[:160]
                ql = q.lower()
                if q and ql not in seen:
                    seen.add(ql)
                    queries.append(q)
                if len(queries) >= 3:
                    break
            cache.set(cache_key, f"llm://queries/{model.hf_repo_id}", json.dumps(queries), content_type="application/json")
            return queries
        except Exception:
            return []

    def extract(
        self,
        text: str,
        model: ModelRecord,
        source_url: str,
        trust_tier: SourceTrustTier,
        source_id: int | None = None,
        published_at: str | None = None,
    ) -> list[BenchmarkEntry]:
        if not self.enabled or not text.strip():
            return []
        client = self._get_client()
        if client is None:
            return []
        try:
            resp = client.chat.completions.create(
                model=self.settings.llm_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_user_prompt(
                            model.display_name, model.aliases, text, source_url=source_url
                        ),
                    },
                ],
            )
            content = _strip_code_fences(resp.choices[0].message.content or "{}")
            payload = json.loads(content)
        except Exception:
            return []

        raw_entries = payload.get("entries") or []
        out: list[BenchmarkEntry] = []
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            quote = str(item.get("evidence_quote") or "").strip()
            if not quote:
                continue

            raw_engine = str(item.get("engine") or "")
            engine = _safe_enum(EngineName, raw_engine, EngineName.OTHER)
            if engine == EngineName.OTHER and raw_engine:
                engine = detect_engine(raw_engine)

            raw_backend = str(item.get("backend") or "")
            backend = _safe_enum(BackendType, raw_backend, BackendType.UNKNOWN)
            if backend == BackendType.UNKNOWN and raw_backend:
                backend = detect_backend(raw_backend)

            raw_os = str(item.get("os") or "")
            os_type = _safe_enum(OSType, raw_os, OSType.UNKNOWN)
            if os_type == OSType.UNKNOWN and raw_os:
                os_type = detect_os(raw_os)

            raw_mem = str(item.get("memory_mode") or "")
            mem_mode = _safe_enum(MemoryMode, raw_mem, MemoryMode.UNKNOWN)
            if mem_mode == MemoryMode.UNKNOWN and raw_mem:
                if "unified" in raw_mem.lower():
                    mem_mode = MemoryMode.FULL_UNIFIED_RAM
                else:
                    mem_mode = detect_memory_mode(raw_mem)

            raw_spec = str(item.get("spec_decoding_method") or "")
            spec = _safe_enum(SpecDecodingMethod, raw_spec, SpecDecodingMethod.UNKNOWN)
            if spec == SpecDecodingMethod.UNKNOWN and raw_spec:
                spec = detect_spec_decoding(raw_spec)

            conc = _safe_int(item.get("concurrency"))
            try:
                out.append(
                    BenchmarkEntry(
                        model_id=model.id,
                        hardware_match=_safe_enum(HardwareMatch, item.get("hardware_match"), HardwareMatch.UNKNOWN),
                        node_count=max(1, _safe_int(item.get("node_count")) or 1),
                        memory_mode=mem_mode,
                        storage_note=item.get("storage_note") if isinstance(item.get("storage_note"), str) else None,
                        os=os_type,
                        os_detail=raw_os if raw_os and raw_os.lower() != "unknown" else None,
                        driver_rocm_vulkan_version=raw_backend if raw_backend and raw_backend.lower() != "unknown" else None,
                        engine=engine,
                        backend=backend,
                        engine_version=str(item["engine_version"]) if item.get("engine_version") else None,
                        quantization=clean_quant_label(str(item["quantization"]) if item.get("quantization") else None),
                        context_length=_parse_context(item.get("context_length")),
                        spec_decoding_method=spec,
                        draft_model_repo=str(item["draft_model_repo"]) if item.get("draft_model_repo") else None,
                        concurrency=conc if conc and conc >= 1 else None,
                        prefill_tok_s=_safe_float(item.get("prefill_tok_s")),
                        decode_tok_s_single=_safe_float(item.get("decode_tok_s_single")),
                        decode_tok_s_total=_safe_float(item.get("decode_tok_s_total")),
                        disk_size_gb=_safe_float(item.get("disk_size_gb")),
                        memory_used_gb=_safe_float(item.get("memory_used_gb")),
                        cli_or_config_snippet=str(item["cli_or_config_snippet"]) if item.get("cli_or_config_snippet") else None,
                        record_kind=RecordKind.MEASURED,
                        source_id=source_id,
                        source_url=source_url,
                        source_trust_tier=trust_tier,
                        published_at=published_at,
                        evidence_quote=quote,
                    )
                )
            except Exception:
                continue
        return out
