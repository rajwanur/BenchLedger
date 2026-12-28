"""Optional Tier 2 OpenAI-compatible LLM extractor (supports cloud_api & local_openai_compat)."""

from __future__ import annotations

import json
from typing import Any

from modelinfo.config import AppSettings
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


class LLMExtractor:
    """Calls an OpenAI-compatible chat endpoint when EXTRACTOR_MODE != heuristic_only."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    @property
    def enabled(self) -> bool:
        if self.settings.extractor_mode == "heuristic_only":
            return False
        if not self.settings.llm_model:
            return False
        if self.settings.extractor_mode == "cloud_api":
            return bool(self.settings.llm_api_key)
        return bool(self.settings.llm_base_url)

    def extract(
        self,
        text: str,
        model: ModelRecord,
        source_url: str,
        trust_tier: SourceTrustTier,
        source_id: int | None = None,
        published_at: str | None = None,
    ) -> list[BenchmarkEntry]:
        if not self.enabled:
            return []
        try:
            from openai import OpenAI
        except ImportError:
            return []

        client = OpenAI(
            api_key=self.settings.llm_api_key or "local-no-key",
            base_url=self.settings.llm_base_url or None,
        )
        try:
            resp = client.chat.completions.create(
                model=self.settings.llm_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(model.display_name, model.aliases, text)},
                ],
            )
            content = resp.choices[0].message.content or "{}"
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
            try:
                out.append(
                    BenchmarkEntry(
                        model_id=model.id,
                        hardware_match=_safe_enum(HardwareMatch, item.get("hardware_match"), HardwareMatch.UNKNOWN),
                        node_count=max(1, int(item.get("node_count") or 1)),
                        memory_mode=_safe_enum(MemoryMode, item.get("memory_mode"), MemoryMode.UNKNOWN),
                        storage_note=item.get("storage_note"),
                        os=_safe_enum(OSType, item.get("os"), OSType.UNKNOWN),
                        engine=_safe_enum(EngineName, item.get("engine"), EngineName.OTHER),
                        backend=_safe_enum(BackendType, item.get("backend"), BackendType.UNKNOWN),
                        engine_version=item.get("engine_version"),
                        quantization=item.get("quantization"),
                        context_length=item.get("context_length"),
                        spec_decoding_method=_safe_enum(SpecDecodingMethod, item.get("spec_decoding_method"), SpecDecodingMethod.UNKNOWN),
                        draft_model_repo=item.get("draft_model_repo"),
                        concurrency=item.get("concurrency"),
                        prefill_tok_s=item.get("prefill_tok_s"),
                        decode_tok_s_single=item.get("decode_tok_s_single"),
                        decode_tok_s_total=item.get("decode_tok_s_total"),
                        disk_size_gb=item.get("disk_size_gb"),
                        memory_used_gb=item.get("memory_used_gb"),
                        cli_or_config_snippet=item.get("cli_or_config_snippet"),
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
