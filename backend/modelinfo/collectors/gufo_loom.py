"""Deterministic Tier-1 collectors for official Gufo (gufo.blog + GitHub docs) and Loom (loom-fun.dev + HF loom-fun)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from bs4 import BeautifulSoup

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.extractor.patterns import detect_os, detect_quant, detect_spec_decoding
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

GUFO_BENCHMARKS_INDEX = "https://gufo.blog/benchmarks"
GUFO_RAW_DOCS_BASE = "https://raw.githubusercontent.com/gufo-org/gufo/HEAD/docs/models"
LOOM_DATA_JS_URL = "https://loom-fun.dev/assets/loom-data.js"
HF_API_BASE = "https://huggingface.co"

_OTHER_GPU_MARKERS = ("890m", "780m", "gfx1150", "gfx1103", "r9700", "gfx1201")
_SKIP_ASSET_EXTS = (".webp", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".css", ".js")


def _slug_tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t and t not in ("gguf", "loom", "unsloth", "bartowski", "ggml", "org", "fun")}


def _matches_model(candidate: str, model: ModelRecord) -> bool:
    cand_tokens = _slug_tokens(candidate)
    if not cand_tokens:
        return False
    names = [model.display_name, *(model.aliases or [])]
    for name in names:
        req_tokens = _slug_tokens(name)
        if req_tokens and req_tokens <= cand_tokens:
            return True
    return False


def _parse_float_safe(text: str) -> float | None:
    cleaned = text.replace(",", "").strip()
    if not cleaned or cleaned in ("—", "-", "N/A", "n/a", "TODO", "Not measured yet"):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    return float(m.group(1)) if m else None


def _cached_get(
    client: httpx.Client,
    cache: DiskCache,
    cache_key: str,
    url: str,
    content_type: str = "text/html",
    refresh: bool = False,
) -> tuple[str, str, str]:
    if not refresh:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached.body, cached.path, cached.content_hash
    resp = client.get(url)
    resp.raise_for_status()
    saved = cache.set(cache_key, url, resp.text, content_type=content_type)
    return resp.text, saved.path, saved.content_hash


class GufoCollector:
    """Collects official Strix Halo benchmark numbers from gufo.blog/benchmarks/<slug> + GitHub model docs."""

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

    def _fetch_doc_hints(self, slug: str, refresh: bool = False) -> tuple[str | None, str | None]:
        """Return (quant, launch_cmd) from gufo-org/gufo/docs/models/<slug>.md if available."""
        url = f"{GUFO_RAW_DOCS_BASE}/{slug}.md"
        try:
            md, _, _ = _cached_get(self.client, self.cache, f"gufodoc:{url}", url, "text/markdown", refresh=refresh)
        except httpx.HTTPError:
            return None, None
        quant = detect_quant(md)
        cmd_match = re.search(r"(gufo serve [^\n`]+)", md)
        return quant, (cmd_match.group(1).strip() if cmd_match else None)

    def _parse_benchmark_page(
        self,
        html: str,
        page_url: str,
        model: ModelRecord,
        doc_quant: str | None,
        launch_cmd: str | None,
    ) -> tuple[list[BenchmarkEntry], list[str]]:
        soup = BeautifulSoup(html, "html.parser")
        headings_and_tables = soup.find_all(["h1", "h2", "h3", "h4", "table"])

        # First pass: discover variant quant from Loading time table if present
        variant_quant = doc_quant
        for el in headings_and_tables:
            if el.name == "table":
                rows = el.find_all("tr")
                if len(rows) >= 2:
                    headers = [c.get_text(" ", strip=True).lower() for c in rows[0].find_all(["th", "td"])]
                    if headers and "variant" in headers[0]:
                        vals = [c.get_text(" ", strip=True) for c in rows[1].find_all(["th", "td"])]
                        if vals:
                            variant_quant = detect_quant(vals[0]) or variant_quant

        entries: list[BenchmarkEntry] = []
        summary_lines: list[str] = []
        current_heading = ""
        seen_kinds: set[str] = set()

        for el in headings_and_tables:
            if el.name in ("h1", "h2", "h3", "h4"):
                current_heading = el.get_text(" ", strip=True)
                continue

            h_low = current_heading.lower()
            rows = el.find_all("tr")
            if len(rows) < 2:
                continue
            headers = [c.get_text(" ", strip=True).lower() for c in rows[0].find_all(["th", "td"])]
            first_data = [c.get_text(" ", strip=True) for c in rows[1].find_all(["th", "td"])]
            if not headers or len(first_data) < 3:
                continue

            # Identify depth tokens (e.g. "4,096" or "0")
            depth_tokens = _parse_float_safe(first_data[0])
            ctx_len = int(depth_tokens) if depth_tokens and depth_tokens >= 1 else None
            row_label = first_data[0]

            if "single user, autoregressive" in h_low and "ar" not in seen_kinds:
                if any("gufo prefill" in h for h in headers):
                    pp_g = _parse_float_safe(first_data[1])
                    pp_l = _parse_float_safe(first_data[2]) if len(first_data) > 2 else None
                    tg_g = _parse_float_safe(first_data[4]) if len(first_data) > 4 else None
                    tg_l = _parse_float_safe(first_data[5]) if len(first_data) > 5 else None
                    if tg_g is not None or pp_g is not None:
                        q_gufo = f"Gufo {current_heading} (depth {row_label}): prefill {pp_g} tok/s, decode {tg_g} tok/s on Strix Halo 128GB"
                        summary_lines.append(q_gufo)
                        entries.append(
                            BenchmarkEntry(
                                model_id=model.id,
                                hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                                node_count=1,
                                memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                                os=OSType.LINUX,
                                engine=EngineName.GUFO,
                                backend=BackendType.ROCM_HIP,
                                quantization=variant_quant,
                                context_length=ctx_len,
                                spec_decoding_method=SpecDecodingMethod.NONE,
                                concurrency=1,
                                prefill_tok_s=pp_g,
                                decode_tok_s_single=tg_g,
                                cli_or_config_snippet=f"{launch_cmd} --speculative off" if launch_cmd else None,
                                record_kind=RecordKind.MEASURED,
                                source_url=page_url,
                                source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                                evidence_quote=q_gufo,
                                physics_flag=PhysicsFlag.CONSISTENT,
                            )
                        )
                        seen_kinds.add("ar")
                    if tg_l is not None or pp_l is not None:
                        q_llama = f"llama.cpp baseline via gufo.blog ({current_heading}, depth {row_label}): prefill {pp_l} tok/s, decode {tg_l} tok/s on Strix Halo 128GB"
                        summary_lines.append(q_llama)
                        entries.append(
                            BenchmarkEntry(
                                model_id=model.id,
                                hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                                node_count=1,
                                memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                                os=OSType.LINUX,
                                engine=EngineName.LLAMA_CPP,
                                backend=BackendType.ROCM_HIP,
                                quantization=variant_quant,
                                context_length=ctx_len,
                                spec_decoding_method=SpecDecodingMethod.NONE,
                                concurrency=1,
                                prefill_tok_s=pp_l,
                                decode_tok_s_single=tg_l,
                                record_kind=RecordKind.MEASURED,
                                source_url=page_url,
                                source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                                evidence_quote=q_llama,
                                physics_flag=PhysicsFlag.CONSISTENT,
                            )
                        )
                elif len(headers) == 3 and "prefill" in headers[1] and "decode" in headers[2]:
                    pp_g = _parse_float_safe(first_data[1])
                    tg_g = _parse_float_safe(first_data[2])
                    if tg_g is not None or pp_g is not None:
                        q_gufo = f"Gufo {current_heading} (depth {row_label}): prefill {pp_g} tok/s, decode {tg_g} tok/s on Strix Halo 128GB"
                        summary_lines.append(q_gufo)
                        entries.append(
                            BenchmarkEntry(
                                model_id=model.id,
                                hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                                node_count=1,
                                memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                                os=OSType.LINUX,
                                engine=EngineName.GUFO,
                                backend=BackendType.ROCM_HIP,
                                quantization=variant_quant,
                                context_length=ctx_len,
                                spec_decoding_method=SpecDecodingMethod.NONE,
                                concurrency=1,
                                prefill_tok_s=pp_g,
                                decode_tok_s_single=tg_g,
                                cli_or_config_snippet=f"{launch_cmd} --speculative off" if launch_cmd else None,
                                record_kind=RecordKind.MEASURED,
                                source_url=page_url,
                                source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                                evidence_quote=q_gufo,
                                physics_flag=PhysicsFlag.CONSISTENT,
                            )
                        )
                        seen_kinds.add("ar")

            elif ("single user, drafter" in h_low or "single user, dspark" in h_low):
                is_dspark = "dspark" in h_low
                kind_key = "dspark" if is_dspark else "drafter"
                if kind_key in seen_kinds:
                    continue
                if any("mixed prefill" in h for h in headers) and len(first_data) >= 4:
                    pp_mix = _parse_float_safe(first_data[1])
                    tg_mix = _parse_float_safe(first_data[3])
                    if tg_mix is not None or pp_mix is not None:
                        label = "DSpark" if is_dspark else "DFlash2"
                        q_spec = f"Gufo {label} mixed ({current_heading}, depth {row_label}): prefill {pp_mix} tok/s, decode {tg_mix} tok/s on Strix Halo 128GB"
                        summary_lines.append(q_spec)
                        entries.append(
                            BenchmarkEntry(
                                model_id=model.id,
                                hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                                node_count=1,
                                memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                                os=OSType.LINUX,
                                engine=EngineName.GUFO,
                                backend=BackendType.ROCM_HIP,
                                quantization=variant_quant,
                                context_length=ctx_len,
                                spec_decoding_method=SpecDecodingMethod.DFLASH2,
                                concurrency=1,
                                prefill_tok_s=pp_mix,
                                decode_tok_s_single=tg_mix,
                                cli_or_config_snippet=launch_cmd,
                                record_kind=RecordKind.MEASURED,
                                source_url=page_url,
                                source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                                evidence_quote=q_spec,
                                physics_flag=PhysicsFlag.CONSISTENT,
                            )
                        )
                        seen_kinds.add(kind_key)

        return entries, summary_lines

    def collect(
        self,
        model: ModelRecord,
        refresh: bool = False,
    ) -> tuple[list[CollectedDocument], list[BenchmarkEntry], list[str]]:
        docs: list[CollectedDocument] = []
        entries: list[BenchmarkEntry] = []
        warnings: list[str] = []

        try:
            index_html, _, _ = _cached_get(
                self.client, self.cache, f"gufo_index:{GUFO_BENCHMARKS_INDEX}", GUFO_BENCHMARKS_INDEX, refresh=refresh
            )
        except httpx.HTTPError as exc:
            return docs, entries, [f"Gufo benchmarks index unreachable: {type(exc).__name__}"]

        soup = BeautifulSoup(index_html, "html.parser")
        matched_paths: list[str] = []
        seen: set[str] = set()
        for a in soup.find_all("a", href=True):
            href = str(a["href"])
            if not href.startswith("/benchmarks/"):
                continue
            low = href.lower()
            if any(low.endswith(ext) for ext in _SKIP_ASSET_EXTS):
                continue
            slug = href.removeprefix("/benchmarks/").strip("/")
            if not slug or "/" in slug or href in seen:
                continue
            if _matches_model(slug, model):
                seen.add(href)
                matched_paths.append(href)

        for path in matched_paths[:3]:
            slug = path.removeprefix("/benchmarks/").strip("/")
            page_url = f"https://gufo.blog{path}"
            try:
                html, c_path, c_hash = _cached_get(
                    self.client, self.cache, f"gufo_page:{page_url}", page_url, refresh=refresh
                )
            except httpx.HTTPError as exc:
                warnings.append(f"Gufo page {page_url} failed: {type(exc).__name__}")
                continue

            doc_quant, launch_cmd = self._fetch_doc_hints(slug, refresh=refresh)
            page_entries, summary_lines = self._parse_benchmark_page(html, page_url, model, doc_quant, launch_cmd)
            entries.extend(page_entries)
            docs.append(
                CollectedDocument(
                    url=page_url,
                    source_type=SourceType.STRIX_HUB,
                    source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                    title=f"Gufo Benchmarks: {model.display_name} ({slug})",
                    text="\n".join(summary_lines),
                    raw_cache_path=c_path,
                    content_hash=c_hash,
                    metadata={"provider": "gufo", "slug": slug, "structured_entries": len(page_entries)},
                )
            )

        return docs, entries, warnings


class LoomCollector:
    """Collects official Loom benchmarks from loom-fun.dev/assets/loom-data.js (+ HF loom-fun fallback)."""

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

    def _parse_loom_data(self, raw_js: str) -> dict[str, Any]:
        match = re.search(r"window\.LOOM_DATA\s*=\s*(\{.*\})\s*;?\s*$", raw_js, re.S)
        if not match:
            raise ValueError("Could not locate window.LOOM_DATA JSON payload.")
        return json.loads(match.group(1))

    def _is_other_gpu(self, item: dict[str, Any]) -> bool:
        perf = item.get("performance") or {}
        dev = (perf.get("source") or {}).get("device") or {}
        blob = f"{item.get('repo', '')} {dev.get('gpu', '')} {dev.get('cpu', '')}".lower()
        return any(m in blob for m in _OTHER_GPU_MARKERS)

    def _extract_item_entries(
        self,
        item: dict[str, Any],
        model: ModelRecord,
    ) -> tuple[CollectedDocument, list[BenchmarkEntry]]:
        repo = str(item.get("repo") or "")
        repo_url = f"{HF_API_BASE}/{repo}" if repo else "https://loom-fun.dev/models.html"
        weights = item.get("weights") or {}
        ckpt = weights.get("checkpoint") or {}
        drafter = weights.get("drafter") or {}
        serve = item.get("serve") or {}
        perf = item.get("performance") or {}
        dev = (perf.get("source") or {}).get("device") or {}
        drafting = perf.get("drafting") or {}
        metrics = perf.get("metrics") or {}

        quant = ckpt.get("quant") if isinstance(ckpt.get("quant"), str) else None
        disk_gb = round(float(ckpt["size"]) / (1024**3), 2) if isinstance(ckpt.get("size"), (int, float)) else None
        ctx_len = int(serve["context_tokens"]) if isinstance(serve.get("context_tokens"), int) else None
        pub_date = perf.get("date") if isinstance(perf.get("date"), str) else None
        os_str = str(dev.get("os") or "")
        os_type = detect_os(os_str) if os_str else OSType.LINUX
        if os_type == OSType.UNKNOWN:
            os_type = OSType.LINUX

        hw_match = HardwareMatch.OTHER_GPU if self._is_other_gpu(item) else HardwareMatch.EXACT_STRIX_HALO
        hw_label = str(dev.get("gpu") or ("AMD Strix Halo 128GB" if hw_match == HardwareMatch.EXACT_STRIX_HALO else "Other GPU"))

        loom_draft_str = str(drafting.get("loom") or "")
        llama_draft_str = str(drafting.get("llamacpp") or "")
        loom_spec = detect_spec_decoding(loom_draft_str or str(drafter.get("file") or ""))
        llama_spec = detect_spec_decoding(llama_draft_str)

        def _m(key: str, field: str) -> float | None:
            v = metrics.get(key)
            if isinstance(v, dict) and isinstance(v.get(field), (int, float)):
                return float(v[field])
            return None

        loom_tg = _m("decode", "loom")
        loom_pp = _m("prefill_2k", "loom") or _m("prefill_1k", "loom") or _m("prefill_8k", "loom")
        loom_s4 = _m("streams4", "loom")
        llama_tg = _m("decode", "llamacpp")
        llama_pp = _m("prefill_2k", "llamacpp") or _m("prefill_1k", "llamacpp") or _m("prefill_8k", "llamacpp")
        acc = metrics.get("spec_acceptance") if isinstance(metrics.get("spec_acceptance"), (int, float)) else None
        cli = f"loom-fetch huggingface:{repo}:chat && loom-serve --model={repo.split('/')[-1]}" if repo else None

        entries: list[BenchmarkEntry] = []
        summary_lines: list[str] = []

        if loom_tg is not None or loom_pp is not None:
            quote = f"Loom ({repo}, {hw_label}, {quant or 'GGUF'}, {loom_draft_str or 'default'}): prefill {loom_pp} tok/s, decode {loom_tg} tok/s"
            summary_lines.append(quote)
            entries.append(
                BenchmarkEntry(
                    model_id=model.id,
                    hardware_name=hw_label,
                    hardware_match=hw_match,
                    node_count=1,
                    memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                    os=os_type,
                    engine=EngineName.LOOM,
                    backend=BackendType.ROCM_HIP,
                    quantization=quant,
                    context_length=ctx_len,
                    spec_decoding_method=loom_spec,
                    draft_model_repo=drafter.get("repo") if isinstance(drafter.get("repo"), str) else None,
                    draft_model_file=drafter.get("file") if isinstance(drafter.get("file"), str) else None,
                    acceptance_rate=float(acc) if acc is not None else None,
                    concurrency=1,
                    prefill_tok_s=loom_pp,
                    decode_tok_s_single=loom_tg,
                    disk_size_gb=disk_gb,
                    cli_or_config_snippet=cli,
                    record_kind=RecordKind.MEASURED,
                    source_url=repo_url,
                    source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                    published_at=pub_date,
                    evidence_quote=quote,
                    physics_flag=PhysicsFlag.CONSISTENT if hw_match == HardwareMatch.EXACT_STRIX_HALO else PhysicsFlag.MULTI_USER_OR_OTHER_HW,
                )
            )

        if loom_s4 is not None:
            quote4 = f"Loom 4-stream aggregate ({repo}, {hw_label}, {quant or 'GGUF'}, drafting off): {loom_s4} tok/s"
            summary_lines.append(quote4)
            entries.append(
                BenchmarkEntry(
                    model_id=model.id,
                    hardware_name=hw_label,
                    hardware_match=hw_match,
                    node_count=1,
                    memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                    os=os_type,
                    engine=EngineName.LOOM,
                    backend=BackendType.ROCM_HIP,
                    quantization=quant,
                    context_length=ctx_len,
                    spec_decoding_method=SpecDecodingMethod.NONE,
                    concurrency=4,
                    decode_tok_s_total=loom_s4,
                    disk_size_gb=disk_gb,
                    record_kind=RecordKind.MEASURED,
                    source_url=repo_url,
                    source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                    published_at=pub_date,
                    evidence_quote=quote4,
                    physics_flag=PhysicsFlag.CONSISTENT if hw_match == HardwareMatch.EXACT_STRIX_HALO else PhysicsFlag.MULTI_USER_OR_OTHER_HW,
                )
            )

        if llama_tg is not None or llama_pp is not None:
            llama_build = perf.get("llamacpp_build") if isinstance(perf.get("llamacpp_build"), str) else None
            quote_l = f"llama.cpp ROCm baseline from Loom card ({repo}, {hw_label}, {quant or 'GGUF'}, {llama_build or 'default'}): prefill {llama_pp} tok/s, decode {llama_tg} tok/s"
            summary_lines.append(quote_l)
            entries.append(
                BenchmarkEntry(
                    model_id=model.id,
                    hardware_name=hw_label,
                    hardware_match=hw_match,
                    node_count=1,
                    memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                    os=os_type,
                    engine=EngineName.LLAMA_CPP,
                    backend=BackendType.ROCM_HIP,
                    engine_version=llama_build,
                    quantization=quant,
                    context_length=ctx_len,
                    spec_decoding_method=llama_spec,
                    concurrency=1,
                    prefill_tok_s=llama_pp,
                    decode_tok_s_single=llama_tg,
                    disk_size_gb=disk_gb,
                    record_kind=RecordKind.MEASURED,
                    source_url=repo_url,
                    source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                    published_at=pub_date,
                    evidence_quote=quote_l,
                    physics_flag=PhysicsFlag.CONSISTENT if hw_match == HardwareMatch.EXACT_STRIX_HALO else PhysicsFlag.MULTI_USER_OR_OTHER_HW,
                )
            )

        doc = CollectedDocument(
            url=repo_url,
            source_type=SourceType.STRIX_HUB,
            source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
            title=f"Loom Benchmark Card: {repo or model.display_name}",
            published_at=pub_date,
            text="\n".join(summary_lines),
            metadata={"provider": "loom", "repo": repo, "structured_entries": len(entries)},
        )
        return doc, entries

    def collect(
        self,
        model: ModelRecord,
        refresh: bool = False,
    ) -> tuple[list[CollectedDocument], list[BenchmarkEntry], list[str]]:
        docs: list[CollectedDocument] = []
        entries: list[BenchmarkEntry] = []
        warnings: list[str] = []

        matched_items: list[dict[str, Any]] = []
        try:
            raw_js, _, _ = _cached_get(
                self.client, self.cache, f"loom_data:{LOOM_DATA_JS_URL}", LOOM_DATA_JS_URL, "application/javascript", refresh=refresh
            )
            data = self._parse_loom_data(raw_js)
            for item in data.get("models") or []:
                if not isinstance(item, dict):
                    continue
                ckpt_repo = ((item.get("weights") or {}).get("checkpoint") or {}).get("repo") or ""
                blob = f"{item.get('name', '')} {item.get('repo', '')} {ckpt_repo}"
                if _matches_model(blob, model):
                    matched_items.append(item)
        except (httpx.HTTPError, ValueError) as exc:
            warnings.append(f"loom-fun.dev data fetch failed: {type(exc).__name__}")

        if matched_items:
            for item in matched_items[:5]:
                doc, item_entries = self._extract_item_entries(item, model)
                docs.append(doc)
                entries.extend(item_entries)
            return docs, entries, warnings

        # Fallback: query Hugging Face loom-fun org directly for brand-new cards not yet in loom-data.js
        try:
            r = self.client.get(
                f"{HF_API_BASE}/api/models",
                params={"author": "loom-fun", "search": model.display_name.split("-")[0], "limit": 5},
            )
            if r.status_code == 200:
                for hit in r.json():
                    rid = str(hit.get("id") or "")
                    if not rid or not _matches_model(rid, model) or "loom" not in rid.lower():
                        continue
                    readme_url = f"{HF_API_BASE}/{rid}/raw/main/README.md"
                    try:
                        rm_text, c_path, c_hash = _cached_get(
                            self.client, self.cache, f"loom_hf:{readme_url}", readme_url, "text/markdown", refresh=refresh
                        )
                        docs.append(
                            CollectedDocument(
                                url=f"{HF_API_BASE}/{rid}",
                                source_type=SourceType.HUGGINGFACE,
                                source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                                title=f"Loom HF Card: {rid}",
                                text=rm_text[:15000],
                                raw_cache_path=c_path,
                                content_hash=c_hash,
                                metadata={"provider": "loom_hf_fallback", "repo": rid},
                            )
                        )
                    except httpx.HTTPError:
                        continue
        except (httpx.HTTPError, ValueError) as exc:
            warnings.append(f"Loom HF fallback failed: {type(exc).__name__}")

        return docs, entries, warnings
