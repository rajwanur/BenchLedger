"""Deterministic Tier-1 collector for JohannesBertens/strix-benchmarks."""

from __future__ import annotations

import json
import re
import statistics
from typing import Any

import httpx

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.extractor.patterns import model_aliases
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

REPO = "JohannesBertens/strix-benchmarks"
TREE_API_URL = f"https://api.github.com/repos/{REPO}/git/trees/HEAD?recursive=1"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/HEAD"
BLOB_BASE = f"https://github.com/{REPO}/blob/main"

_ISO_TS_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T")

_PROFILE_ENGINE_MAP: dict[str, EngineName] = {
    "crucible": EngineName.CRUCIBLE,
    "gufo": EngineName.GUFO,
    "snailgufo": EngineName.GUFO,
    "mbufo": EngineName.GUFO,
    "loom": EngineName.LOOM,
    "loom-q4": EngineName.LOOM,
    "loom-q8": EngineName.LOOM,
    "ciru-crown": EngineName.LOOM,
    "ciru-masterclass": EngineName.LOOM,
    "halogen": EngineName.HALOGEN,
    "strata": EngineName.STRATA,
    "llama.cpp": EngineName.LLAMA_CPP,
    "strix-llama": EngineName.LLAMA_CPP,
    "strix-lab": EngineName.STRIX_HALO_ENGINE_LAB,
}

# Known non-model top-level directories under results/ (used to guard default Qwen4 layout).
_KNOWN_NON_MODEL_DIRS = {
    "audit-20261213",
    "reference",
    "nemochonk",
    "muse-glimmer-1.5",
    "qwen3.8-flash-next",
    "hy41",
    "deepseek-1214",
    "mistral-5-flash",
}

_SLUG_ALIASES: dict[str, tuple[str, ...]] = {
    "nemochonk": ("nemochonk", "mistral5nano"),
    "hy41": ("hy41", "hy41flash"),
    "deepseek-1214": ("deepseek1214", "deepseekv41flash1214", "deepseekv41"),
    "mistral-5-flash": ("mistral5flash", "nemochonkflash"),
    "qwen3.8-flash-next": ("qwen38flashnext",),
    "muse-glimmer-1.5": ("museglimmer15",),
}


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _parse_iso_date(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _ISO_TS_RE.match(raw.strip())
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw.strip()):
        return raw.strip()[:10]
    return None


def _map_engine(engine_or_profile: str) -> EngineName:
    key = (engine_or_profile or "").strip().lower()
    if key in _PROFILE_ENGINE_MAP:
        return _PROFILE_ENGINE_MAP[key]
    for prefix, eng in _PROFILE_ENGINE_MAP.items():
        if key.startswith(prefix):
            return eng
    return EngineName.OTHER


def _map_spec_decoding(mode: str | None) -> SpecDecodingMethod:
    low = (mode or "").strip().lower()
    if not low:
        return SpecDecodingMethod.UNKNOWN
    if "dflash2" in low or "dspark" in low:
        return SpecDecodingMethod.DFLASH2
    if "dflash" in low:
        return SpecDecodingMethod.DFLASH
    if "mtp" in low:
        return SpecDecodingMethod.MTP
    if low in ("none", "off", "ar", "vanilla", "base", "autoregressive"):
        return SpecDecodingMethod.NONE
    return SpecDecodingMethod.UNKNOWN


def _slug_matches_model(slug: str, model: ModelRecord) -> bool:
    slug_c = _compact(slug)
    if not slug_c:
        return False
    repo_stem_c = _compact(model.hf_repo_id.split("/")[-1])
    aliases_c = [_compact(a) for a in model_aliases(model)]
    candidates = {repo_stem_c, *aliases_c} - {""}

    # Exact or prefix match for descriptive slugs
    for cand in candidates:
        if slug_c == cand:
            return True
        if len(slug_c) >= 6 and (slug_c in cand or cand in slug_c):
            return True

    # Handle repo's curated shorthand slugs (e.g. "hy41" -> "Hy4.1-flash", "nemochonk" -> "NemoChonk-Nano")
    for pattern in _SLUG_ALIASES.get(slug.lower(), ()):
        if pattern in repo_stem_c or any(pattern in c for c in candidates):
            return True
    return False


def _run_model_matches(run_model: str | None, model: ModelRecord) -> bool:
    if not run_model:
        return True
    rm_lower = run_model.strip().lower()
    if rm_lower == model.hf_repo_id.lower():
        return True
    rm_c = _compact(run_model)
    stem_c = _compact(model.hf_repo_id.split("/")[-1])
    if rm_c and stem_c and (rm_c == stem_c or rm_c in stem_c or stem_c in rm_c):
        return True
    return any(_compact(a) in rm_c or rm_c in _compact(a) for a in model_aliases(model) if len(_compact(a)) >= 5)


def _median_metric(cases: list[dict[str, Any]], key: str) -> float | None:
    vals = [
        float(c[key])
        for c in cases
        if isinstance(c, dict) and isinstance(c.get(key), (int, float))
    ]
    if not vals:
        return None
    return round(float(statistics.median(vals)), 2)


def _is_qwen4_35b(model: ModelRecord) -> bool:
    c = _compact(model.hf_repo_id)
    return "qwen435b" in c


class StrixBenchmarksCollector:
    """Fetches latest structured Strix Halo speed runs from JohannesBertens/strix-benchmarks."""

    def __init__(
        self,
        cache: DiskCache,
        github_token: str = "",
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.cache = cache
        self.headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "benchledger/0.1",
        }
        if github_token:
            self.headers["Authorization"] = f"Bearer {github_token}"
        self._owns_client = client is None
        self.client = client or httpx.Client(headers=self.headers, timeout=timeout, follow_redirects=True)

    def _fetch_text(self, url: str, cache_key: str, content_type: str = "application/json", refresh: bool = False) -> tuple[str | None, str, str]:
        if not refresh:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached.body, cached.path, cached.content_hash
        resp = self.client.get(url, headers=self.headers)
        if resp.status_code != 200:
            return None, "", ""
        saved = self.cache.set(cache_key, url, resp.text, content_type=content_type)
        return saved.body, saved.path, saved.content_hash

    def _fetch_raw_json(self, rel_path: str, refresh: bool = False) -> tuple[Any | None, str, str]:
        url = f"{RAW_BASE}/{rel_path}"
        body, c_path, c_hash = self._fetch_text(
            url,
            cache_key=f"strixbench:{rel_path}",
            content_type="application/json",
            refresh=refresh,
        )
        if not body:
            return None, "", ""
        try:
            return json.loads(body), c_path, c_hash
        except Exception:
            return None, "", ""

    def collect(
        self,
        model: ModelRecord,
        refresh: bool = False,
    ) -> tuple[list[CollectedDocument], list[BenchmarkEntry], list[str]]:
        docs: list[CollectedDocument] = []
        entries: list[BenchmarkEntry] = []
        warnings: list[str] = []

        try:
            tree_body, _, _ = self._fetch_text(TREE_API_URL, "strixbench:tree", refresh=refresh)
        except httpx.HTTPError as exc:
            warnings.append(f"strix-benchmarks tree fetch failed: {type(exc).__name__}")
            return docs, entries, warnings

        if not tree_body:
            warnings.append("strix-benchmarks tree unavailable (rate-limited or unreachable)")
            return docs, entries, warnings

        try:
            tree_items = json.loads(tree_body).get("tree") or []
        except Exception as exc:
            warnings.append(f"strix-benchmarks tree parse failed: {type(exc).__name__}")
            return docs, entries, warnings

        path_set = {t.get("path") for t in tree_items if isinstance(t, dict) and isinstance(t.get("path"), str)}

        # Layout A: results/<model_slug>/speed.json
        for path in sorted(path_set):
            parts = path.split("/")
            if len(parts) == 3 and parts[0] == "results" and parts[2] == "speed.json":
                slug = parts[1]
                if not _slug_matches_model(slug, model):
                    continue
                payload, c_path, c_hash = self._fetch_raw_json(path, refresh=refresh)
                if not isinstance(payload, list):
                    continue
                doc_url = f"{BLOB_BASE}/{path}"
                summary_lines: list[str] = []
                for item in payload:
                    if not isinstance(item, dict):
                        continue
                    cases = item.get("cases") if isinstance(item.get("cases"), list) else []
                    pp = _median_metric(cases, "prefill_tps")
                    tg = _median_metric(cases, "decode_tps")
                    if pp is None and tg is None:
                        continue
                    profile = str(item.get("profile") or "").strip()
                    version = str(item.get("version") or "").strip() or None
                    quant = str(item.get("quant") or "").strip() or None
                    mode = str(item.get("mode") or "").strip() or None
                    published = _parse_iso_date(str(item.get("run") or ""))
                    engine = _map_engine(profile)
                    spec = _map_spec_decoding(mode)
                    label = profile or engine.value
                    ver_tag = f" v{version}" if version else ""
                    q_tag = f", {quant}" if quant else ""
                    m_tag = f", {mode}" if mode else ""
                    speed_parts = []
                    if pp is not None:
                        speed_parts.append(f"prefill {pp:.2f} tok/s")
                    if tg is not None:
                        speed_parts.append(f"decode {tg:.2f} tok/s")
                    quote = (
                        f"JohannesBertens/strix-benchmarks ({slug} / {label}{ver_tag}{q_tag}{m_tag}, "
                        f"median of {len(cases)} cases, Strix Halo 128GB Linux ROCm): "
                        + ", ".join(speed_parts)
                    )
                    summary_lines.append(quote)
                    entries.append(
                        BenchmarkEntry(
                            model_id=model.id,
                            hardware_name="AMD Ryzen AI Max+ 395 (Strix Halo 128GB)",
                            hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                            node_count=1,
                            memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                            os=OSType.LINUX,
                            engine=engine,
                            backend=BackendType.ROCM_HIP,
                            engine_version=f"{profile} {version}".strip() if engine == EngineName.OTHER else version,
                            quantization=quant,
                            spec_decoding_method=spec,
                            concurrency=1,
                            prefill_tok_s=pp,
                            decode_tok_s_single=tg,
                            record_kind=RecordKind.MEASURED,
                            source_url=doc_url,
                            source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
                            published_at=published,
                            evidence_quote=quote,
                            physics_flag=PhysicsFlag.CONSISTENT,
                        )
                    )
                if summary_lines:
                    docs.append(
                        CollectedDocument(
                            url=doc_url,
                            source_type=SourceType.GITHUB,
                            source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
                            title=f"strix-benchmarks {slug} speed.json",
                            text="\n".join(summary_lines),
                            raw_cache_path=c_path,
                            content_hash=c_hash,
                            metadata={"repo": REPO, "layout": "speed_json", "slug": slug},
                        )
                    )

        # Layout B: results/<model_slug>/<profile>/<UTC timestamp>/speed/summary.json
        # Select ONLY the latest timestamp per (model_slug, profile).
        latest_by_profile: dict[tuple[str, str], tuple[str, str]] = {}
        is_qwen4 = _is_qwen4_35b(model)
        for path in path_set:
            parts = path.split("/")
            if len(parts) == 6 and parts[0] == "results" and parts[4] == "speed" and parts[5] == "summary.json":
                slug, profile, ts = parts[1], parts[2], parts[3]
                if not _slug_matches_model(slug, model):
                    continue
                key = (slug, profile)
                if key not in latest_by_profile or ts > latest_by_profile[key][0]:
                    latest_by_profile[key] = (ts, path)
            elif (
                is_qwen4
                and len(parts) == 5
                and parts[0] == "results"
                and parts[3] == "speed"
                and parts[4] == "summary.json"
                and parts[1] not in _KNOWN_NON_MODEL_DIRS
            ):
                profile, ts = parts[1], parts[2]
                key = ("qwen4-35b-a3b", profile)
                if key not in latest_by_profile or ts > latest_by_profile[key][0]:
                    latest_by_profile[key] = (ts, path)

        for (slug, profile), (ts, summary_path) in sorted(latest_by_profile.items()):
            cases, c_path, c_hash = self._fetch_raw_json(summary_path, refresh=refresh)
            if not isinstance(cases, list) or not cases:
                continue

            run_path = summary_path.replace("/speed/summary.json", "/run.json")
            run_meta: dict[str, Any] = {}
            if run_path in path_set:
                fetched_meta, _, _ = self._fetch_raw_json(run_path, refresh=refresh)
                if isinstance(fetched_meta, dict):
                    run_meta = fetched_meta

            # Strict attribution guardrail: verify run.json["model"] when present.
            run_model = run_meta.get("model") if isinstance(run_meta.get("model"), str) else None
            if run_model and not _run_model_matches(run_model, model):
                continue

            pp = _median_metric(cases, "prefill_tps")
            tg = _median_metric(cases, "decode_tps")
            if pp is None and tg is None:
                continue

            raw_engine = str(run_meta.get("engine") or profile).strip()
            engine = _map_engine(raw_engine)
            if engine == EngineName.OTHER:
                engine = _map_engine(profile)
            version = str(run_meta.get("version") or "").strip() or None
            mode = str(run_meta.get("mode") or "").strip() or None
            options = run_meta.get("options") if isinstance(run_meta.get("options"), dict) else {}
            quant = str(options.get("QUANT") or "").strip() or None
            published = _parse_iso_date(ts)
            spec = _map_spec_decoding(mode)
            ver_tag = f" v{version}" if version else ""
            q_tag = f", {quant}" if quant else ""
            m_tag = f", {mode}" if mode else ""
            speed_parts = []
            if pp is not None:
                speed_parts.append(f"prefill {pp:.2f} tok/s")
            if tg is not None:
                speed_parts.append(f"decode {tg:.2f} tok/s")
            doc_url = f"{BLOB_BASE}/{summary_path}"
            quote = (
                f"JohannesBertens/strix-benchmarks ({slug}/{profile}, {raw_engine}{ver_tag}{q_tag}{m_tag}, "
                f"median of {len(cases)} cases, Strix Halo 128GB Linux ROCm): "
                + ", ".join(speed_parts)
            )
            docs.append(
                CollectedDocument(
                    url=doc_url,
                    source_type=SourceType.GITHUB,
                    source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
                    title=f"strix-benchmarks {slug}/{profile} ({published or ts})",
                    published_at=published,
                    text=quote,
                    raw_cache_path=c_path,
                    content_hash=c_hash,
                    metadata={"repo": REPO, "layout": "run_summary", "slug": slug, "profile": profile, "ts": ts},
                )
            )
            entries.append(
                BenchmarkEntry(
                    model_id=model.id,
                    hardware_name="AMD Ryzen AI Max+ 395 (Strix Halo 128GB)",
                    hardware_match=HardwareMatch.EXACT_STRIX_HALO,
                    node_count=1,
                    memory_mode=MemoryMode.FULL_UNIFIED_RAM,
                    os=OSType.LINUX,
                    engine=engine,
                    backend=BackendType.ROCM_HIP,
                    engine_version=f"{raw_engine} {version}".strip() if engine == EngineName.OTHER else version,
                    quantization=quant,
                    spec_decoding_method=spec,
                    concurrency=1,
                    prefill_tok_s=pp,
                    decode_tok_s_single=tg,
                    record_kind=RecordKind.MEASURED,
                    source_url=doc_url,
                    source_trust_tier=SourceTrustTier.VERIFIED_CURATED,
                    published_at=published,
                    evidence_quote=quote,
                    physics_flag=PhysicsFlag.CONSISTENT,
                )
            )

        return docs, entries, warnings
