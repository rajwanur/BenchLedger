"""Deterministic Hugging Face Hub ground-truth profiler."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import httpx
from pydantic import BaseModel, Field

from modelinfo.models import ArtifactType, ModelArchitecture, ModelArtifact, ModelRecord

HF_API_BASE = "https://huggingface.co"

_QUANT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(UD-IQ\d_[A-Z0-9]+|UD-Q\d_K(?:_[A-Z0-9]+)?)\b", re.IGNORECASE),
    re.compile(r"\b(IQ\d_[A-Z0-9]+|Q\d_K(?:_[A-Z0-9]+)?|Q\d_[01])\b", re.IGNORECASE),
    re.compile(r"\b(MXFP4|NVFP4|FP8|BF16|FP16|F16|F32|AWQ|GPTQ|EXL[23])\b", re.IGNORECASE),
]

_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.(?P<ext>gguf|safetensors)$", re.IGNORECASE)
_MOE_NAME_RE = re.compile(r"(?P<total>\d+(?:\.\d+)?)\s*B[-_\s]*A(?P<active>\d+(?:\.\d+)?)\s*B", re.IGNORECASE)
_PARAMS_NAME_RE = re.compile(r"(?<![A-Za-z0-9])(?P<total>\d+(?:\.\d+)?)\s*B(?![A-Za-z0-9])", re.IGNORECASE)

_REPACK_NAME_RE = re.compile(
    r"[-_](?:gguf|mlx(?:-\d+bit)?|awq|gptq|exl[23]|fp8|fp4|nvfp4|mxfp4|bnb|uncensored|unbound|abliterated|cyber|heretic)(?:[-_]|$)",
    re.IGNORECASE,
)
_MMPROJ_KEYWORDS = ("mmproj", "vision", "projector", "clip")
_DRAFT_KEYWORDS = ("dspark", "dflash", "eagle", "draft", "mtp")
_AUX_KEYWORDS = ("imatrix", "tokenizer", "vocab")


class HFProfileResult(BaseModel):
    model: ModelRecord
    artifacts: list[ModelArtifact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def parse_quant_label(name: str) -> str | None:
    """Extract canonical quantization label from a filename or repo name."""
    for pattern in _QUANT_PATTERNS:
        match = pattern.search(name)
        if match:
            return match.group(1).upper()
    return None


def _is_quant_or_repack(repo_id: str, tags: list[str]) -> bool:
    stem = repo_id.split("/")[-1]
    if _REPACK_NAME_RE.search(stem):
        return True
    tags_lower = {t.lower() for t in tags}
    if "gguf" in tags_lower:
        return True
    if any(t.startswith("base_model:quantized:") for t in tags_lower):
        return True
    return False


def _extract_base_model_from_tags(tags: list[str]) -> str | None:
    quant_bases: list[str] = []
    other_bases: list[str] = []
    for tag in tags:
        low = tag.lower()
        if low.startswith("base_model:quantized:"):
            quant_bases.append(tag.split("base_model:quantized:", 1)[1].strip())
        elif low.startswith("base_model:") and tag.count(":") == 1:
            other_bases.append(tag.split("base_model:", 1)[1].strip())
    for candidate in quant_bases:
        if "/" in candidate:
            return candidate
    for candidate in other_bases:
        if "/" in candidate and not candidate.lower().endswith("-base"):
            return candidate
    return None


def _classify_gguf_filename(rfilename: str) -> ArtifactType | None:
    """Return auxiliary artifact type if filename is NOT main model weights."""
    lower = rfilename.lower()
    if any(kw in lower for kw in _MMPROJ_KEYWORDS):
        return ArtifactType.MMPROJ
    if any(kw in lower for kw in _DRAFT_KEYWORDS):
        return ArtifactType.SPEC_DRAFT
    if any(kw in lower for kw in _AUX_KEYWORDS):
        return ArtifactType.OTHER
    return None


def _file_size_bytes(sibling: dict[str, Any]) -> int:
    size = sibling.get("size")
    if isinstance(size, (int, float)) and size >= 0:
        return int(size)
    lfs = sibling.get("lfs")
    if isinstance(lfs, dict) and isinstance(lfs.get("size"), (int, float)):
        return int(lfs["size"])
    return 0


def _file_sha256(sibling: dict[str, Any]) -> str | None:
    lfs = sibling.get("lfs")
    if isinstance(lfs, dict) and isinstance(lfs.get("oid"), str):
        return lfs["oid"]
    return None


def _repo_file_url(repo_id: str, filename: str) -> str:
    return f"{HF_API_BASE}/{repo_id}/resolve/main/{filename}"


def group_gguf_shards(
    repo_id: str,
    siblings: list[dict[str, Any]],
    quantizer: str | None = None,
) -> list[ModelArtifact]:
    """Group multi-shard GGUF files into single ModelArtifact entries and classify auxiliary files."""
    artifacts: list[ModelArtifact] = []
    shard_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sib in siblings:
        rfilename = sib.get("rfilename", "")
        if not rfilename.lower().endswith(".gguf"):
            continue
        aux_type = _classify_gguf_filename(rfilename)
        if aux_type is not None:
            size_gb = round(_file_size_bytes(sib) / (1024**3), 2)
            artifacts.append(
                ModelArtifact(
                    hf_repo_id=repo_id,
                    filename=rfilename,
                    filenames=[rfilename],
                    artifact_type=aux_type,
                    quantization=parse_quant_label(rfilename),
                    quantizer=quantizer,
                    format="gguf",
                    disk_size_gb=size_gb,
                    shard_count=1,
                    sha256=_file_sha256(sib),
                    url=_repo_file_url(repo_id, rfilename),
                )
            )
            continue

        match = _SHARD_RE.match(rfilename)
        if match:
            shard_groups[match.group("base")].append(sib)
        else:
            size_gb = round(_file_size_bytes(sib) / (1024**3), 2)
            artifacts.append(
                ModelArtifact(
                    hf_repo_id=repo_id,
                    filename=rfilename,
                    filenames=[rfilename],
                    artifact_type=ArtifactType.WEIGHTS,
                    quantization=parse_quant_label(rfilename) or parse_quant_label(repo_id),
                    quantizer=quantizer,
                    format="gguf",
                    disk_size_gb=size_gb,
                    shard_count=1,
                    sha256=_file_sha256(sib),
                    url=_repo_file_url(repo_id, rfilename),
                )
            )

    for base_name, group in shard_groups.items():
        group_sorted = sorted(group, key=lambda s: s.get("rfilename", ""))
        filenames = [s["rfilename"] for s in group_sorted]
        total_bytes = sum(_file_size_bytes(s) for s in group_sorted)
        rep_filename = f"{base_name}.gguf"
        artifacts.append(
            ModelArtifact(
                hf_repo_id=repo_id,
                filename=rep_filename,
                filenames=filenames,
                artifact_type=ArtifactType.SHARD,
                quantization=parse_quant_label(base_name) or parse_quant_label(repo_id),
                quantizer=quantizer,
                format="gguf",
                disk_size_gb=round(total_bytes / (1024**3), 2),
                shard_count=len(filenames),
                sha256=_file_sha256(group_sorted[0]),
                url=_repo_file_url(repo_id, filenames[0]),
            )
        )

    return sorted(artifacts, key=lambda a: (a.artifact_type.value, a.disk_size_gb, a.filename))


def _extract_safetensors_artifact(
    repo_id: str,
    siblings: list[dict[str, Any]],
    quantizer: str | None = None,
    artifact_type: ArtifactType = ArtifactType.WEIGHTS,
) -> ModelArtifact | None:
    st_files = [s for s in siblings if s.get("rfilename", "").lower().endswith(".safetensors")]
    if not st_files:
        return None
    st_sorted = sorted(st_files, key=lambda s: s.get("rfilename", ""))
    total_bytes = sum(_file_size_bytes(s) for s in st_sorted)
    filenames = [s["rfilename"] for s in st_sorted]
    label = parse_quant_label(repo_id) or "BF16"
    return ModelArtifact(
        hf_repo_id=repo_id,
        filename=filenames[0] if len(filenames) == 1 else f"{repo_id.split('/')[-1]} ({len(filenames)} shards)",
        filenames=filenames,
        artifact_type=artifact_type,
        quantization=label,
        quantizer=quantizer,
        format="safetensors",
        disk_size_gb=round(total_bytes / (1024**3), 2),
        shard_count=len(filenames),
        sha256=_file_sha256(st_sorted[0]),
        url=f"{HF_API_BASE}/{repo_id}/tree/main",
    )


_TRAILING_VARIANT_RE = re.compile(r"[-_](?:Instruct|Chat|Base|It|Preview|FP8|BF16)$", re.IGNORECASE)
_TRAILING_PARAMS_RE = re.compile(r"[-_]\d+(?:\.\d+)?B(?:[-_]A\d+(?:\.\d+)?B)?$", re.IGNORECASE)
_VERSION_TOKEN_RE = re.compile(r"^v?\d+[a-z]?$", re.IGNORECASE)


def _generate_aliases(repo_id: str) -> list[str]:
    stem = repo_id.split("/")[-1]
    stem = re.sub(r"[-_](GGUF|EXL3|EXL2|AWQ|GPTQ|MLX.*)$", "", stem, flags=re.IGNORECASE)
    aliases = {stem}
    cleaned = _TRAILING_VARIANT_RE.sub("", stem)
    if cleaned and cleaned != stem:
        aliases.add(cleaned)
    # Strip trailing parameter counts (e.g. "NemoChonk-Nano-95B-A7B" -> "NemoChonk-Nano") only when
    # at least two alphabetic words remain so family-only names like "Qwen2.5" or "Qwen4" stay excluded.
    short = _TRAILING_PARAMS_RE.sub("", cleaned)
    if short and short != cleaned:
        alpha_words = [
            t
            for t in re.split(r"[-_\s.]+", short)
            if re.search(r"[A-Za-z]", t) and not _VERSION_TOKEN_RE.fullmatch(t)
        ]
        if len(alpha_words) >= 2:
            aliases.add(short)
    for base in list(aliases):
        aliases.add(base.replace("-", " "))
        aliases.add(base.replace("_", "-"))
    return sorted(a for a in aliases if a)


def parse_model_config(
    repo_id: str,
    api_meta: dict[str, Any],
    config_json: dict[str, Any] | None = None,
) -> ModelRecord:
    """Build a ModelRecord from Hugging Face API metadata and config.json."""
    cfg = config_json or {}
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    stem = repo_id.split("/")[-1]

    num_experts = (
        text_cfg.get("num_local_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_experts")
    )
    experts_per_tok = text_cfg.get("num_experts_per_tok") or text_cfg.get("num_selected_experts")

    moe_match = _MOE_NAME_RE.search(stem)
    if (isinstance(num_experts, int) and num_experts > 1) or moe_match:
        architecture = ModelArchitecture.MOE
    elif text_cfg.get("num_hidden_layers"):
        architecture = ModelArchitecture.DENSE
    else:
        architecture = ModelArchitecture.UNKNOWN

    total_params_b: float | None = None
    safetensors_meta = api_meta.get("safetensors")
    if isinstance(safetensors_meta, dict) and isinstance(safetensors_meta.get("total"), (int, float)):
        total_params_b = round(float(safetensors_meta["total"]) / 1e9, 2)
    elif moe_match:
        total_params_b = float(moe_match.group("total"))
    else:
        p_match = _PARAMS_NAME_RE.search(stem)
        if p_match:
            total_params_b = float(p_match.group("total"))

    active_params_b: float | None = None
    if architecture == ModelArchitecture.MOE:
        if moe_match:
            active_params_b = float(moe_match.group("active"))
        elif (
            total_params_b
            and isinstance(num_experts, int)
            and isinstance(experts_per_tok, int)
            and num_experts > 0
        ):
            routed_frac = experts_per_tok / num_experts
            active_params_b = round(total_params_b * min(1.0, routed_frac + 0.05), 2)
    elif architecture == ModelArchitecture.DENSE:
        active_params_b = total_params_b

    num_hidden_layers = text_cfg.get("num_hidden_layers")
    num_attention_heads = text_cfg.get("num_attention_heads")
    num_key_value_heads = text_cfg.get("num_key_value_heads") or num_attention_heads
    hidden_size = text_cfg.get("hidden_size")
    head_dim = text_cfg.get("head_dim")
    if head_dim is None and isinstance(hidden_size, int) and isinstance(num_attention_heads, int) and num_attention_heads > 0:
        head_dim = hidden_size // num_attention_heads

    native_context_len = (
        text_cfg.get("max_position_embeddings")
        or text_cfg.get("model_max_length")
        or text_cfg.get("seq_length")
    )

    tags: list[str] = api_meta.get("tags") or []
    tags_lower = {t.lower() for t in tags}
    pipeline_tag = str(api_meta.get("pipeline_tag") or "").lower()
    if "vision_config" in cfg or "image-text-to-text" in pipeline_tag or "vision" in tags_lower:
        modality = "vision-language"
    else:
        modality = "text"

    card_data = api_meta.get("cardData") if isinstance(api_meta.get("cardData"), dict) else {}
    license_name = card_data.get("license")
    if isinstance(license_name, list):
        license_name = ", ".join(str(x) for x in license_name)
    elif license_name is None:
        for tag in tags:
            if tag.startswith("license:"):
                license_name = tag.split(":", 1)[1]
                break

    release_raw = api_meta.get("createdAt")
    release_date = release_raw[:10] if isinstance(release_raw, str) and len(release_raw) >= 10 else None

    return ModelRecord(
        hf_repo_id=repo_id,
        display_name=re.sub(r"[-_]GGUF$", "", stem, flags=re.IGNORECASE),
        aliases=_generate_aliases(repo_id),
        architecture=architecture,
        total_params_b=total_params_b,
        active_params_b=active_params_b,
        num_hidden_layers=num_hidden_layers if isinstance(num_hidden_layers, int) else None,
        num_key_value_heads=num_key_value_heads if isinstance(num_key_value_heads, int) else None,
        head_dim=head_dim if isinstance(head_dim, int) else None,
        hidden_size=hidden_size if isinstance(hidden_size, int) else None,
        native_context_len=native_context_len if isinstance(native_context_len, int) else None,
        modality=modality,
        release_date=release_date,
        license=str(license_name) if license_name else None,
    )


def _norm_tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


class HFProfiler:
    """Queries the Hugging Face Hub API for ground-truth model specs and artifacts."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        hf_token: str = "",
        timeout: float = 20.0,
    ) -> None:
        headers = {"User-Agent": "benchledger/0.1"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        self._owns_client = client is None
        self.client = client or httpx.Client(headers=headers, timeout=timeout, follow_redirects=True)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> HFProfiler:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def resolve_repo_id(self, query: str) -> str:
        cleaned = query.strip().removeprefix("https://huggingface.co/").strip("/")
        if "/" in cleaned:
            return cleaned
        resp = self.client.get(
            f"{HF_API_BASE}/api/models",
            params={"search": cleaned, "limit": 15, "sort": "downloads", "direction": -1},
        )
        resp.raise_for_status()
        results = resp.json()
        if not results:
            raise ValueError(f"No Hugging Face model found matching '{query}'.")

        q_tokens = _norm_tokens(cleaned)
        # 1. Prefer a canonical non-quant/non-repack repo whose stem matches query tokens
        for item in results:
            rid = str(item.get("id") or "")
            tags = item.get("tags") or []
            if not rid or _is_quant_or_repack(rid, tags):
                continue
            stem_tokens = _norm_tokens(rid.split("/")[-1])
            if q_tokens and q_tokens <= stem_tokens:
                return rid

        # 2. Otherwise follow base_model:quantized:<canonical> tag from the top hit
        for item in results:
            tags = item.get("tags") or []
            base_id = _extract_base_model_from_tags(tags)
            if base_id:
                return base_id

        # 3. Fallback to highest-download non-repack hit, else top hit
        for item in results:
            rid = str(item.get("id") or "")
            tags = item.get("tags") or []
            if rid and not _is_quant_or_repack(rid, tags):
                return rid
        return str(results[0]["id"])

    def _fetch_repo_meta(self, repo_id: str) -> dict[str, Any]:
        resp = self.client.get(f"{HF_API_BASE}/api/models/{repo_id}", params={"blobs": "true"})
        resp.raise_for_status()
        return resp.json()

    def _fetch_config_json(self, repo_id: str) -> tuple[dict[str, Any] | None, str | None]:
        try:
            resp = self.client.get(f"{HF_API_BASE}/{repo_id}/raw/main/config.json")
            if resp.status_code == 200:
                return resp.json(), None
            if resp.status_code in (401, 403):
                return None, f"config.json for {repo_id} is gated or requires HF_TOKEN (HTTP {resp.status_code})."
            if resp.status_code == 404:
                return None, f"config.json not found in {repo_id}."
            return None, f"Could not fetch config.json for {repo_id} (HTTP {resp.status_code})."
        except (httpx.HTTPError, ValueError) as exc:
            return None, f"Error fetching config.json for {repo_id}: {exc}"

    def _search_models(self, search: str, limit: int = 12) -> list[dict[str, Any]]:
        try:
            resp = self.client.get(
                f"{HF_API_BASE}/api/models",
                params={"search": search, "limit": limit, "sort": "downloads", "direction": -1},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data if isinstance(data, list) else []
        except (httpx.HTTPError, ValueError):
            return []

    def profile_model(
        self,
        query: str,
        quantizers: list[str] | None = None,
        max_quant_repos: int = 8,
    ) -> HFProfileResult:
        warnings: list[str] = []
        repo_id = self.resolve_repo_id(query)
        api_meta = self._fetch_repo_meta(repo_id)
        config_json, cfg_warn = self._fetch_config_json(repo_id)
        if cfg_warn:
            warnings.append(cfg_warn)

        model = parse_model_config(repo_id, api_meta, config_json)
        artifacts: list[ModelArtifact] = []

        # Base repo artifacts (GGUF or safetensors)
        siblings = api_meta.get("siblings") or []
        base_author = repo_id.split("/")[0] if "/" in repo_id else None
        base_ggufs = group_gguf_shards(repo_id, siblings, quantizer=base_author)
        artifacts.extend(base_ggufs)
        if not base_ggufs:
            base_st = _extract_safetensors_artifact(repo_id, siblings, quantizer=base_author)
            if base_st:
                artifacts.append(base_st)

        # Discover community quant repos
        stem = re.sub(r"[-_]GGUF$", "", repo_id.split("/")[-1], flags=re.IGNORECASE)
        preferred_quantizers = {q.lower() for q in (quantizers or [])}
        seen_repos = {repo_id.lower()}

        candidates = self._search_models(f"{stem} GGUF", limit=25)
        scored_candidates: list[tuple[int, str]] = []
        for item in candidates:
            cid = str(item.get("id") or "")
            if not cid or cid.lower() in seen_repos:
                continue
            author = cid.split("/")[0].lower() if "/" in cid else ""
            c_lower = cid.lower()
            if "gguf" not in c_lower and author not in preferred_quantizers:
                continue
            if stem.lower().replace("-instruct", "") not in c_lower:
                continue
            priority = 0 if author in preferred_quantizers else 1
            scored_candidates.append((priority, cid))

        scored_candidates.sort(key=lambda x: x[0])
        for _, q_repo in scored_candidates[:max_quant_repos]:
            seen_repos.add(q_repo.lower())
            try:
                q_meta = self._fetch_repo_meta(q_repo)
                q_author = q_repo.split("/")[0] if "/" in q_repo else None
                q_artifacts = group_gguf_shards(q_repo, q_meta.get("siblings") or [], quantizer=q_author)
                artifacts.extend(q_artifacts)
            except httpx.HTTPError as exc:
                warnings.append(f"Skipped quant repo {q_repo}: {exc}")

        # Discover companion speculative decoding draft repos (DFlash / DFlash 2 / EAGLE)
        base_stem_short = re.sub(r"[-_](Instruct|Chat|Base)$", "", stem, flags=re.IGNORECASE)
        for spec_kw in ("dflash", "eagle"):
            spec_hits = self._search_models(f"{base_stem_short} {spec_kw}", limit=8)
            for item in spec_hits:
                sid = str(item.get("id") or "")
                if not sid or sid.lower() in seen_repos:
                    continue
                s_lower = sid.lower()
                if spec_kw not in s_lower:
                    continue
                if base_stem_short.lower() not in s_lower:
                    continue
                seen_repos.add(sid.lower())
                try:
                    s_meta = self._fetch_repo_meta(sid)
                    s_siblings = s_meta.get("siblings") or []
                    s_author = sid.split("/")[0] if "/" in sid else None
                    s_ggufs = group_gguf_shards(sid, s_siblings, quantizer=s_author)
                    if s_ggufs:
                        for art in s_ggufs:
                            if art.artifact_type != ArtifactType.MMPROJ:
                                art.artifact_type = ArtifactType.SPEC_DRAFT
                            artifacts.append(art)
                    else:
                        s_st = _extract_safetensors_artifact(
                            sid, s_siblings, quantizer=s_author, artifact_type=ArtifactType.SPEC_DRAFT
                        )
                        if s_st:
                            artifacts.append(s_st)
                except httpx.HTTPError as exc:
                    warnings.append(f"Skipped draft repo {sid}: {exc}")

        # Physics sanity floor: never classify tiny helper files as model weights
        if model.total_params_b and model.total_params_b > 0:
            min_weight_gb = max(0.8, model.total_params_b * 0.12)
            for art in artifacts:
                if art.artifact_type in (ArtifactType.WEIGHTS, ArtifactType.SHARD) and art.disk_size_gb < min_weight_gb:
                    art.artifact_type = ArtifactType.OTHER

        return HFProfileResult(model=model, artifacts=artifacts, warnings=warnings)
