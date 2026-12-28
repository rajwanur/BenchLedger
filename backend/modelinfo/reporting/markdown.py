"""Consistent GFM Markdown report renderer for single models and side-by-side comparisons."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from modelinfo.config import HardwareProfile
from modelinfo.models import (
    ArtifactType,
    BenchmarkEntry,
    FitStatus,
    ModelArtifact,
    ModelRecord,
    SourceRecord,
    StorageRecommendation,
)
from modelinfo.physics import evaluate_quant_fit
from modelinfo.reporting.analyzer import analyze_model
from modelinfo.reporting.manifest import build_manifest

_PREFERRED_QUANTIZERS = ("unsloth", "bartowski", "ggml-org", "lmstudio-community", "mradermacher")
_ULTRA_LOW_PREFIXES = ("IQ1", "IQ2", "Q2_K")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-").lower()


def _storage_badge(rec: StorageRecommendation) -> str:
    return {
        StorageRecommendation.NAS_OK: "NAS OK",
        StorageRecommendation.LOCAL_SSD_RECOMMENDED: "Local SSD Rec.",
        StorageRecommendation.LOCAL_NVME_REQUIRED: "Local NVMe Req.",
    }[rec]


def _fit_badge(status: FitStatus) -> str:
    return {
        FitStatus.FITS_COMFORTABLY: "Fits",
        FitStatus.TIGHT_REDUCE_CTX_OR_KV: "Tight",
        FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT: "Exceeds",
        FitStatus.REQUIRES_SSD_STREAMING: "SSD Stream",
    }[status]


def deduplicate_quant_artifacts(
    artifacts: list[ModelArtifact],
    include_ultra_low: bool = False,
) -> list[ModelArtifact]:
    """Keep one best representative artifact per quantization label."""
    weights = [a for a in artifacts if a.artifact_type in (ArtifactType.WEIGHTS, ArtifactType.SHARD)]
    if not include_ultra_low:
        filtered = [a for a in weights if not (a.quantization or "").upper().startswith(_ULTRA_LOW_PREFIXES)]
        if filtered:
            weights = filtered

    best_by_quant: dict[str, ModelArtifact] = {}
    for art in weights:
        key = (art.quantization or art.format).upper()
        cur = best_by_quant.get(key)
        if cur is None:
            best_by_quant[key] = art
            continue
        cur_rank = _PREFERRED_QUANTIZERS.index(cur.quantizer.lower()) if cur.quantizer and cur.quantizer.lower() in _PREFERRED_QUANTIZERS else 99
        new_rank = _PREFERRED_QUANTIZERS.index(art.quantizer.lower()) if art.quantizer and art.quantizer.lower() in _PREFERRED_QUANTIZERS else 99
        if new_rank < cur_rank or (new_rank == cur_rank and art.shard_count < cur.shard_count):
            best_by_quant[key] = art

    return sorted(best_by_quant.values(), key=lambda a: a.disk_size_gb)


def _format_bench_table(entries: list[BenchmarkEntry], title: str) -> str:
    lines = [
        f"### {title}",
        "",
        "| Engine | Backend | OS | Quant | Spec Decoding | Mode / Nodes | PP (tok/s) | TG 1-User | Trust | Flag | Conf | Source |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for e in entries:
        pp = f"{e.prefill_tok_s:.0f}" if e.prefill_tok_s is not None else "—"
        tg = f"{e.decode_tok_s_single:.1f}" if e.decode_tok_s_single is not None else (
            f"{e.decode_tok_s_total:.1f} (N={e.concurrency})" if e.decode_tok_s_total is not None else "—"
        )
        src_link = f"[link]({e.source_url})" if e.source_url else "—"
        lines.append(
            f"| {e.engine.value} | {e.backend.value} | {e.os.value} | {e.quantization or 'unknown'} "
            f"| {e.spec_decoding_method.value} | {e.memory_mode.value} ({e.node_count}n) "
            f"| {pp} | {tg} | {e.source_trust_tier.value} | `{e.physics_flag.value}` | {e.confidence_score:.2f} | {src_link} |"
        )
    return "\n".join(lines)


def render_model_report(
    model: ModelRecord,
    artifacts: list[ModelArtifact],
    entries: list[BenchmarkEntry],
    sources: list[SourceRecord],
    profile: HardwareProfile,
    kv_quant: str = "q8_0",
) -> str:
    verdict, diffs = analyze_model(model, entries, profile)
    manifests = build_manifest(model, artifacts, verdict, profile)
    gen_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        f"# {model.display_name} — Strix Halo 128GB Research Report",
        "",
        f"> **Target Profile:** {profile.display_name} (`{profile.architecture.gpu_target}`, ~{profile.architecture.est_bandwidth_gb_s_low:.0f}–{profile.architecture.est_bandwidth_gb_s_high:.0f} GB/s)  ",
        f"> **Hugging Face Repo:** `{model.hf_repo_id}`  |  **Generated:** {gen_date}",
        "",
        "---",
        "",
        "## 1. Verdict & OS Recommendation",
        "",
        f"- **Recommended OS:** `{verdict.recommended_os.value}`"
        + (" *(Linux dual-boot recommended)*" if verdict.dual_boot_recommended else " *(Stay on Windows)*"),
        f"- **Rationale:** {verdict.dual_boot_reason}",
    ]

    if verdict.best_windows:
        bw = verdict.best_windows
        lines.append(
            f"- **Best Windows Setup:** `{bw.engine.value}` / `{bw.backend.value}` — {bw.quantization or '?'}, "
            f"spec: `{bw.spec_decoding_method.value}`, PP: {bw.prefill_tok_s or '—'}, TG: **{bw.decode_tok_s_single or '—'} tok/s**"
        )
    else:
        lines.append("- **Best Windows Setup:** No verified single-node Windows benchmark yet.")

    if verdict.best_linux:
        bl = verdict.best_linux
        lines.append(
            f"- **Best Linux Setup:** `{bl.engine.value}` / `{bl.backend.value}` — {bl.quantization or '?'}, "
            f"spec: `{bl.spec_decoding_method.value}`, PP: {bl.prefill_tok_s or '—'}, TG: **{bl.decode_tok_s_single or '—'} tok/s**"
        )
    else:
        lines.append("- **Best Linux Setup:** No verified single-node Linux benchmark yet.")

    # Section 2: Specs, Memory Fit & Storage Placement (Physics Estimate)
    tot_p = f"{model.total_params_b:.2f}B" if model.total_params_b else "unknown"
    act_p = f"{model.active_params_b:.2f}B" if model.active_params_b else "unknown"
    ctx_s = f"{model.native_context_len:,}" if model.native_context_len else "unknown"
    lines.extend([
        "",
        "## 2. Model Specs, Memory Fit & Storage Placement",
        "",
        f"**Architecture:** `{model.architecture.value}` | **Total Params:** {tot_p} | **Active Params:** {act_p} | **Native Context:** {ctx_s} | **Modality:** `{model.modality}` | **License:** `{model.license or 'unknown'}`",
        "",
        f"> *Note:* Speed ceilings and RAM estimates below are `physics_estimate` calculations (KV cache `{kv_quant}`), never blended with measured benchmarks.",
        "",
        "| Quant | Source Repo | Disk GB | Shards | 96GB UMA | 112GB UMA | Storage | Est. Ceiling tok/s |",
        "| --- | --- | ---: | ---: | --- | --- | --- | ---: |",
    ])

    dedup_arts = deduplicate_quant_artifacts(artifacts)
    for art in dedup_arts:
        est = evaluate_quant_fit(model, art, profile, kv_quant=kv_quant)
        ceil = (
            f"{est.decode_ceiling_tok_s_low:.1f}–{est.decode_ceiling_tok_s_high:.1f}"
            if est.decode_ceiling_tok_s_low and est.decode_ceiling_tok_s_high
            else "n/a"
        )
        lines.append(
            f"| {est.quantization} | `{art.hf_repo_id}` | {est.disk_size_gb:.2f} | {art.shard_count} "
            f"| {_fit_badge(est.fit_by_preset.get('balanced_96gb', FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT))} "
            f"| {_fit_badge(est.fit_by_preset.get('max_model_112gb', FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT))} "
            f"| **{_storage_badge(est.storage_recommendation)}** | {ceil} |"
        )
    if not dedup_arts:
        lines.append("| *(no weight artifacts profiled yet)* | — | — | — | — | — | — | — |")

    # Section 3: Measured Comparison Matrix
    lines.extend(["", "## 3. Measured Benchmarks Comparison Matrix", ""])
    if verdict.single_node_ram_entries:
        lines.append(_format_bench_table(verdict.single_node_ram_entries, "Single-Node Unified RAM (Primary Ranking)"))
    else:
        lines.append("*No measured single-node unified-RAM benchmarks recorded yet. Run `modelinfo research` or paste Discord notes via `modelinfo ingest`.*")

    if verdict.ssd_streaming_entries:
        lines.extend(["", _format_bench_table(verdict.ssd_streaming_entries, "SSD-Streamed Runs (Local NVMe Required — Isolated)")])
    if verdict.multi_node_entries:
        lines.extend(["", _format_bench_table(verdict.multi_node_entries, "Multi-Node USB4 Runs (Isolated from 1-Node Ranking)")])
    if verdict.reference_other_hw_entries:
        lines.extend(["", _format_bench_table(verdict.reference_other_hw_entries, "Other Hardware Reference (Not Strix Halo)")])

    # Section 4: Why Numbers Differ
    lines.extend(["", "## 4. Why Numbers Differ", ""])
    if diffs:
        for d in diffs:
            lines.append(f"- **{d.title}:** {d.summary}")
    else:
        lines.append("- No conflicting benchmark modes detected yet.")

    # Section 5: Download, Storage & Reproducibility Manifest
    lines.extend(["", "## 5. Exact Download, Storage & Reproduction Manifest", ""])
    for m in manifests:
        lines.extend([
            f"### {m.recommended_setup_label}",
            f"- **Target OS:** `{m.target_os.value}` | **Engine:** `{m.engine.value}` (`{m.backend.value}`) | **Quant:** `{m.quantization}` | **Spec Decoding:** `{m.spec_decoding_method.value}`",
            f"- **Storage Placement:** **{_storage_badge(m.storage_recommendation)}** — {m.storage_reason}",
            f"- **BIOS / UMA:** {m.uma_note}",
            f"- **Total Disk Size:** {m.total_disk_gb:.2f} GB",
        ])
        if m.main_files:
            for a in m.main_files:
                lines.append(f"  - Weights: `{a.hf_repo_id}` / `{a.filename}` ({a.disk_size_gb:.2f} GB, {a.shard_count} shard(s))")
        if m.mmproj_files:
            for a in m.mmproj_files:
                lines.append(f"  - Vision `mmproj`: `{a.hf_repo_id}` / `{a.filename}` ({a.disk_size_gb:.2f} GB)")
        if m.draft_files:
            for a in m.draft_files:
                lines.append(f"  - Spec Draft: `{a.hf_repo_id}` / `{a.filename}` ({a.disk_size_gb:.2f} GB)")
        lines.extend([
            f"- **Launch Command** (`{m.launch_command_origin}`):",
            "```bash",
            m.launch_command,
            "```",
            "",
        ])

    # Section 6: Verified Evidence & Sources Log
    lines.extend(["## 6. Verified Evidence & Sources Log", ""])
    measured_entries = [e for e in entries if e.evidence_quote]
    if measured_entries:
        for e in measured_entries:
            src_disp = f"[{e.source_url}]({e.source_url})" if e.source_url else "manual"
            lines.append(
                f"- **{e.engine.value} / {e.os.value} / {e.quantization or '?'}** "
                f"(`{e.source_trust_tier.value}`, {e.published_at or 'undated'}) — {src_disp}  \n"
                f"  > {e.evidence_quote.replace(chr(10), ' ')}"
            )
    elif sources:
        for s in sources[:20]:
            lines.append(f"- `{s.source_trust_tier.value}` — [{s.title or s.url}]({s.url})")
    else:
        lines.append("- No external sources collected yet.")

    return "\n".join(lines).rstrip() + "\n"


def render_comparison_report(
    items: list[tuple[ModelRecord, list[ModelArtifact], list[BenchmarkEntry]]],
    profile: HardwareProfile,
) -> str:
    lines = [
        "# Side-by-Side Model Comparison — Strix Halo 128GB",
        "",
        "| Model | Arch | Total / Active | Best Windows (TG) | Best Linux (TG) | Recommended OS | Dual-Boot? |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model, _arts, entries in items:
        verdict, _ = analyze_model(model, entries, profile)
        tot = f"{model.total_params_b:.1f}B" if model.total_params_b else "?"
        act = f"{model.active_params_b:.1f}B" if model.active_params_b else "?"
        bw = (
            f"{verdict.best_windows.engine.value} ({verdict.best_windows.decode_tok_s_single or '—'} t/s)"
            if verdict.best_windows
            else "—"
        )
        bl = (
            f"{verdict.best_linux.engine.value} ({verdict.best_linux.decode_tok_s_single or '—'} t/s)"
            if verdict.best_linux
            else "—"
        )
        lines.append(
            f"| `{model.hf_repo_id}` | {model.architecture.value} | {tot} / {act} | {bw} | {bl} "
            f"| `{verdict.recommended_os.value}` | {'Yes' if verdict.dual_boot_recommended else 'No'} |"
        )
    return "\n".join(lines) + "\n"


def save_report(reports_dir: Path, model: ModelRecord, markdown: str) -> Path:
    slug = _slugify(model.hf_repo_id)
    out_dir = Path(reports_dir) / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dated_path = out_dir / f"{today}.md"
    latest_path = out_dir / "latest.md"
    dated_path.write_text(markdown, encoding="utf-8")
    latest_path.write_text(markdown, encoding="utf-8")
    return dated_path
