"""Consistent GFM Markdown report renderer focused on best PP/TG, engine, quant & verified links."""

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
)
from modelinfo.physics import evaluate_quant_fit
from modelinfo.reporting.analyzer import analyze_model
from modelinfo.reporting.manifest import build_manifest

_PREFERRED_QUANTIZERS = ("unsloth", "bartowski", "ggml-org", "lmstudio-community", "mradermacher")
_ULTRA_LOW_PREFIXES = ("IQ1", "IQ2", "Q2_K", "Q1")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-").lower()


def _fit_badge(status: FitStatus) -> str:
    return {
        FitStatus.FITS_COMFORTABLY: "Fits",
        FitStatus.TIGHT_REDUCE_CTX_OR_KV: "Tight",
        FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT: "Exceeds",
        FitStatus.REQUIRES_SSD_STREAMING: "SSD Stream",
    }[status]


def _is_ultra_low(quant: str | None) -> bool:
    if not quant:
        return False
    norm = quant.upper().removeprefix("UD-")
    return norm.startswith(_ULTRA_LOW_PREFIXES)


def deduplicate_quant_artifacts(
    artifacts: list[ModelArtifact],
    include_ultra_low: bool = False,
    model: ModelRecord | None = None,
) -> list[ModelArtifact]:
    """Keep one best representative weight artifact per quantization label (excluding tiny helper files)."""
    weights = [a for a in artifacts if a.artifact_type in (ArtifactType.WEIGHTS, ArtifactType.SHARD)]
    if model and model.total_params_b and model.total_params_b > 0:
        min_weight_gb = max(0.8, model.total_params_b * 0.12)
        weights = [a for a in weights if a.disk_size_gb >= min_weight_gb]

    if not include_ultra_low:
        filtered = [a for a in weights if not _is_ultra_low(a.quantization)]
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


def match_best_benchmark_for_quant(
    quant_label: str,
    strix_entries: list[BenchmarkEntry],
) -> BenchmarkEntry | None:
    """Find the best measured Strix Halo benchmark matching a given quantization label."""
    q_up = quant_label.upper().replace("\\_", "_")
    q_norm = q_up.removeprefix("UD-")
    matches: list[BenchmarkEntry] = []
    for e in strix_entries:
        if not e.quantization:
            continue
        eq = e.quantization.upper().replace("\\_", "_")
        eq_norm = eq.removeprefix("UD-")
        if eq == q_up or eq_norm == q_norm or q_norm in eq or eq_norm in q_up:
            matches.append(e)
    if not matches:
        return None
    return max(matches, key=lambda e: (e.decode_tok_s_single or 0.0, e.prefill_tok_s or 0.0))


def _setup_notes(e: BenchmarkEntry) -> str:
    parts: list[str] = []
    if e.os.value != "unknown":
        parts.append(e.os.value)
    if e.backend.value != "unknown":
        parts.append(e.backend.value)
    if e.spec_decoding_method.value not in ("unknown", "none"):
        parts.append(e.spec_decoding_method.value)
    elif e.spec_decoding_method.value == "none":
        parts.append("vanilla")
    if e.memory_mode.value == "ssd_streaming":
        parts.append("SSD stream")
    if e.node_count > 1:
        parts.append(f"{e.node_count} nodes")
    return " · ".join(parts) if parts else "—"


def _format_bench_table(entries: list[BenchmarkEntry], title: str) -> str:
    lines = [
        f"### {title}",
        "",
        "| Engine | Quant | TG (tok/s) | PP (tok/s) | Setup | Verified Source |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for e in entries:
        tg = (
            f"**{e.decode_tok_s_single:.1f}**"
            if e.decode_tok_s_single is not None
            else (f"{e.decode_tok_s_total:.1f} (N={e.concurrency})" if e.decode_tok_s_total is not None else "—")
        )
        pp = f"{e.prefill_tok_s:,.0f}" if e.prefill_tok_s is not None else "—"
        src_link = f"[source]({e.source_url})" if e.source_url else "—"
        lines.append(
            f"| {e.engine.value} | {e.quantization or '—'} | {tg} | {pp} | {_setup_notes(e)} | {src_link} |"
        )
    return "\n".join(lines)


def _format_verdict_line(label: str, e: BenchmarkEntry | None) -> str:
    if not e:
        return f"- **{label}:** —"
    tg = f"**{e.decode_tok_s_single:.1f} tok/s**" if e.decode_tok_s_single is not None else "—"
    pp = f"{e.prefill_tok_s:,.0f} tok/s" if e.prefill_tok_s is not None else "—"
    src = f" ([source]({e.source_url}))" if e.source_url else ""
    return f"- **{label}:** `{e.engine.value}` · {e.quantization or '—'} — TG {tg}, PP {pp} · {_setup_notes(e)}{src}"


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

    tot_p = f"{model.total_params_b:.2f}B" if model.total_params_b else "?"
    act_p = f"{model.active_params_b:.2f}B" if model.active_params_b else "?"
    ctx_s = f"{model.native_context_len:,}" if model.native_context_len else "?"

    lines: list[str] = [
        f"# {model.display_name} — Strix Halo 128GB Report",
        "",
        f"> **Canonical Repo:** `{model.hf_repo_id}` · **Arch:** `{model.architecture.value}` ({tot_p} total / {act_p} active) · **Context:** {ctx_s} · **Updated:** {gen_date}",
        "",
        "---",
        "",
        "## 1. Best Verified Setups (Strix Halo 128GB)",
        "",
        _format_verdict_line("Fastest Decode (TG)", verdict.best_overall),
        _format_verdict_line("Fastest Prefill (PP)", verdict.best_prefill),
        _format_verdict_line("Best Windows", verdict.best_windows),
        _format_verdict_line("Best Linux", verdict.best_linux),
        "",
        f"**OS Recommendation:** `{verdict.recommended_os.value}` — {verdict.dual_boot_reason}",
        "",
        "## 2. Quantizations & Measured Speeds",
        "",
        f"> Physics ceilings are single-user RAM estimates (KV `{kv_quant}`), shown separately from measured speeds.",
        "",
        "| Quant | Disk GB | 96GB / 112GB Fit | Est. Ceiling | Best Measured (TG / PP · Engine) |",
        "| --- | ---: | --- | ---: | --- |",
    ]

    dedup_arts = deduplicate_quant_artifacts(artifacts, model=model)
    for art in dedup_arts:
        est = evaluate_quant_fit(model, art, profile, kv_quant=kv_quant)
        fit96 = _fit_badge(est.fit_by_preset.get("balanced_96gb", FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT))
        fit112 = _fit_badge(est.fit_by_preset.get("max_model_112gb", FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT))
        ceil = (
            f"{est.decode_ceiling_tok_s_low:.0f}–{est.decode_ceiling_tok_s_high:.0f}"
            if est.decode_ceiling_tok_s_low and est.decode_ceiling_tok_s_high
            else "—"
        )
        matched = match_best_benchmark_for_quant(est.quantization, verdict.single_node_ram_entries)
        if matched:
            mtg = f"{matched.decode_tok_s_single:.1f}" if matched.decode_tok_s_single is not None else "—"
            mpp = f"{matched.prefill_tok_s:,.0f}" if matched.prefill_tok_s is not None else "—"
            link = f" [↗]({matched.source_url})" if matched.source_url else ""
            measured_cell = f"**{mtg}** / {mpp} · {matched.engine.value}{link}"
        else:
            measured_cell = "—"
        lines.append(
            f"| {est.quantization} | {est.disk_size_gb:.2f} | {fit96} / {fit112} | {ceil} | {measured_cell} |"
        )
    if not dedup_arts:
        lines.append("| *(no weight files found)* | — | — | — | — |")

    # Section 3: Verified Benchmark Matrix
    lines.extend(["", "## 3. Measured Strix Halo Benchmarks", ""])
    if verdict.single_node_ram_entries:
        lines.append(_format_bench_table(verdict.single_node_ram_entries, "Single-Node Strix Halo (Primary)"))
    else:
        lines.append("*No single-node Strix Halo speed benchmarks recorded yet.*")

    if verdict.ssd_streaming_entries:
        lines.extend(["", _format_bench_table(verdict.ssd_streaming_entries, "SSD-Streamed Runs (Local NVMe Required)")])
    if verdict.multi_node_entries:
        lines.extend(["", _format_bench_table(verdict.multi_node_entries, "Multi-Node USB4 Runs (Isolated)")])
    if verdict.reference_other_hw_entries:
        lines.extend(["", _format_bench_table(verdict.reference_other_hw_entries[:10], "Other Hardware Reference (Non-Strix-Halo)")])

    # Section 4: Why Numbers Differ
    if diffs:
        lines.extend(["", "## 4. Why Numbers Differ", ""])
        for d in diffs:
            lines.append(f"- **{d.title}:** {d.summary}")

    # Section 5: Quick Download & Launch Manifest
    lines.extend(["", "## 5. Quick Download & Launch Manifest", ""])
    for m in manifests:
        lines.extend([
            f"### {m.recommended_setup_label}",
            f"- `{m.target_os.value}` · `{m.engine.value}` ({m.backend.value}) · Quant `{m.quantization}` · Spec `{m.spec_decoding_method.value}` · **{m.total_disk_gb:.2f} GB**",
        ])
        for a in m.main_files:
            lines.append(f"  - Weights: `{a.hf_repo_id}` / `{a.filename}` ({a.disk_size_gb:.2f} GB)")
        for a in m.draft_files:
            lines.append(f"  - Spec Draft: `{a.hf_repo_id}` / `{a.filename}` ({a.disk_size_gb:.2f} GB)")
        for a in m.mmproj_files:
            lines.append(f"  - Vision `mmproj`: `{a.hf_repo_id}` / `{a.filename}` ({a.disk_size_gb:.2f} GB)")
        lines.extend(["```bash", m.launch_command, "```", ""])

    # Section 6: Verified Evidence Log (concise, top 15 Strix Halo entries first)
    ordered_ev = verdict.single_node_ram_entries + verdict.ssd_streaming_entries + verdict.multi_node_entries
    lines.extend(["## 6. Verified Evidence Quotes", ""])
    if ordered_ev:
        for e in ordered_ev[:15]:
            src_disp = f"[{e.source_url}]({e.source_url})" if e.source_url else "manual"
            lines.append(
                f"- **{e.engine.value} · {e.quantization or '—'}** — {src_disp}  \n"
                f"  > {(e.evidence_quote or '').replace(chr(10), ' ')}"
            )
    elif sources:
        for s in sources[:12]:
            lines.append(f"- [{s.title or s.url}]({s.url})")
    else:
        lines.append("- No verified evidence quotes yet.")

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
