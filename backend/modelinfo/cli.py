"""Typer + Rich CLI for Modelinfo (Phase 1)."""

from __future__ import annotations

from urllib.parse import urlparse

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from modelinfo.config import load_runtime_config
from modelinfo.db import Database
from modelinfo.hf_profiler import HFProfiler
from modelinfo.models import ArtifactType, FitStatus, StorageRecommendation, utc_now
from modelinfo.physics import evaluate_quant_fit

app = typer.Typer(
    name="modelinfo",
    help="Local-first LLM research & benchmark aggregator for AMD Strix Halo 128GB.",
    no_args_is_help=True,
)
console = Console()


def _format_fit(status: FitStatus) -> str:
    return {
        FitStatus.FITS_COMFORTABLY: "[green]Fits[/green]",
        FitStatus.TIGHT_REDUCE_CTX_OR_KV: "[yellow]Tight[/yellow]",
        FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT: "[red]Exceeds[/red]",
        FitStatus.REQUIRES_SSD_STREAMING: "[magenta]SSD Stream[/magenta]",
    }[status]


def _format_storage(rec: StorageRecommendation) -> str:
    return {
        StorageRecommendation.NAS_OK: "[green]NAS OK[/green]",
        StorageRecommendation.LOCAL_SSD_RECOMMENDED: "[yellow]Local SSD Rec.[/yellow]",
        StorageRecommendation.LOCAL_NVME_REQUIRED: "[magenta]Local NVMe Req.[/magenta]",
    }[rec]


def _describe_search_url(url: str) -> str:
    if not url:
        return "[yellow]not set[/yellow]"
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host.startswith(("192.168.", "10.", "172.")):
        return f"configured (private LAN, {parsed.scheme})"
    if host in ("localhost", "127.0.0.1"):
        return f"configured (localhost:{parsed.port or ''})"
    return "configured"


@app.command("config-check")
def config_check() -> None:
    """Validate configuration files, environment settings, and initialize SQLite DB."""
    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()

    table = Table(title="Modelinfo Configuration Check", show_header=True)
    table.add_column("Setting", style="cyan")
    table.add_column("Value")

    table.add_row("Repo root", str(cfg.repo_root))
    table.add_row("Hardware profile", cfg.hardware.display_name)
    table.add_row(
        "Bandwidth range",
        f"{cfg.hardware.architecture.est_bandwidth_gb_s_low:.0f}–"
        f"{cfg.hardware.architecture.est_bandwidth_gb_s_high:.0f} GB/s "
        f"(typ. {cfg.hardware.architecture.est_bandwidth_gb_s_typical:.0f})",
    )
    table.add_row("Default OS priority", f"{cfg.hardware.os_preferences.primary.value} (secondary: {cfg.hardware.os_preferences.secondary.value})")
    table.add_row("Search backend (SearXNG)", _describe_search_url(cfg.settings.search_base_url))
    table.add_row("Extractor mode (Tier 2)", cfg.settings.extractor_mode)
    table.add_row("HF token", "set" if cfg.settings.hf_token else "not set (public API)")
    table.add_row("GitHub token", "set" if cfg.settings.github_token else "not set (public API)")
    table.add_row("Strix Halo hubs", str(len(cfg.sources.strix_hubs)))
    table.add_row("Curated threads", str(len(cfg.sources.curated_threads)))
    table.add_row(
        "GitHub repos",
        f"{len(cfg.sources.github_repos.strix_halo_specialized)} specialized + "
        f"{len(cfg.sources.github_repos.general_engines)} general",
    )
    table.add_row("SQLite DB", f"{cfg.settings.modelinfo_db_path} (initialized)")

    console.print(table)


@app.command("profile")
def profile(
    query: str = typer.Argument(..., help="Hugging Face repo ID or model search name."),
    save: bool = typer.Option(True, "--save/--no-save", help="Save profile & artifacts to SQLite."),
    kv_quant: str = typer.Option("q8_0", "--kv-quant", help="KV cache quant for fit estimate (f16, q8_0, q4_0)."),
    max_quants: int = typer.Option(12, "--max-quants", help="Maximum quant rows to display."),
) -> None:
    """Profile a model from Hugging Face and estimate Strix Halo 128GB fit & storage."""
    cfg = load_runtime_config()
    with HFProfiler(hf_token=cfg.settings.hf_token) as profiler:
        result = profiler.profile_model(query, quantizers=cfg.sources.hf_quantizers)

    model = result.model
    model.last_researched_at = utc_now()

    if save:
        db = Database(cfg.settings.modelinfo_db_path)
        db.initialize()
        model_id = db.upsert_model(model)
        model.id = model_id
        db.replace_model_artifacts(model_id, result.artifacts)

    # Panel 1: Model identity & architecture
    params_str = f"{model.total_params_b:.2f}B" if model.total_params_b else "unknown"
    active_str = f"{model.active_params_b:.2f}B" if model.active_params_b else "unknown"
    ctx_str = f"{model.native_context_len:,}" if model.native_context_len else "unknown"
    identity_text = (
        f"[bold]Repo:[/bold] {model.hf_repo_id}\n"
        f"[bold]Architecture:[/bold] {model.architecture.value}  |  "
        f"[bold]Total Params:[/bold] {params_str}  |  "
        f"[bold]Active Params:[/bold] {active_str}\n"
        f"[bold]Native Context:[/bold] {ctx_str}  |  "
        f"[bold]Modality:[/bold] {model.modality}  |  "
        f"[bold]License:[/bold] {model.license or 'unknown'}  |  "
        f"[bold]Release:[/bold] {model.release_date or 'unknown'}\n"
        f"[bold]Aliases:[/bold] {', '.join(model.aliases)}"
    )
    console.print(Panel(identity_text, title=f"Model Profile: {model.display_name}", border_style="cyan"))

    # Panel 2: Quantizations, Strix Halo Fit & Storage Placement (Physics Estimate)
    weight_artifacts = [
        a for a in result.artifacts if a.artifact_type in (ArtifactType.WEIGHTS, ArtifactType.SHARD)
    ]
    weight_artifacts.sort(key=lambda a: (a.disk_size_gb, a.quantization or ""))

    fit_table = Table(
        title=f"Quantizations & Strix Halo 128GB Fit (Physics Estimate — Not Measured, KV={kv_quant})",
        show_header=True,
    )
    fit_table.add_column("Quant", style="bold")
    fit_table.add_column("Source / Repo")
    fit_table.add_column("Disk GB", justify="right")
    fit_table.add_column("Shards", justify="right")
    fit_table.add_column("96GB UMA")
    fit_table.add_column("112GB UMA")
    fit_table.add_column("Storage")
    fit_table.add_column("Est. Ceiling tok/s", justify="right")

    for art in weight_artifacts[:max_quants]:
        est = evaluate_quant_fit(model, art, cfg.hardware, kv_quant=kv_quant)
        ceiling_str = (
            f"{est.decode_ceiling_tok_s_low:.1f}–{est.decode_ceiling_tok_s_high:.1f}"
            if est.decode_ceiling_tok_s_low and est.decode_ceiling_tok_s_high
            else "n/a"
        )
        fit_table.add_row(
            est.quantization,
            art.hf_repo_id,
            f"{est.disk_size_gb:.2f}",
            str(art.shard_count),
            _format_fit(est.fit_by_preset.get("balanced_96gb", FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT)),
            _format_fit(est.fit_by_preset.get("max_model_112gb", FitStatus.EXCEEDS_PRESET_USE_112GB_OR_GTT)),
            _format_storage(est.storage_recommendation),
            ceiling_str,
        )

    if weight_artifacts:
        console.print(fit_table)
    else:
        console.print("[yellow]No weight artifacts found.[/yellow]")

    # Panel 3: Companion files (mmproj / speculative draft checkpoints)
    companions = [
        a for a in result.artifacts if a.artifact_type in (ArtifactType.MMPROJ, ArtifactType.SPEC_DRAFT)
    ]
    if companions:
        comp_table = Table(title="Companion Files (mmproj & Speculative Draft Checkpoints)")
        comp_table.add_column("Type", style="magenta")
        comp_table.add_column("Repo")
        comp_table.add_column("Filename")
        comp_table.add_column("Disk GB", justify="right")
        for c in companions:
            comp_table.add_row(c.artifact_type.value, c.hf_repo_id, c.filename, f"{c.disk_size_gb:.2f}")
        console.print(comp_table)

    for warn in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warn}")
    if save:
        console.print(f"[dim]Saved profile to {cfg.settings.modelinfo_db_path}[/dim]")


@app.command("list")
def list_models() -> None:
    """List models saved in the local SQLite knowledge base."""
    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()
    rows = db.list_models()
    if not rows:
        console.print("[yellow]No models profiled yet. Run: modelinfo profile <hf-repo>[/yellow]")
        return

    table = Table(title="Saved Models", show_header=True)
    table.add_column("Repo ID", style="cyan")
    table.add_column("Arch")
    table.add_column("Total / Active", justify="right")
    table.add_column("Artifacts", justify="right")
    table.add_column("Last Profiled")
    for model, count in rows:
        tot = f"{model.total_params_b:.1f}B" if model.total_params_b else "?"
        act = f"{model.active_params_b:.1f}B" if model.active_params_b else "?"
        last = model.last_researched_at.strftime("%Y-%m-%d %H:%M") if model.last_researched_at else "-"
        table.add_row(model.hf_repo_id, model.architecture.value, f"{tot} / {act}", str(count), last)
    console.print(table)


if __name__ == "__main__":
    app()
