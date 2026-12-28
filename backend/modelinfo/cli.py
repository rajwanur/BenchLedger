"""Typer + Rich CLI for BenchLedger."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from modelinfo.cache import DiskCache
from modelinfo.collectors.github import GitHubCollector
from modelinfo.collectors.manual import ingest_manual_evidence
from modelinfo.collectors.orchestrator import collect_for_model
from modelinfo.config import load_runtime_config
from modelinfo.db import Database
from modelinfo.hf_profiler import HFProfiler
from modelinfo.models import ArtifactType, FitStatus, StorageRecommendation, utc_now
from modelinfo.physics import evaluate_quant_fit
from modelinfo.pipeline import refresh_stale_models, research_model
from modelinfo.reporting.markdown import (
    deduplicate_quant_artifacts,
    render_comparison_report,
    render_model_report,
    save_report,
)
from modelinfo.search import build_search_provider

app = typer.Typer(
    name="benchledger",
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

    table = Table(title="BenchLedger Configuration Check", show_header=True)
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
    all_quants: bool = typer.Option(False, "--all-quants", help="Include duplicate quantizers and ultra-low (<IQ3) quants."),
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
    if all_quants:
        weight_artifacts = [
            a for a in result.artifacts if a.artifact_type in (ArtifactType.WEIGHTS, ArtifactType.SHARD)
        ]
        weight_artifacts.sort(key=lambda a: (a.disk_size_gb, a.quantization or ""))
    else:
        weight_artifacts = deduplicate_quant_artifacts(result.artifacts, include_ultra_low=False)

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
        console.print("[yellow]No models profiled yet. Run: benchledger profile <hf-repo>[/yellow]")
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


@app.command("health")
def health() -> None:
    """Check live health of SearXNG, Hugging Face, GitHub, SQLite DB, and extractor."""
    import httpx

    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()

    table = Table(title="BenchLedger Adapter Health", show_header=True)
    table.add_column("Adapter", style="cyan")
    table.add_column("Status")
    table.add_column("Detail")

    # Search provider (SearXNG or fallback)
    provider = build_search_provider(cfg.settings)
    sh = provider.healthcheck()
    table.add_row(
        f"Search ({sh.provider})",
        "[green]OK[/green]" if sh.ok else f"[yellow]{sh.status}[/yellow]",
        sh.detail,
    )

    # Hugging Face Hub reachability
    try:
        resp = httpx.get("https://huggingface.co/api/models", params={"limit": 1}, timeout=10.0)
        hf_ok = resp.status_code == 200
        table.add_row("Hugging Face Hub", "[green]OK[/green]" if hf_ok else f"[yellow]HTTP {resp.status_code}[/yellow]", "public API" if not cfg.settings.hf_token else "token set")
    except httpx.HTTPError as exc:
        table.add_row("Hugging Face Hub", "[red]unreachable[/red]", type(exc).__name__)

    # GitHub rate limit
    gh = GitHubCollector(cache=DiskCache(cfg.settings.modelinfo_cache_dir), github_token=cfg.settings.github_token)
    gh_ok, gh_detail = gh.check_rate_limit()
    table.add_row("GitHub API", "[green]OK[/green]" if gh_ok else "[yellow]degraded[/yellow]", gh_detail)

    table.add_row("SQLite DB", "[green]OK[/green]", str(cfg.settings.modelinfo_db_path))
    table.add_row("Tier 2 Extractor", "[green]ready[/green]", cfg.settings.extractor_mode)

    console.print(table)


@app.command("collect")
def collect_cmd(
    query: str = typer.Argument(..., help="Hugging Face repo ID or model search name."),
    refresh: bool = typer.Option(False, "--refresh", help="Bypass local disk cache."),
) -> None:
    """Discover and cache sources across SearXNG, Strix Halo hubs, Reddit, GitHub, and RSS."""
    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()

    model = db.get_model_by_repo(query)
    if model is None:
        with HFProfiler(hf_token=cfg.settings.hf_token) as profiler:
            res = profiler.profile_model(query, quantizers=cfg.sources.hf_quantizers)
        model = res.model
        model.last_researched_at = utc_now()
        model.id = db.upsert_model(model)
        db.replace_model_artifacts(model.id, res.artifacts)

    result = collect_for_model(model, cfg, db, refresh=refresh)

    table = Table(title=f"Collection Summary: {model.display_name}", show_header=True)
    table.add_column("Source Adapter", style="cyan")
    table.add_column("Status / Count")
    for name, status in result.providers_status.items():
        if name == "search":
            s_text = f"{'OK' if status.get('ok') else status.get('status')} — {status.get('detail', '')}"
        else:
            s_text = f"{status.get('docs', 0)} docs ({status.get('warnings', 0)} warnings)"
        table.add_row(name, s_text)
    table.add_row("Total sources cached", str(len(result.documents)))
    table.add_row("Queries executed", str(result.queries_executed))
    console.print(table)
    for warn in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warn}")


@app.command("ingest")
def ingest_cmd(
    query: str = typer.Argument(..., help="Hugging Face repo ID or model search name."),
    file: Path | None = typer.Option(None, "--file", help="Path to a text/markdown file with Discord notes."),
    text: str | None = typer.Option(None, "--text", help="Inline snippet text to ingest."),
    channel: str = typer.Option("", "--channel", help="Optional Discord channel or source label."),
    author: str = typer.Option("", "--author", help="Optional author handle."),
    url: str = typer.Option("", "--url", help="Optional reference URL."),
) -> None:
    """Ingest manual Discord notes or benchmark snippets through the verifier."""
    import sys

    if file is not None:
        raw_text = file.read_text(encoding="utf-8")
    elif text is not None:
        raw_text = text
    elif not sys.stdin.isatty():
        raw_text = sys.stdin.read()
    else:
        console.print("[red]Provide --file, --text, or pipe snippet content via stdin.[/red]")
        raise typer.Exit(code=1)

    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()
    model = db.get_model_by_repo(query)
    if model is None:
        with HFProfiler(hf_token=cfg.settings.hf_token) as profiler:
            res = profiler.profile_model(query, quantizers=cfg.sources.hf_quantizers)
        model = res.model
        model.last_researched_at = utc_now()
        model.id = db.upsert_model(model)
        db.replace_model_artifacts(model.id, res.artifacts)

    source, entries = ingest_manual_evidence(
        db=db,
        model=model,
        cfg=cfg,
        text=raw_text,
        channel=channel,
        author=author,
        url=url,
    )
    console.print(f"[green]Saved manual source:[/green] {source.url} ({len(entries)} verified entries)")
    if entries:
        tbl = Table(title="Extracted & Verified Entries", show_header=True)
        tbl.add_column("Engine")
        tbl.add_column("OS / Backend")
        tbl.add_column("Quant")
        tbl.add_column("Spec")
        tbl.add_column("Mode / Nodes")
        tbl.add_column("PP / TG tok/s", justify="right")
        tbl.add_column("Flag")
        tbl.add_column("Conf", justify="right")
        for e in entries:
            pp = f"{e.prefill_tok_s:.0f}" if e.prefill_tok_s is not None else "-"
            tg = f"{e.decode_tok_s_single:.1f}" if e.decode_tok_s_single is not None else "-"
            tbl.add_row(
                e.engine.value,
                f"{e.os.value} / {e.backend.value}",
                e.quantization or "unknown",
                e.spec_decoding_method.value,
                f"{e.memory_mode.value} ({e.node_count}n)",
                f"{pp} / {tg}",
                e.physics_flag.value,
                f"{e.confidence_score:.2f}",
            )
        console.print(tbl)


@app.command("research")
def research_cmd(
    query: str = typer.Argument(..., help="Hugging Face repo ID or model search name."),
    refresh: bool = typer.Option(False, "--refresh", help="Bypass local disk cache."),
    no_report: bool = typer.Option(False, "--no-report", help="Skip saving Markdown report file."),
) -> None:
    """Run full end-to-end research pipeline and generate a Markdown report."""
    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()
    res = research_model(query, cfg, db, refresh=refresh, write_report=not no_report)
    console.print(
        Panel(
            f"[bold]Model:[/bold] {res.model.hf_repo_id}\n"
            f"[bold]Sources fetched:[/bold] {res.sources_fetched}  |  "
            f"[bold]Queries executed:[/bold] {res.queries_executed}  |  "
            f"[bold]New verified entries:[/bold] {res.entries_added}\n"
            f"[bold]Report:[/bold] {res.report_path or '(not saved)'}",
            title="Research Complete",
            border_style="green",
        )
    )
    for warn in res.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warn}")


@app.command("report")
def report_cmd(
    query: str = typer.Argument(..., help="Hugging Face repo ID saved in SQLite."),
    output: Path | None = typer.Option(None, "--output", help="Write report to a specific path."),
    stdout: bool = typer.Option(False, "--stdout", help="Print raw Markdown to stdout."),
) -> None:
    """Render a consistent Markdown decision report for a profiled/researched model."""
    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()
    model = db.get_model_by_repo(query)
    if model is None or model.id is None:
        console.print(f"[red]Model '{query}' not found in DB. Run: benchledger profile {query}[/red]")
        raise typer.Exit(code=1)

    artifacts = db.get_model_artifacts(model.id)
    benchmarks = db.get_benchmarks_for_model(model.id)
    md = render_model_report(model, artifacts, benchmarks, [], cfg.hardware)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]Saved report to {output}[/green]")
    else:
        saved = save_report(cfg.settings.modelinfo_reports_dir, model, md)
        if not stdout:
            console.print(f"[green]Saved report to {saved}[/green]")

    if stdout:
        print(md)


@app.command("compare")
def compare_cmd(
    model_a: str = typer.Argument(..., help="First HF repo ID saved in SQLite."),
    model_b: str = typer.Argument(..., help="Second HF repo ID saved in SQLite."),
    output: Path | None = typer.Option(None, "--output", help="Optional Markdown output path."),
) -> None:
    """Render a side-by-side comparison Markdown table for two saved models."""
    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()

    items = []
    for repo in (model_a, model_b):
        model = db.get_model_by_repo(repo)
        if model is None or model.id is None:
            console.print(f"[red]Model '{repo}' not found in DB.[/red]")
            raise typer.Exit(code=1)
        items.append((model, db.get_model_artifacts(model.id), db.get_benchmarks_for_model(model.id)))

    md = render_comparison_report(items, cfg.hardware)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]Saved comparison to {output}[/green]")
    else:
        print(md)


@app.command("refresh")
def refresh_cmd(
    stale_days: int = typer.Option(7, "--stale-days", help="Refresh models older than this many days."),
    refresh_all: bool = typer.Option(False, "--all", help="Refresh every tracked model regardless of age."),
) -> None:
    """Re-research stale tracked models to pick up new engine builds, DFlash releases, and threads."""
    cfg = load_runtime_config()
    db = Database(cfg.settings.modelinfo_db_path)
    db.initialize()
    results = refresh_stale_models(cfg, db, stale_days=stale_days, refresh_all=refresh_all)
    if not results:
        console.print("[green]All tracked models are fresh.[/green]")
        return
    for res in results:
        console.print(
            f"[green]Refreshed[/green] {res.model.hf_repo_id}: "
            f"{res.sources_fetched} sources, {res.entries_added} new entries"
        )


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address for local Web Dashboard."),
    port: int = typer.Option(8000, "--port", help="Port for local Web Dashboard."),
    reload: bool = typer.Option(False, "--reload/--no-reload", help="Auto-reload backend on file changes."),
    debug: bool = typer.Option(False, "--debug/--no-debug", help="Enable verbose debug logging."),
) -> None:
    """Start the local FastAPI server + React Web Dashboard (with live rendered Markdown viewer)."""
    import uvicorn

    from modelinfo.config import find_repo_root

    log_level = "debug" if debug else "info"
    console.print(
        f"[green]Starting BenchLedger dashboard on http://{host}:{port}[/green]"
        + (" [yellow](reload enabled)[/yellow]" if reload else "")
        + (" [cyan](debug logging)[/cyan]" if debug else "")
    )
    if reload:
        uvicorn.run(
            "modelinfo.api:create_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
            reload_dirs=[str(find_repo_root() / "backend")],
            log_level=log_level,
        )
    else:
        from modelinfo.api import create_app

        uvicorn.run(create_app(), host=host, port=port, log_level=log_level)


if __name__ == "__main__":
    app()
