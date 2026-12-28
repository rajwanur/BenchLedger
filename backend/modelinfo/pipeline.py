"""End-to-end research pipeline: profile -> collect -> extract/verify -> analyze -> Markdown report."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from modelinfo.collectors.orchestrator import collect_for_model, persist_documents
from modelinfo.config import RuntimeConfig
from modelinfo.db import Database
from modelinfo.extractor.verifier import deduplicate_entries, extract_from_document, verify_entry
from modelinfo.hf_profiler import HFProfiler
from modelinfo.models import BenchmarkEntry, ModelRecord, ResearchRun, utc_now
from modelinfo.reporting.markdown import render_model_report, save_report
from modelinfo.search import SearchProvider


class ResearchResult(BaseModel):
    model: ModelRecord
    entries_added: int = 0
    sources_fetched: int = 0
    queries_executed: int = 0
    report_path: str | None = None
    markdown: str = ""
    warnings: list[str] = Field(default_factory=list)


def research_model(
    query: str,
    cfg: RuntimeConfig,
    db: Database,
    refresh: bool = False,
    write_report: bool = True,
    search_provider: SearchProvider | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> ResearchResult:
    """Run full research workflow for a model query or HF repo ID."""
    started = utc_now()
    warnings: list[str] = []

    def _report(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    _report("Profiling model on Hugging Face...")
    with HFProfiler(hf_token=cfg.settings.hf_token) as profiler:
        prof = profiler.profile_model(query, quantizers=cfg.sources.hf_quantizers)
    warnings.extend(prof.warnings)

    model = prof.model
    model.last_researched_at = utc_now()
    model_id = db.upsert_model(model)
    model.id = model_id
    db.replace_model_artifacts(model_id, prof.artifacts)

    _report("Collecting sources (hubs, strix-benchmarks, GitHub, search, Reddit)...")
    col_res = collect_for_model(model, cfg, db, refresh=refresh, search_provider=search_provider)
    warnings.extend(col_res.warnings)
    url_to_source_id = persist_documents(db, col_res.documents)

    extracted_all: list[BenchmarkEntry] = []
    structured_urls: set[str] = set()
    for pre in col_res.pre_extracted_entries:
        checked = verify_entry(pre, pre.evidence_quote or "", model, cfg.hardware, require_quote_in_text=False)
        if checked is not None:
            extracted_all.append(checked)
            if checked.source_url:
                structured_urls.add(checked.source_url)

    docs_to_extract = [doc for doc in col_res.documents if doc.url not in structured_urls]
    _report(f"Extracting benchmarks (0/{len(docs_to_extract)} documents)...")
    for idx, doc in enumerate(docs_to_extract, start=1):
        src_id = url_to_source_id.get(doc.url)
        extracted_all.extend(extract_from_document(doc, model, cfg, source_id=src_id))
        _report(f"Extracting benchmarks ({idx}/{len(docs_to_extract)} documents)...")

    deduped = deduplicate_entries(extracted_all)
    existing = db.get_benchmarks_for_model(model_id)
    manual_existing = [e for e in existing if e.source_url and e.source_url.startswith("discord://")]
    merged = deduplicate_entries(manual_existing + deduped)
    existing_manual_keys = {(e.source_url, e.evidence_quote) for e in manual_existing}
    new_auto_entries = [e for e in merged if (e.source_url, e.evidence_quote) not in existing_manual_keys]

    _report("Saving verified entries & rendering report...")
    if db.get_model_by_id(model_id) is None:
        raise LookupError(
            f"Model '{model.hf_repo_id}' was deleted while research was running; results were discarded."
        )

    db.replace_auto_benchmarks(model_id, new_auto_entries)
    new_entries = new_auto_entries

    db.record_research_run(
        ResearchRun(
            model_id=model_id,
            started_at=started,
            completed_at=utc_now(),
            providers_status=col_res.providers_status,
            queries_executed=col_res.queries_executed,
            sources_fetched=len(col_res.documents),
            entries_extracted=len(new_entries),
            warnings=warnings,
        )
    )

    all_benchmarks = db.get_benchmarks_for_model(model_id)
    sources = []
    for doc in col_res.documents:
        s = db.get_source_by_url(doc.url)
        if s:
            sources.append(s)

    markdown = render_model_report(model, prof.artifacts, all_benchmarks, sources, cfg.hardware)
    report_path: str | None = None
    if write_report:
        path = save_report(cfg.settings.modelinfo_reports_dir, model, markdown)
        report_path = str(path)

    return ResearchResult(
        model=model,
        entries_added=len(new_entries),
        sources_fetched=len(col_res.documents),
        queries_executed=col_res.queries_executed,
        report_path=report_path,
        markdown=markdown,
        warnings=warnings,
    )


def refresh_stale_models(
    cfg: RuntimeConfig,
    db: Database,
    stale_days: int = 7,
    refresh_all: bool = False,
) -> list[ResearchResult]:
    """Re-research models whose last_researched_at is older than stale_days."""
    now = utc_now()
    results: list[ResearchResult] = []
    for model, _count in db.list_models():
        is_stale = refresh_all or model.last_researched_at is None or (now - model.last_researched_at).days >= stale_days
        if not is_stale:
            continue
        results.append(research_model(model.hf_repo_id, cfg, db, refresh=True, write_report=True))
    return results
