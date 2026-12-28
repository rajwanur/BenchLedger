"""FastAPI backend serving the local BenchLedger Web Dashboard & Live Rendered Markdown Viewer."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from modelinfo.collectors.manual import ingest_manual_evidence
from modelinfo.config import load_runtime_config
from modelinfo.db import Database
from modelinfo.hf_profiler import HFProfiler
from modelinfo.models import ArtifactType, utc_now
from modelinfo.physics import evaluate_quant_fit
from modelinfo.pipeline import research_model
from modelinfo.reporting.analyzer import analyze_model
from modelinfo.reporting.manifest import build_manifest
from modelinfo.reporting.markdown import (
    deduplicate_quant_artifacts,
    match_best_benchmark_for_quant,
    render_comparison_report,
    render_model_report,
)
from modelinfo.search import build_search_provider


class ResearchRequest(BaseModel):
    query: str
    refresh: bool = False


class IngestRequest(BaseModel):
    text: str
    channel: str = ""
    author: str = ""
    url: str = ""


def create_app(repo_root: Path | None = None) -> FastAPI:
    app = FastAPI(title="BenchLedger API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    jobs: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()

    def _get_ctx():
        cfg = load_runtime_config(repo_root)
        db = Database(cfg.settings.modelinfo_db_path)
        db.initialize()
        return cfg, db

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        cfg, db = _get_ctx()
        models = db.list_models()
        search_health = build_search_provider(cfg.settings).healthcheck()
        total_benches = sum(
            len(db.get_benchmarks_for_model(m.id)) for m, _ in models if m.id is not None
        )
        return {
            "status": "ok",
            "hardware_profile": cfg.hardware.display_name,
            "gpu_target": cfg.hardware.architecture.gpu_target,
            "extractor_mode": cfg.settings.extractor_mode,
            "search": search_health.model_dump(),
            "model_count": len(models),
            "benchmark_count": total_benches,
            "strix_hub_count": len(cfg.sources.strix_hubs),
            "curated_thread_count": len(cfg.sources.curated_threads),
        }

    @app.get("/api/models")
    def api_list_models() -> list[dict[str, Any]]:
        cfg, db = _get_ctx()
        out: list[dict[str, Any]] = []
        for model, artifact_count in db.list_models():
            if model.id is None:
                continue
            benches = db.get_benchmarks_for_model(model.id)
            verdict, _ = analyze_model(model, benches, cfg.hardware)
            out.append(
                {
                    "id": model.id,
                    "hf_repo_id": model.hf_repo_id,
                    "display_name": model.display_name,
                    "architecture": model.architecture.value,
                    "total_params_b": model.total_params_b,
                    "active_params_b": model.active_params_b,
                    "artifact_count": artifact_count,
                    "benchmark_count": len(benches),
                    "recommended_os": verdict.recommended_os.value,
                    "dual_boot_recommended": verdict.dual_boot_recommended,
                    "best_windows_tg": verdict.best_windows.decode_tok_s_single if verdict.best_windows else None,
                    "best_linux_tg": verdict.best_linux.decode_tok_s_single if verdict.best_linux else None,
                    "last_researched_at": model.last_researched_at.isoformat() if model.last_researched_at else None,
                }
            )
        return out

    @app.get("/api/models/{model_id}")
    def api_model_detail(model_id: int) -> dict[str, Any]:
        cfg, db = _get_ctx()
        model = db.get_model_by_id(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found")
        artifacts = db.get_model_artifacts(model_id)
        benchmarks = db.get_benchmarks_for_model(model_id)
        dedup_arts = deduplicate_quant_artifacts(artifacts, model=model)
        verdict, differences = analyze_model(model, benchmarks, cfg.hardware)
        quant_fits = []
        for a in dedup_arts:
            est = evaluate_quant_fit(model, a, cfg.hardware).model_dump()
            matched = match_best_benchmark_for_quant(est["quantization"], verdict.single_node_ram_entries)
            est["best_measured_tg"] = matched.decode_tok_s_single if matched else None
            est["best_measured_pp"] = matched.prefill_tok_s if matched else None
            est["best_measured_engine"] = matched.engine.value if matched else None
            est["best_measured_url"] = matched.source_url if matched else None
            quant_fits.append(est)

        companion_artifacts = [
            a.model_dump()
            for a in artifacts
            if a.artifact_type in (ArtifactType.MMPROJ, ArtifactType.SPEC_DRAFT)
        ]
        # Deduplicate companion artifacts by (repo, filename)
        seen_comp = set()
        dedup_companions = []
        for c in companion_artifacts:
            key = (c["hf_repo_id"], c["filename"])
            if key not in seen_comp:
                seen_comp.add(key)
                dedup_companions.append(c)

        manifests = [m.model_dump() for m in build_manifest(model, artifacts, verdict, cfg.hardware)]

        sources_by_url = {}
        for b in benchmarks:
            if b.source_url and b.source_url not in sources_by_url:
                src = db.get_source_by_url(b.source_url)
                if src:
                    sources_by_url[b.source_url] = src.model_dump()

        return {
            "model": model.model_dump(),
            "artifacts": [a.model_dump() for a in artifacts],
            "companion_artifacts": dedup_companions,
            "quant_fits": quant_fits,
            "benchmarks": [b.model_dump() for b in benchmarks],
            "sources": list(sources_by_url.values()),
            "verdict": verdict.model_dump(),
            "differences": [d.model_dump() for d in differences],
            "manifests": manifests,
        }

    @app.delete("/api/models/{model_id}")
    def api_delete_model(model_id: int) -> dict[str, Any]:
        _, db = _get_ctx()
        deleted = db.delete_model(model_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Model not found")
        return {"deleted": True, "model_id": model_id}

    @app.get("/api/models/{model_id}/report")
    def api_model_report(model_id: int) -> dict[str, Any]:
        cfg, db = _get_ctx()
        model = db.get_model_by_id(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found")
        artifacts = db.get_model_artifacts(model_id)
        benchmarks = db.get_benchmarks_for_model(model_id)
        md = render_model_report(model, artifacts, benchmarks, [], cfg.hardware)
        return {
            "model_id": model_id,
            "hf_repo_id": model.hf_repo_id,
            "markdown": md,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    @app.post("/api/research")
    def api_start_research(req: ResearchRequest) -> dict[str, Any]:
        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        now_iso = datetime.now(timezone.utc).isoformat()
        with jobs_lock:
            for existing in jobs.values():
                if (
                    existing["status"] == "running"
                    and existing["query"].strip().lower() == query.lower()
                ):
                    return {
                        "job_id": existing["job_id"],
                        "status": "running",
                        "stage": existing["stage"],
                        "reused": True,
                    }
            job_id = str(uuid.uuid4())[:8]
            jobs[job_id] = {
                "job_id": job_id,
                "query": query,
                "status": "running",
                "stage": "Queued...",
                "started_at": now_iso,
                "updated_at": now_iso,
                "refresh": req.refresh,
                "error": None,
                "result": None,
            }

        def _update_stage(stage: str) -> None:
            with jobs_lock:
                if job_id in jobs:
                    jobs[job_id]["stage"] = stage
                    jobs[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()

        def _worker() -> None:
            try:
                cfg, db = _get_ctx()
                res = research_model(
                    query,
                    cfg,
                    db,
                    refresh=req.refresh,
                    write_report=True,
                    progress_cb=_update_stage,
                )
                with jobs_lock:
                    jobs[job_id].update(
                        {
                            "status": "done",
                            "stage": "Completed",
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                            "result": {
                                "model_id": res.model.id,
                                "hf_repo_id": res.model.hf_repo_id,
                                "sources_fetched": res.sources_fetched,
                                "entries_added": res.entries_added,
                                "warnings": res.warnings,
                            },
                        }
                    )
            except Exception as exc:
                with jobs_lock:
                    jobs[job_id].update(
                        {
                            "status": "failed",
                            "stage": "Failed",
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                            "error": str(exc),
                        }
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "running", "stage": "Queued...", "reused": False}

    @app.get("/api/jobs")
    def api_list_jobs() -> list[dict[str, Any]]:
        with jobs_lock:
            items = list(jobs.values())
        items.sort(key=lambda j: j.get("started_at") or "", reverse=True)
        return items[:20]

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/models/{model_id}/ingest")
    def api_ingest(model_id: int, req: IngestRequest) -> dict[str, Any]:
        cfg, db = _get_ctx()
        model = db.get_model_by_id(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found")
        try:
            source, entries = ingest_manual_evidence(
                db=db,
                model=model,
                cfg=cfg,
                text=req.text,
                channel=req.channel,
                author=req.author,
                url=req.url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "source": source.model_dump(),
            "entries_added": len(entries),
            "entries": [e.model_dump() for e in entries],
        }

    @app.get("/api/compare")
    def api_compare(ids: str = Query(..., description="Comma-separated model IDs")) -> dict[str, Any]:
        cfg, db = _get_ctx()
        try:
            model_ids = [int(x.strip()) for x in ids.split(",") if x.strip()]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid model IDs") from exc

        items = []
        payload_models = []
        for mid in model_ids:
            model = db.get_model_by_id(mid)
            if model is None:
                continue
            arts = db.get_model_artifacts(mid)
            benches = db.get_benchmarks_for_model(mid)
            verdict, _ = analyze_model(model, benches, cfg.hardware)
            items.append((model, arts, benches))
            payload_models.append(
                {
                    "id": model.id,
                    "hf_repo_id": model.hf_repo_id,
                    "display_name": model.display_name,
                    "architecture": model.architecture.value,
                    "total_params_b": model.total_params_b,
                    "active_params_b": model.active_params_b,
                    "verdict": verdict.model_dump(),
                }
            )
        md = render_comparison_report(items, cfg.hardware)
        return {"models": payload_models, "markdown": md}

    # Serve built Vite frontend if present
    cfg_root = load_runtime_config(repo_root).repo_root
    dist_dir = cfg_root / "frontend" / "dist"
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            target = dist_dir / full_path
            if full_path and target.is_file():
                return FileResponse(target)
            return FileResponse(dist_dir / "index.html")

    return app
