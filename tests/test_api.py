"""FastAPI integration tests for health, models, report, manual ingest, and compare."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from modelinfo.api import create_app
from modelinfo.db import Database
from modelinfo.models import ArtifactType, ModelArchitecture, ModelArtifact, ModelRecord


def _prepare_repo(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    real_root = Path(__file__).resolve().parent.parent
    (cfg_dir / "hardware_profile.yaml").write_text(
        (real_root / "config" / "hardware_profile.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (cfg_dir / "sources.yaml").write_text(
        (real_root / "config" / "sources.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    db = Database(tmp_path / "data" / "modelinfo.db")
    db.initialize()
    m1 = db.upsert_model(
        ModelRecord(
            hf_repo_id="org/Muse-Glimmer-30B",
            display_name="Muse-Glimmer-30B",
            architecture=ModelArchitecture.DENSE,
            total_params_b=30.0,
            active_params_b=30.0,
        )
    )
    db.replace_model_artifacts(
        m1,
        [
            ModelArtifact(
                hf_repo_id="unsloth/Muse-Glimmer-30B-GGUF",
                filename="Muse-Q4_K_M.gguf",
                artifact_type=ArtifactType.WEIGHTS,
                quantization="Q4_K_M",
                quantizer="unsloth",
                format="gguf",
                disk_size_gb=18.2,
                url="https://hf/q4",
            )
        ],
    )
    return tmp_path


def test_api_endpoints(tmp_path: Path) -> None:
    repo = _prepare_repo(tmp_path)
    client = TestClient(create_app(repo_root=repo))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_count"] == 1

    models = client.get("/api/models")
    assert models.status_code == 200
    assert models.json()[0]["hf_repo_id"] == "org/Muse-Glimmer-30B"
    mid = models.json()[0]["id"]

    # Manual Discord ingest via API
    ing = client.post(
        f"/api/models/{mid}/ingest",
        json={
            "text": "Gufo on Linux ROCm Q4_K_M + DFlash 2 gives 70 tok/s decode and 1200 tok/s pp on Strix Halo 128GB.",
            "channel": "strix-halo",
            "author": "tester",
        },
    )
    assert ing.status_code == 200
    assert ing.json()["entries_added"] == 1

    detail = client.get(f"/api/models/{mid}")
    assert detail.status_code == 200
    assert len(detail.json()["benchmarks"]) == 1
    assert detail.json()["verdict"]["best_linux"]["decode_tok_s_single"] == 70.0

    report = client.get(f"/api/models/{mid}/report")
    assert report.status_code == 200
    assert "# Muse-Glimmer-30B" in report.json()["markdown"]
    assert "DFlash" in report.json()["markdown"]

    comp = client.get(f"/api/compare?ids={mid}")
    assert comp.status_code == 200
    assert "Side-by-Side Model Comparison" in comp.json()["markdown"]


def test_api_jobs_listing_and_deduplication(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time

    from modelinfo import api as api_mod
    from modelinfo.pipeline import ResearchResult

    repo = _prepare_repo(tmp_path)
    gate = threading.Event()
    started = threading.Event()
    call_count = 0

    def fake_research(query, cfg, db, refresh=False, write_report=True, progress_cb=None):
        nonlocal call_count
        call_count += 1
        started.set()
        if progress_cb:
            progress_cb("Collecting test sources...")
        gate.wait(timeout=5)
        model = db.get_model_by_repo("org/Muse-Glimmer-30B")
        return ResearchResult(model=model, entries_added=3, sources_fetched=2, queries_executed=1)

    monkeypatch.setattr(api_mod, "research_model", fake_research)
    client = TestClient(create_app(repo_root=repo))

    r1 = client.post("/api/research", json={"query": "org/Muse-Glimmer-30B", "refresh": False})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["status"] == "running"
    assert body1["reused"] is False
    assert started.wait(timeout=2)

    # Second concurrent request for the same query (case-insensitive) reuses the running job.
    r2 = client.post("/api/research", json={"query": "org/muse-glimmer-30b", "refresh": True})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["job_id"] == body1["job_id"]
    assert body2["reused"] is True
    assert call_count == 1

    # GET /api/jobs exposes the running job and its stage.
    jobs = client.get("/api/jobs")
    assert jobs.status_code == 200
    job_list = jobs.json()
    assert len(job_list) == 1
    assert job_list[0]["job_id"] == body1["job_id"]
    assert job_list[0]["status"] == "running"
    assert job_list[0]["stage"] == "Collecting test sources..."

    gate.set()
    for _ in range(50):
        status = client.get(f"/api/jobs/{body1['job_id']}").json()
        if status["status"] == "done":
            break
        time.sleep(0.05)
    assert status["status"] == "done"
    assert status["result"]["entries_added"] == 3
