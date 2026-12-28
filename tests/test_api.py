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
