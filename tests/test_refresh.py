"""Tests for freshness refresh filtering and orchestration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from modelinfo.config import load_runtime_config
from modelinfo.db import Database
from modelinfo.models import ModelArchitecture, ModelRecord
from modelinfo.pipeline import ResearchResult, refresh_stale_models


def test_refresh_stale_models_respects_stale_days(tmp_path: Path) -> None:
    cfg = load_runtime_config()
    db = Database(tmp_path / "refresh.db")
    db.initialize()

    now = datetime.now(timezone.utc)
    fresh = ModelRecord(
        hf_repo_id="org/Fresh-8B",
        display_name="Fresh-8B",
        architecture=ModelArchitecture.DENSE,
        last_researched_at=now - timedelta(days=1),
    )
    stale = ModelRecord(
        hf_repo_id="org/Stale-30B",
        display_name="Stale-30B",
        architecture=ModelArchitecture.DENSE,
        last_researched_at=now - timedelta(days=14),
    )
    db.upsert_model(fresh)
    db.upsert_model(stale)

    called: list[str] = []

    def _fake_research(query: str, *_args, **_kwargs) -> ResearchResult:
        called.append(query)
        return ResearchResult(model=stale, entries_added=1, sources_fetched=2)

    with patch("modelinfo.pipeline.research_model", side_effect=_fake_research):
        results = refresh_stale_models(cfg, db, stale_days=7, refresh_all=False)
        assert len(results) == 1
        assert called == ["org/Stale-30B"]

        called.clear()
        results_all = refresh_stale_models(cfg, db, stale_days=7, refresh_all=True)
        assert len(results_all) == 2
        assert set(called) == {"org/Fresh-8B", "org/Stale-30B"}
