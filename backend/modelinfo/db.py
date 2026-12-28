"""SQLite + FTS5 knowledge base for BenchLedger."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from modelinfo.models import (
    ArtifactType,
    BackendType,
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelArchitecture,
    ModelArtifact,
    ModelRecord,
    OSType,
    PhysicsFlag,
    RecordKind,
    ResearchRun,
    SourceRecord,
    SourceTrustTier,
    SourceType,
    SpecDecodingMethod,
    utc_now,
)

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hf_repo_id TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    architecture TEXT NOT NULL DEFAULT 'unknown',
    total_params_b REAL,
    active_params_b REAL,
    num_hidden_layers INTEGER,
    num_key_value_heads INTEGER,
    head_dim INTEGER,
    hidden_size INTEGER,
    native_context_len INTEGER,
    modality TEXT NOT NULL DEFAULT 'text',
    release_date TEXT,
    license TEXT,
    last_researched_at TEXT
);

CREATE TABLE IF NOT EXISTS model_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    hf_repo_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    filenames_json TEXT NOT NULL DEFAULT '[]',
    artifact_type TEXT NOT NULL,
    quantization TEXT,
    quantizer TEXT,
    format TEXT NOT NULL,
    disk_size_gb REAL NOT NULL,
    shard_count INTEGER NOT NULL DEFAULT 1,
    sha256 TEXT,
    url TEXT NOT NULL,
    UNIQUE(model_id, hf_repo_id, filename)
);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL,
    source_trust_tier TEXT NOT NULL,
    title TEXT,
    author TEXT,
    published_at TEXT,
    fetched_at TEXT NOT NULL,
    raw_cache_path TEXT,
    content_hash TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER REFERENCES models(id) ON DELETE CASCADE,
    hardware_name TEXT,
    hardware_match TEXT NOT NULL,
    node_count INTEGER NOT NULL DEFAULT 1,
    ram_gb REAL,
    uma_vram_gb REAL,
    memory_mode TEXT NOT NULL,
    storage_note TEXT,
    os TEXT NOT NULL,
    os_detail TEXT,
    driver_rocm_vulkan_version TEXT,
    engine TEXT NOT NULL,
    backend TEXT NOT NULL,
    engine_version TEXT,
    quantization TEXT,
    quant_source TEXT,
    kv_cache_quant TEXT,
    flash_attention INTEGER,
    context_length INTEGER,
    spec_decoding_method TEXT NOT NULL,
    draft_model_repo TEXT,
    draft_model_file TEXT,
    acceptance_rate REAL,
    concurrency INTEGER,
    prefill_tok_s REAL,
    prefill_prompt_len INTEGER,
    decode_tok_s_single REAL,
    decode_tok_s_total REAL,
    ttft_ms REAL,
    disk_size_gb REAL,
    memory_used_gb REAL,
    record_kind TEXT NOT NULL,
    source_id INTEGER REFERENCES sources(id) ON DELETE SET NULL,
    source_url TEXT,
    source_trust_tier TEXT NOT NULL,
    published_at TEXT,
    evidence_quote TEXT,
    cli_or_config_snippet TEXT,
    confidence_score REAL NOT NULL,
    physics_flag TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    providers_status_json TEXT NOT NULL DEFAULT '{}',
    queries_executed INTEGER NOT NULL DEFAULT 0,
    sources_fetched INTEGER NOT NULL DEFAULT 0,
    entries_extracted INTEGER NOT NULL DEFAULT 0,
    warnings_json TEXT NOT NULL DEFAULT '[]'
);

CREATE VIRTUAL TABLE IF NOT EXISTS sources_fts USING fts5(
    source_id UNINDEXED,
    title,
    excerpt
);
"""


def _dt_to_iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _iso_to_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _row_to_model(row: sqlite3.Row) -> ModelRecord:
    return ModelRecord(
        id=row["id"],
        hf_repo_id=row["hf_repo_id"],
        display_name=row["display_name"],
        aliases=json.loads(row["aliases_json"]),
        architecture=ModelArchitecture(row["architecture"]),
        total_params_b=row["total_params_b"],
        active_params_b=row["active_params_b"],
        num_hidden_layers=row["num_hidden_layers"],
        num_key_value_heads=row["num_key_value_heads"],
        head_dim=row["head_dim"],
        hidden_size=row["hidden_size"],
        native_context_len=row["native_context_len"],
        modality=row["modality"],
        release_date=row["release_date"],
        license=row["license"],
        last_researched_at=_iso_to_dt(row["last_researched_at"]),
    )


def _row_to_artifact(row: sqlite3.Row) -> ModelArtifact:
    return ModelArtifact(
        id=row["id"],
        model_id=row["model_id"],
        hf_repo_id=row["hf_repo_id"],
        filename=row["filename"],
        filenames=json.loads(row["filenames_json"]),
        artifact_type=ArtifactType(row["artifact_type"]),
        quantization=row["quantization"],
        quantizer=row["quantizer"],
        format=row["format"],
        disk_size_gb=row["disk_size_gb"],
        shard_count=row["shard_count"],
        sha256=row["sha256"],
        url=row["url"],
    )


def _row_to_source(row: sqlite3.Row) -> SourceRecord:
    return SourceRecord(
        id=row["id"],
        url=row["url"],
        source_type=SourceType(row["source_type"]),
        source_trust_tier=SourceTrustTier(row["source_trust_tier"]),
        title=row["title"],
        author=row["author"],
        published_at=row["published_at"],
        fetched_at=_iso_to_dt(row["fetched_at"]) or utc_now(),
        raw_cache_path=row["raw_cache_path"],
        content_hash=row["content_hash"],
    )


def _row_to_benchmark(row: sqlite3.Row) -> BenchmarkEntry:
    flash_raw = row["flash_attention"]
    flash_val = None if flash_raw is None else bool(flash_raw)
    return BenchmarkEntry(
        id=row["id"],
        model_id=row["model_id"],
        hardware_name=row["hardware_name"],
        hardware_match=HardwareMatch(row["hardware_match"]),
        node_count=row["node_count"],
        ram_gb=row["ram_gb"],
        uma_vram_gb=row["uma_vram_gb"],
        memory_mode=MemoryMode(row["memory_mode"]),
        storage_note=row["storage_note"],
        os=OSType(row["os"]),
        os_detail=row["os_detail"],
        driver_rocm_vulkan_version=row["driver_rocm_vulkan_version"],
        engine=EngineName(row["engine"]),
        backend=BackendType(row["backend"]),
        engine_version=row["engine_version"],
        quantization=row["quantization"],
        quant_source=row["quant_source"],
        kv_cache_quant=row["kv_cache_quant"],
        flash_attention=flash_val,
        context_length=row["context_length"],
        spec_decoding_method=SpecDecodingMethod(row["spec_decoding_method"]),
        draft_model_repo=row["draft_model_repo"],
        draft_model_file=row["draft_model_file"],
        acceptance_rate=row["acceptance_rate"],
        concurrency=row["concurrency"],
        prefill_tok_s=row["prefill_tok_s"],
        prefill_prompt_len=row["prefill_prompt_len"],
        decode_tok_s_single=row["decode_tok_s_single"],
        decode_tok_s_total=row["decode_tok_s_total"],
        ttft_ms=row["ttft_ms"],
        disk_size_gb=row["disk_size_gb"],
        memory_used_gb=row["memory_used_gb"],
        record_kind=RecordKind(row["record_kind"]),
        source_id=row["source_id"],
        source_url=row["source_url"],
        source_trust_tier=SourceTrustTier(row["source_trust_tier"]),
        published_at=row["published_at"],
        evidence_quote=row["evidence_quote"],
        cli_or_config_snippet=row["cli_or_config_snippet"],
        confidence_score=row["confidence_score"],
        physics_flag=PhysicsFlag(row["physics_flag"]),
    )


class Database:
    """Thin parameterized SQLite repository layer with FTS5 support."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            existing = conn.execute(
                "SELECT version FROM schema_migrations WHERE version = ?",
                (SCHEMA_VERSION,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, utc_now().isoformat()),
                )

    def upsert_model(self, model: ModelRecord) -> int:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    hf_repo_id, display_name, aliases_json, architecture,
                    total_params_b, active_params_b, num_hidden_layers,
                    num_key_value_heads, head_dim, hidden_size,
                    native_context_len, modality, release_date, license,
                    last_researched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(hf_repo_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    aliases_json = excluded.aliases_json,
                    architecture = excluded.architecture,
                    total_params_b = excluded.total_params_b,
                    active_params_b = excluded.active_params_b,
                    num_hidden_layers = excluded.num_hidden_layers,
                    num_key_value_heads = excluded.num_key_value_heads,
                    head_dim = excluded.head_dim,
                    hidden_size = excluded.hidden_size,
                    native_context_len = excluded.native_context_len,
                    modality = excluded.modality,
                    release_date = excluded.release_date,
                    license = excluded.license,
                    last_researched_at = excluded.last_researched_at
                """,
                (
                    model.hf_repo_id,
                    model.display_name,
                    json.dumps(model.aliases),
                    model.architecture.value,
                    model.total_params_b,
                    model.active_params_b,
                    model.num_hidden_layers,
                    model.num_key_value_heads,
                    model.head_dim,
                    model.hidden_size,
                    model.native_context_len,
                    model.modality,
                    model.release_date,
                    model.license,
                    _dt_to_iso(model.last_researched_at),
                ),
            )
            row = conn.execute(
                "SELECT id FROM models WHERE hf_repo_id = ?",
                (model.hf_repo_id,),
            ).fetchone()
            return int(row["id"])

    def get_model_by_repo(self, hf_repo_id: str) -> ModelRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE hf_repo_id = ?",
                (hf_repo_id,),
            ).fetchone()
            return _row_to_model(row) if row else None

    def get_model_by_id(self, model_id: int) -> ModelRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE id = ?",
                (model_id,),
            ).fetchone()
            return _row_to_model(row) if row else None

    def list_models(self) -> list[tuple[ModelRecord, int]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*, COUNT(a.id) AS artifact_count
                FROM models m
                LEFT JOIN model_artifacts a ON a.model_id = m.id
                GROUP BY m.id
                ORDER BY COALESCE(m.last_researched_at, '') DESC, m.hf_repo_id ASC
                """
            ).fetchall()
            return [(_row_to_model(row), int(row["artifact_count"])) for row in rows]

    def replace_model_artifacts(self, model_id: int, artifacts: list[ModelArtifact]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM model_artifacts WHERE model_id = ?", (model_id,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO model_artifacts (
                    model_id, hf_repo_id, filename, filenames_json,
                    artifact_type, quantization, quantizer, format,
                    disk_size_gb, shard_count, sha256, url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        model_id,
                        a.hf_repo_id,
                        a.filename,
                        json.dumps(a.filenames),
                        a.artifact_type.value,
                        a.quantization,
                        a.quantizer,
                        a.format,
                        a.disk_size_gb,
                        a.shard_count,
                        a.sha256,
                        a.url,
                    )
                    for a in artifacts
                ],
            )

    def get_model_artifacts(self, model_id: int) -> list[ModelArtifact]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM model_artifacts
                WHERE model_id = ?
                ORDER BY artifact_type ASC, disk_size_gb ASC, filename ASC
                """,
                (model_id,),
            ).fetchall()
            return [_row_to_artifact(row) for row in rows]

    def upsert_source(self, source: SourceRecord, excerpt: str = "") -> int:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sources (
                    url, source_type, source_trust_tier, title, author,
                    published_at, fetched_at, raw_cache_path, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    source_type = excluded.source_type,
                    source_trust_tier = excluded.source_trust_tier,
                    title = excluded.title,
                    author = excluded.author,
                    published_at = excluded.published_at,
                    fetched_at = excluded.fetched_at,
                    raw_cache_path = excluded.raw_cache_path,
                    content_hash = excluded.content_hash
                """,
                (
                    source.url,
                    source.source_type.value,
                    source.source_trust_tier.value,
                    source.title,
                    source.author,
                    source.published_at,
                    source.fetched_at.isoformat(),
                    source.raw_cache_path,
                    source.content_hash,
                ),
            )
            row = conn.execute(
                "SELECT id FROM sources WHERE url = ?",
                (source.url,),
            ).fetchone()
            source_id = int(row["id"])
            if source.title or excerpt:
                conn.execute(
                    "DELETE FROM sources_fts WHERE source_id = ?",
                    (str(source_id),),
                )
                conn.execute(
                    "INSERT INTO sources_fts (source_id, title, excerpt) VALUES (?, ?, ?)",
                    (str(source_id), source.title or "", excerpt),
                )
            return source_id

    def get_source_by_url(self, url: str) -> SourceRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sources WHERE url = ?",
                (url,),
            ).fetchone()
            return _row_to_source(row) if row else None

    def search_sources_fts(self, query: str, limit: int = 20) -> list[SourceRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*
                FROM sources_fts f
                JOIN sources s ON s.id = CAST(f.source_id AS INTEGER)
                WHERE sources_fts MATCH ?
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
            return [_row_to_source(row) for row in rows]

    @staticmethod
    def _insert_benchmark_row(
        conn: sqlite3.Connection,
        entry: BenchmarkEntry,
        model_id: int | None = None,
    ) -> int:
        flash_val = None if entry.flash_attention is None else int(entry.flash_attention)
        target_model_id = model_id if model_id is not None else entry.model_id
        cursor = conn.execute(
            """
            INSERT INTO benchmark_entries (
                model_id, hardware_name, hardware_match, node_count,
                ram_gb, uma_vram_gb, memory_mode, storage_note,
                os, os_detail, driver_rocm_vulkan_version,
                engine, backend, engine_version, quantization,
                quant_source, kv_cache_quant, flash_attention,
                context_length, spec_decoding_method, draft_model_repo,
                draft_model_file, acceptance_rate, concurrency,
                prefill_tok_s, prefill_prompt_len, decode_tok_s_single,
                decode_tok_s_total, ttft_ms, disk_size_gb, memory_used_gb,
                record_kind, source_id, source_url, source_trust_tier,
                published_at, evidence_quote, cli_or_config_snippet,
                confidence_score, physics_flag
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                target_model_id,
                entry.hardware_name,
                entry.hardware_match.value,
                entry.node_count,
                entry.ram_gb,
                entry.uma_vram_gb,
                entry.memory_mode.value,
                entry.storage_note,
                entry.os.value,
                entry.os_detail,
                entry.driver_rocm_vulkan_version,
                entry.engine.value,
                entry.backend.value,
                entry.engine_version,
                entry.quantization,
                entry.quant_source,
                entry.kv_cache_quant,
                flash_val,
                entry.context_length,
                entry.spec_decoding_method.value,
                entry.draft_model_repo,
                entry.draft_model_file,
                entry.acceptance_rate,
                entry.concurrency,
                entry.prefill_tok_s,
                entry.prefill_prompt_len,
                entry.decode_tok_s_single,
                entry.decode_tok_s_total,
                entry.ttft_ms,
                entry.disk_size_gb,
                entry.memory_used_gb,
                entry.record_kind.value,
                entry.source_id,
                entry.source_url,
                entry.source_trust_tier.value,
                entry.published_at,
                entry.evidence_quote,
                entry.cli_or_config_snippet,
                entry.confidence_score,
                entry.physics_flag.value,
            ),
        )
        return int(cursor.lastrowid)

    def insert_benchmark_entry(self, entry: BenchmarkEntry) -> int:
        with self._connect() as conn:
            return self._insert_benchmark_row(conn, entry)

    def delete_model(self, model_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
            return cur.rowcount > 0

    def replace_auto_benchmarks(self, model_id: int, entries: list[BenchmarkEntry]) -> None:
        """Atomically replace non-manual benchmark rows for a model while preserving discord:// manual notes."""
        with self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM models WHERE id = ?", (model_id,)).fetchone()
            if exists is None:
                raise LookupError(f"Model id {model_id} no longer exists (it may have been deleted while research was running).")
            conn.execute(
                "DELETE FROM benchmark_entries WHERE model_id = ? AND (source_url IS NULL OR source_url NOT LIKE 'discord://%')",
                (model_id,),
            )
            for entry in entries:
                self._insert_benchmark_row(conn, entry, model_id=model_id)

    def get_benchmarks_for_model(self, model_id: int) -> list[BenchmarkEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM benchmark_entries
                WHERE model_id = ?
                ORDER BY confidence_score DESC, id ASC
                """,
                (model_id,),
            ).fetchall()
            return [_row_to_benchmark(row) for row in rows]

    def record_research_run(self, run: ResearchRun) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO research_runs (
                    model_id, started_at, completed_at, providers_status_json,
                    queries_executed, sources_fetched, entries_extracted,
                    warnings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.model_id,
                    run.started_at.isoformat(),
                    _dt_to_iso(run.completed_at),
                    json.dumps(run.providers_status),
                    run.queries_executed,
                    run.sources_fetched,
                    run.entries_extracted,
                    json.dumps(run.warnings),
                ),
            )
            return int(cursor.lastrowid)
