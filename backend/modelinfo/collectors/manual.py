"""Manual Evidence Inbox for Discord snippets, markdown notes, and copied benchmark logs."""

from __future__ import annotations

from datetime import datetime, timezone

from modelinfo.cache import DiskCache, hash_content, hash_key
from modelinfo.collectors.base import CollectedDocument
from modelinfo.config import RuntimeConfig
from modelinfo.db import Database
from modelinfo.extractor.verifier import extract_from_document
from modelinfo.models import BenchmarkEntry, ModelRecord, SourceRecord, SourceTrustTier, SourceType


def ingest_manual_evidence(
    db: Database,
    model: ModelRecord,
    cfg: RuntimeConfig,
    text: str,
    channel: str = "",
    author: str = "",
    url: str = "",
    published_at: str | None = None,
) -> tuple[SourceRecord, list[BenchmarkEntry]]:
    """Save a manual Discord/community snippet and extract verified benchmark entries."""
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Manual evidence text cannot be empty.")

    digest = hash_key(cleaned_text)
    source_url = url.strip() or f"discord://manual/{channel or 'inbox'}/{digest}"
    pub = published_at or datetime.now(timezone.utc).date().isoformat()
    title = f"Manual Discord note ({channel or 'inbox'})" if source_url.startswith("discord://") else f"Manual note: {source_url}"

    cache = DiskCache(cfg.settings.modelinfo_cache_dir)
    saved = cache.set(f"manual:{digest}", source_url, cleaned_text, content_type="text/plain", metadata={"channel": channel, "author": author})

    source = SourceRecord(
        url=source_url,
        source_type=SourceType.DISCORD_MANUAL,
        source_trust_tier=SourceTrustTier.COMMUNITY_MEASURED,
        title=title,
        author=author or None,
        published_at=pub,
        raw_cache_path=saved.path,
        content_hash=hash_content(cleaned_text),
    )
    source_id = db.upsert_source(source, excerpt=cleaned_text[:2000])
    source.id = source_id

    doc = CollectedDocument(
        url=source_url,
        source_type=SourceType.DISCORD_MANUAL,
        source_trust_tier=SourceTrustTier.COMMUNITY_MEASURED,
        title=title,
        author=author or None,
        published_at=pub,
        text=cleaned_text,
        raw_cache_path=saved.path,
        content_hash=source.content_hash,
    )

    entries = extract_from_document(doc, model, cfg, source_id=source_id, assume_model_match=True)
    stored: list[BenchmarkEntry] = []
    for entry in entries:
        entry_id = db.insert_benchmark_entry(entry)
        stored.append(entry.model_copy(update={"id": entry_id}))

    return source, stored
