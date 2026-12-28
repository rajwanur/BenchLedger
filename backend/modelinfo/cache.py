"""URL/key-hashed local disk cache for fetched web, API, and thread payloads."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def hash_content(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class CachedDocument(BaseModel):
    key: str
    url: str
    fetched_at: datetime = Field(default_factory=_utc_now)
    content_hash: str
    content_type: str = "text/plain"
    body: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    path: str = ""


class DiskCache:
    """Stores raw fetched payloads as JSON files keyed by SHA-256 prefix."""

    def __init__(self, cache_dir: Path, default_ttl_hours: float = 24.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.default_ttl_hours = default_ttl_hours

    def _path_for_key(self, key: str) -> Path:
        digest = hash_key(key)
        return self.cache_dir / digest[:2] / f"{digest}.json"

    def get(self, key: str, ttl_hours: float | None = None) -> CachedDocument | None:
        path = self._path_for_key(key)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            doc = CachedDocument.model_validate(raw)
        except (OSError, ValueError):
            return None

        ttl = self.default_ttl_hours if ttl_hours is None else ttl_hours
        if ttl >= 0:
            age = _utc_now() - doc.fetched_at
            if age > timedelta(hours=ttl):
                return None
        return doc

    def set(
        self,
        key: str,
        url: str,
        body: str,
        content_type: str = "text/plain",
        metadata: dict[str, Any] | None = None,
    ) -> CachedDocument:
        path = self._path_for_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = CachedDocument(
            key=key,
            url=url,
            fetched_at=_utc_now(),
            content_hash=hash_content(body),
            content_type=content_type,
            body=body,
            metadata=metadata or {},
            path=str(path),
        )
        path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        return doc
