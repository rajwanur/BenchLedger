"""Shared CollectedDocument model for all collector adapters."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from modelinfo.models import SourceTrustTier, SourceType


class CollectedDocument(BaseModel):
    url: str
    source_type: SourceType
    source_trust_tier: SourceTrustTier = SourceTrustTier.COMMUNITY_MEASURED
    title: str = ""
    author: str | None = None
    published_at: str | None = None
    text: str = ""
    tables: list[dict[str, str]] = Field(default_factory=list)
    raw_cache_path: str | None = None
    content_hash: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
