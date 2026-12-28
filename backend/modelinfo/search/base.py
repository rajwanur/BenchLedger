"""Base protocols and models for pluggable web search backends."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class SearchHit(BaseModel):
    title: str = ""
    url: str
    snippet: str = ""
    engine: str = ""
    published_at: str | None = None


class SearchHealth(BaseModel):
    provider: str
    ok: bool
    status: str
    detail: str = ""


@runtime_checkable
class SearchProvider(Protocol):
    def healthcheck(self) -> SearchHealth: ...

    def search(
        self,
        query: str,
        limit: int = 10,
        time_range: str | None = None,
    ) -> list[SearchHit]: ...
