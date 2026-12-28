"""Collectors for curated Strix Halo hubs, wikis, toolboxes, and leaderboards."""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.collectors.webpage import WebPageFetcher, extract_clean_text
from modelinfo.config import StrixHubSource
from modelinfo.models import ModelRecord, SourceType


def parse_html_tables(html: str) -> list[dict[str, str]]:
    """Deterministically extract HTML table rows into lists of {header: value} dicts."""
    soup = BeautifulSoup(html, "html.parser")
    rows_out: list[dict[str, str]] = []

    for table in soup.find_all("table"):
        headers: list[str] = []
        thead = table.find("thead")
        if thead:
            headers = [th.get_text(" ", strip=True) for th in thead.find_all(["th", "td"])]
            tbody = table.find("tbody")
            body_rows = tbody.find_all("tr") if tbody else [
                tr for tr in table.find_all("tr") if tr.find_parent("thead") is None
            ]
        else:
            body_rows = table.find_all("tr")
        for idx, tr in enumerate(body_rows):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if not cells:
                continue
            if idx == 0 and not headers:
                headers = cells
                continue
            if len(cells) == len(headers) and headers:
                row_dict = {h or f"col_{i}": v for i, (h, v) in enumerate(zip(headers, cells))}
            else:
                row_dict = {
                    (headers[i] if i < len(headers) and headers[i] else f"col_{i}"): v
                    for i, v in enumerate(cells)
                }
            if any(v for v in row_dict.values()):
                rows_out.append(row_dict)

    return rows_out


def _row_matches_model(row: dict[str, str], aliases: list[str]) -> bool:
    if not aliases:
        return True
    blob = " ".join(row.values()).lower()
    return any(alias.lower() in blob for alias in aliases if len(alias) >= 3)


class StrixHubsCollector:
    """Fetches Radeon Arena, Strix Halo Wiki, Toolboxes, and Gufo Blog."""

    def __init__(
        self,
        cache: DiskCache,
        client: httpx.Client | None = None,
    ) -> None:
        self.fetcher = WebPageFetcher(cache=cache, client=client)

    def collect(
        self,
        hubs: list[StrixHubSource],
        model: ModelRecord,
        refresh: bool = False,
    ) -> tuple[list[CollectedDocument], list[str]]:
        docs: list[CollectedDocument] = []
        warnings: list[str] = []
        aliases = model.aliases or [model.display_name]

        for hub in hubs:
            try:
                html, cache_path, content_hash = self.fetcher.fetch_html(hub.url, refresh=refresh)
            except httpx.HTTPError as exc:
                warnings.append(f"Strix hub '{hub.name}' failed: {type(exc).__name__}")
                continue

            title, text = extract_clean_text(html, url=hub.url)
            all_tables = parse_html_tables(html)
            matching_rows = [r for r in all_tables if _row_matches_model(r, aliases)]
            lower_text = text.lower()
            text_matches = any(a.lower() in lower_text for a in aliases if len(a) >= 3)

            docs.append(
                CollectedDocument(
                    url=hub.url,
                    source_type=SourceType.STRIX_HUB,
                    source_trust_tier=hub.trust_tier,
                    title=title or hub.name,
                    text=text,
                    tables=matching_rows if matching_rows else all_tables,
                    raw_cache_path=cache_path,
                    content_hash=content_hash,
                    metadata={
                        "hub_name": hub.name,
                        "total_table_rows": len(all_tables),
                        "matching_table_rows": len(matching_rows),
                        "model_mentioned": text_matches or bool(matching_rows),
                    },
                )
            )

        return docs, warnings
