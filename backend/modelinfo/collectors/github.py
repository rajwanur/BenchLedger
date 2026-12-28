"""GitHub REST API collector for Strix Halo specialized & general inference engines."""

from __future__ import annotations

import base64
from typing import Any

import httpx

from modelinfo.cache import DiskCache
from modelinfo.collectors.base import CollectedDocument
from modelinfo.config import GitHubReposConfig
from modelinfo.models import ModelRecord, SourceTrustTier, SourceType

GITHUB_API = "https://api.github.com"


class GitHubCollector:
    """Searches issues/PRs/releases and repo READMEs for model + Strix Halo evidence."""

    def __init__(
        self,
        cache: DiskCache,
        github_token: str = "",
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.cache = cache
        self.headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "modelinfo/0.1",
        }
        if github_token:
            self.headers["Authorization"] = f"Bearer {github_token}"
        self._owns_client = client is None
        self.client = client or httpx.Client(headers=self.headers, timeout=timeout, follow_redirects=True)

    def _get_json(self, url: str, params: dict[str, Any] | None = None, refresh: bool = False) -> tuple[Any | None, str, str]:
        cache_key = f"gh:{url}:{params or ''}"
        if not refresh:
            cached = self.cache.get(cache_key)
            if cached is not None:
                import json

                return json.loads(cached.body), cached.path, cached.content_hash

        resp = self.client.get(url, params=params, headers=self.headers)
        if resp.status_code == 403 and "rate limit" in resp.text.lower():
            raise httpx.HTTPStatusError("GitHub rate limit reached", request=resp.request, response=resp)
        if resp.status_code != 200:
            return None, "", ""
        saved = self.cache.set(cache_key, url, resp.text, content_type="application/json")
        return resp.json(), saved.path, saved.content_hash

    def check_rate_limit(self) -> tuple[bool, str]:
        try:
            resp = self.client.get(f"{GITHUB_API}/rate_limit", headers=self.headers)
            if resp.status_code != 200:
                return False, f"HTTP {resp.status_code}"
            core = (resp.json().get("resources") or {}).get("core") or {}
            rem = core.get("remaining", "?")
            lim = core.get("limit", "?")
            return True, f"{rem}/{lim} core requests remaining"
        except (httpx.HTTPError, ValueError) as exc:
            return False, f"unreachable ({type(exc).__name__})"

    def collect(
        self,
        model: ModelRecord,
        repos_cfg: GitHubReposConfig,
        keyword_engines: list[str],
        refresh: bool = False,
        max_issues_per_query: int = 8,
    ) -> tuple[list[CollectedDocument], list[str], int]:
        docs: list[CollectedDocument] = []
        warnings: list[str] = []
        queries_run = 0
        seen_urls: set[str] = set()
        term = model.display_name
        stem_short = term.split("-")[0]

        # 1. Strix-Halo-specialized repo READMEs (direct raw.githubusercontent.com fallback avoids 0/60 rate limits!)
        for repo in repos_cfg.strix_halo_specialized:
            readme_text: str | None = None
            html_url = f"https://github.com/{repo}/blob/main/README.md"
            c_path = ""
            c_hash = ""
            try:
                readme_data, c_path, c_hash = self._get_json(f"{GITHUB_API}/repos/{repo}/readme", refresh=refresh)
                if isinstance(readme_data, dict) and isinstance(readme_data.get("content"), str):
                    readme_text = base64.b64decode(readme_data["content"]).decode("utf-8", errors="replace")
                    html_url = str(readme_data.get("html_url") or html_url)
            except httpx.HTTPError:
                pass

            if readme_text is None:
                raw_url = f"https://raw.githubusercontent.com/{repo}/HEAD/README.md"
                try:
                    cache_key = f"ghraw:{raw_url}"
                    cached = None if refresh else self.cache.get(cache_key)
                    if cached is not None:
                        readme_text, c_path, c_hash = cached.body, cached.path, cached.content_hash
                    else:
                        r = self.client.get(raw_url)
                        if r.status_code == 200 and r.text:
                            saved = self.cache.set(cache_key, raw_url, r.text, content_type="text/markdown")
                            readme_text, c_path, c_hash = saved.body, saved.path, saved.content_hash
                except httpx.HTTPError as exc:
                    warnings.append(f"GitHub README failed for {repo}: {type(exc).__name__}")

            if readme_text and html_url not in seen_urls:
                seen_urls.add(html_url)
                docs.append(
                    CollectedDocument(
                        url=html_url,
                        source_type=SourceType.GITHUB,
                        source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                        title=f"{repo} README",
                        text=readme_text,
                        raw_cache_path=c_path,
                        content_hash=c_hash,
                        metadata={"repo": repo, "kind": "readme", "model_mentioned": stem_short.lower() in readme_text.lower()},
                    )
                )

            try:
                rel_data, c_path, c_hash = self._get_json(f"{GITHUB_API}/repos/{repo}/releases/latest", refresh=refresh)
                if isinstance(rel_data, dict) and rel_data.get("html_url"):
                    rel_url = str(rel_data["html_url"])
                    body = str(rel_data.get("body") or "")
                    if rel_url not in seen_urls and body:
                        seen_urls.add(rel_url)
                        docs.append(
                            CollectedDocument(
                                url=rel_url,
                                source_type=SourceType.GITHUB,
                                source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                                title=f"{repo} {rel_data.get('tag_name', '')} release",
                                published_at=str(rel_data.get("published_at") or "")[:10] or None,
                                text=body,
                                raw_cache_path=c_path,
                                content_hash=c_hash,
                                metadata={"repo": repo, "kind": "release"},
                            )
                        )
            except httpx.HTTPError as exc:
                warnings.append(f"GitHub release check failed for {repo}: {type(exc).__name__}")

        # 2. Search issues/PRs across tracked repos for model mentions
        all_repos = list(dict.fromkeys(repos_cfg.strix_halo_specialized + repos_cfg.general_engines))
        if all_repos:
            repo_filter = " ".join(f"repo:{r}" for r in all_repos[:6])
            queries_run += 1
            try:
                data, c_path, c_hash = self._get_json(
                    f"{GITHUB_API}/search/issues",
                    params={"q": f'"{term}" ({repo_filter})', "per_page": max_issues_per_query, "sort": "updated"},
                    refresh=refresh,
                )
                for item in (data or {}).get("items") or []:
                    i_url = str(item.get("html_url") or "")
                    if not i_url or i_url in seen_urls:
                        continue
                    seen_urls.add(i_url)
                    title = str(item.get("title") or "")
                    body = str(item.get("body") or "")
                    docs.append(
                        CollectedDocument(
                            url=i_url,
                            source_type=SourceType.GITHUB,
                            source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                            title=title,
                            author=str((item.get("user") or {}).get("login") or "") or None,
                            published_at=str(item.get("updated_at") or "")[:10] or None,
                            text=f"# {title}\n\n{body}",
                            raw_cache_path=c_path,
                            content_hash=c_hash,
                            metadata={"kind": "issue_or_pr"},
                        )
                    )
            except httpx.HTTPError as exc:
                warnings.append(f"GitHub issue search failed: {exc}")

        # 3. Keyword engine repo discovery (e.g. halogen, radiance)
        for kw in keyword_engines:
            queries_run += 1
            try:
                data, c_path, c_hash = self._get_json(
                    f"{GITHUB_API}/search/repositories",
                    params={"q": f'{kw} ("strix halo" OR gfx1151 OR llm)', "per_page": 3, "sort": "stars"},
                    refresh=refresh,
                )
                for item in (data or {}).get("items") or []:
                    r_url = str(item.get("html_url") or "")
                    if not r_url or r_url in seen_urls:
                        continue
                    desc = str(item.get("description") or "")
                    full_name = str(item.get("full_name") or kw)
                    blob = f"{full_name} {desc}".lower()
                    # Skip unrelated libraries (e.g. NeRF "radiance" or PureScript "halogen")
                    if not any(m in blob for m in ("strix", "gfx1151", "llm", "inference", "rocm", "gguf")):
                        continue
                    seen_urls.add(r_url)
                    docs.append(
                        CollectedDocument(
                            url=r_url,
                            source_type=SourceType.GITHUB,
                            source_trust_tier=SourceTrustTier.OFFICIAL_ENGINE,
                            title=f"{full_name} (keyword: {kw})",
                            published_at=str(item.get("pushed_at") or "")[:10] or None,
                            text=f"# {full_name}\n\n{desc}",
                            raw_cache_path=c_path,
                            content_hash=c_hash,
                            metadata={"kind": "keyword_repo", "engine_keyword": kw},
                        )
                    )
            except httpx.HTTPError as exc:
                warnings.append(f"GitHub keyword search '{kw}' failed: {type(exc).__name__}")

        return docs, warnings, queries_run
