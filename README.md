# Modelinfo — Strix Halo 128GB LLM Research & Benchmark Aggregator

Local-first research, normalization, and reproducibility system for open-weight LLMs targeting **AMD Ryzen AI Max+ 395 ("Strix Halo", `gfx1151`, 128 GB unified memory)** with **Windows (primary) + Linux (dual-boot)**.

Modelinfo strictly owns **research, verification, comparison, and exact download/storage manifests**. You keep downloading models (to your LAN NAS or local Strix Halo NVMe SSD) and installing inference engines separately.

## Quickstart

### 1. Environment Setup (Windows `pwsh` or Linux)
```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e "backend[dev,collectors,web,llm]"
Copy-Item .env.example .env
```
Edit `.env` (gitignored) to set:
- `SEARCH_BASE_URL` — your local Docker **SearXNG** URL (ensure `json` is enabled under `search.formats` in SearXNG's `settings.yml`).
- `EXTRACTOR_MODE` — `heuristic_only` (default, zero-LLM), `cloud_api`, or `local_openai_compat` (set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`).
- Optional tokens for higher API limits: `GITHUB_TOKEN`, `HF_TOKEN`, `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET`.

### 2. CLI Reference
```powershell
.venv\Scripts\modelinfo.exe config-check
.venv\Scripts\modelinfo.exe health
.venv\Scripts\modelinfo.exe profile Qwen/Qwen2.5-32B-Instruct
.venv\Scripts\modelinfo.exe collect Qwen/Qwen2.5-32B-Instruct
.venv\Scripts\modelinfo.exe research Qwen/Qwen2.5-32B-Instruct
.venv\Scripts\modelinfo.exe ingest Qwen/Qwen2.5-32B-Instruct --file notes.txt --channel strix-halo
.venv\Scripts\modelinfo.exe report Qwen/Qwen2.5-32B-Instruct
.venv\Scripts\modelinfo.exe compare org/Model-A org/Model-B
.venv\Scripts\modelinfo.exe refresh --stale-days 7
.venv\Scripts\modelinfo.exe list
```

### 3. Local Web Dashboard (with Live Rendered Markdown Viewer)
Build the frontend bundle once (already built if `frontend/dist/` exists):
```powershell
cd frontend
npm install
npm run build
cd ..
```
Start the unified FastAPI + React dashboard:
```powershell
.\start.ps1          # Windows
# or: ./start.sh     # Linux
```
Open `http://127.0.0.1:8000` to browse:
- **Interactive View:** Windows vs. Linux verdict, *"Why Numbers Differ"* callouts, filterable benchmark matrix (OS, engine, spec decoding, memory mode, node count), quant memory/storage fit (`NAS OK`, `Local SSD Rec.`, `Local NVMe Req.`), and copyable manifests.
- **Rendered Markdown:** Live GFM report viewer with Rendered/Raw toggle, Copy, and `.md` download.
- **Compare Models**, **Manual Discord / Snippet Inbox**, and **Adapter Health**.

## Pre-Configured Strix Halo Ecosystem (`config/sources.yaml`)
- **Hubs & Leaderboards:** `radeon-arena.com/strix/leaderboard`, `strixhalo.wiki`, `strix-halo-toolboxes.com`, `gufo.blog`
- **Curated Verified Thread:** `r/StrixHalo/comments/1ytdr0v` (heavily tested models, speeds & Samsung 9100 Pro NVMe SSD streaming)
- **Subreddits:** `r/StrixHalo`, `r/LocalLLaMA` (plus `r/ROCm`, `r/vLLM`, `r/ollama`, `r/LocalLLM`)
- **Engines & Repos:** `gufo-org/gufo`, `jaedync/crucible-strix-halo`, `hyukudan/strix-halo-engine-lab`, `Niko1221/Strata`, keyword search for `halogen`/`radiance`, plus `llama.cpp`, `ik_llama.cpp`, `vLLM`, `SGLang`, `Lemonade`, `ROCm/TheRock`.

## Running Tests
```powershell
.venv\Scripts\pytest.exe -v
```
All unit and integration tests mock remote HTTP endpoints and run deterministically offline.

See [AGENTS.md](./AGENTS.md) for engineering/data-integrity rules and [PLAN.md](./PLAN.md) for the full architecture.
