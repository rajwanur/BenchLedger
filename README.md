# BenchLedger

**Evidence-backed LLM research, normalization, and benchmark aggregation — built local-first for real hardware.**

BenchLedger gathers scattered open-weight LLM benchmarks from Hugging Face, Strix Halo hubs and leaderboards, GitHub engine repositories, Reddit, RSS feeds, local metasearch (Docker SearXNG), and pasted Discord notes. Every measured number is checked against strict model/engine attribution, verbatim quote verification, and memory-bandwidth physics before being saved to SQLite or shown in a report.

Default target profile: **AMD Ryzen AI Max+ 395 ("Strix Halo", `gfx1151`, 128 GB unified LPDDR5x)** with **Windows (primary)** and **Linux (dual-boot)** — configurable in [`config/hardware_profile.yaml`](./config/hardware_profile.yaml).

> BenchLedger strictly owns **research, verification, comparison, and reproducibility/download manifests**. Downloading weights (to a LAN NAS or local NVMe SSD) and installing inference engines stay completely separate.

> **Note:** The CLI provides `benchledger` (with `modelinfo` kept as a backward-compatible alias). Internal Python modules remain under `backend/modelinfo/` and default data paths remain `data/modelinfo.db` so existing installs stay compatible.

---

## Key Capabilities

- **Zero Fabricated Benchmarks:** Every measured entry requires a `source_url` (or `discord://` manual reference), `published_at` when available, and a verbatim `evidence_quote` containing the reported speed numbers. Physics estimates are tagged separately and never mixed with measured runs.
- **Strict Model & Engine Attribution:**
  - Documents must actually name the target model (or a generated multi-word alias such as `NemoChonk Nano`) before generic extraction runs.
  - Table speed columns must carry a rate unit (`tok/s`, `t/s`) or exact benchmark vocabulary — never substring matches or wall-clock latencies (`57.9 s`, `410 ms`).
  - Rows naming another repository stay `engine: "other"` and never inherit the host page's engine.
- **Two-Tier Extraction (Tier 1 First, Budgeted Tier 2 Fallback):**
  - **Tier 1 (deterministic, zero LLM):** Hugging Face Hub API, `JohannesBertens/strix-benchmarks`, `gufo.blog`, `loom-fun.dev`, `peonist-ai/halogen-flash-server` / `peonist-ai/halogen-server`, `radeon-arena.com`, and structured Markdown/HTML tables.
  - **Tier 2 (pluggable unstructured text reader):** Optional `cloud_api` or `local_openai_compat` LLM extraction (or zero-LLM `heuristic_only` default), gated by speed signals, capped per run (`LLM_MAX_CALLS_PER_RUN`), and executed with bounded concurrency.
  - Optional cached query expansion (`LLM_SEARCH_EXPANSION`, max 1 LLM call per model, ≤ 3 queries) improves discovery of alternate model names and emerging engines.
- **Physics & Mode Isolation:** Separates `full_unified_ram`, `ssd_streaming` (requires local NVMe, never NAS), `multi_node_usb4`, and non-target GPUs (`other_gpu`). Flags unexplained faster-than-bandwidth claims (`spec_decoding_likely`).
- **Download, Storage & Reproducibility Manifests:** Tracks exact shard filenames, sizes, `mmproj` / draft checkpoints (`DFlash 2`, `EAGLE-3`, `MTP`), CLI flags, and placement guidance (`NAS OK`, `Local SSD Recommended`, `Local NVMe Required`).
- **Local Web Dashboard + Live Markdown Viewer:** React + FastAPI UI with Ranked Bars & PP-vs-TG Frontier charts, OS/engine/spec-decoding filters, side-by-side comparison, Manual Evidence Inbox, Adapter Health, light/dark theme toggle, and persistent background research job tracking across page refreshes.

---

## Recognized Sources & Engine Taxonomy

Configured in [`config/sources.yaml`](./config/sources.yaml) and first-class collectors:

- **Deterministic Strix Halo Benchmarks & Hubs:**
  - `JohannesBertens/strix-benchmarks` (`results/<slug>/speed.json` and latest `results/<slug>/<profile>/<timestamp>/speed/summary.json` + `run.json` verification)
  - `gufo.blog` (`gufo-org/gufo`)
  - `loom-fun.dev/models.html` (`ROCm/hrx-system`, `huggingface.co/loom-fun`)
  - `peonist-ai/halogen-flash-server` & `peonist-ai/halogen-server`
  - `radeon-arena.com/strix/leaderboard`
  - `strixhalo.wiki` & `strix-halo-toolboxes.com`
- **GitHub Engines (READMEs, releases, issues/PRs & linked model/Strix Halo `.md` guides):**
  - Specialized: `gufo-org/gufo`, `ROCm/hrx-system`, `jaedync/crucible-strix-halo`, `hyukudan/strix-halo-engine-lab`, `Niko1221/Strata`, `peonist-ai/halogen-flash-server`, `peonist-ai/halogen-server` (plus keyword discovery for `halogen` / `radiance`)
  - General: `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp`, `vllm-project/vllm`, `sgl-project/sglang`, `lemonade-sdk/lemonade`, `ROCm/TheRock`
- **Community & Discovery:**
  - Curated mega-thread: `r/StrixHalo/comments/1ytdr0v`
  - Subreddits: `r/StrixHalo`, `r/LocalLLaMA` (plus `r/ROCm`, `r/vLLM`, `r/ollama`, `r/LocalLLM`)
  - RSS feeds: `gufo.blog/rss.xml`, `huggingface.co/blog/feed.xml`
  - Local Docker **SearXNG** metasearch & Manual Discord / Snippet Inbox

---

## Quickstart

### 1. Environment Setup (Windows `pwsh` or Linux)

**Windows (`pwsh`):**
```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e "backend[dev,collectors,web,llm]"
Copy-Item .env.example .env
```

**Linux:**
```bash
uv venv .venv
uv pip install --python .venv/bin/python -e "backend[dev,collectors,web,llm]"
cp .env.example .env
```

Edit `.env` (gitignored — never commit secrets or private LAN URLs):

| Variable | Purpose |
| --- | --- |
| `SEARCH_BASE_URL` | Local Docker **SearXNG** URL (`json` enabled under `search.formats` in `settings.yml`) |
| `EXTRACTOR_MODE` | `heuristic_only` (default, zero LLM), `cloud_api`, or `local_openai_compat` |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | OpenAI-compatible endpoint, key, and model for Tier 2 extraction & query expansion |
| `LLM_MAX_CALLS_PER_RUN` | Cap on LLM extraction calls per research run (default: `8`) |
| `LLM_SEARCH_EXPANSION` | Enable cached 1-call query expansion when LLM is enabled (default: `true`) |
| `HF_TOKEN` / `GITHUB_TOKEN` | Optional tokens for higher API rate limits |
| `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` | Optional Reddit OAuth2 credentials |
| `MODELINFO_DB_PATH` / `MODELINFO_CACHE_DIR` / `MODELINFO_REPORTS_DIR` | Local runtime paths (default under `data/`) |

### 2. Local Web Dashboard

Build the frontend bundle (required after frontend edits or fresh clones):
```powershell
cd frontend
npm install
npm run build
cd ..
```

Start the unified FastAPI + React dashboard:
```powershell
# Windows (pwsh)
.\start.ps1                 # standard server
.\start.ps1 -Reload -Debug  # auto-reload backend/ + debug logs

# Linux
./start.sh
./start.sh --reload --debug
```

Open `http://127.0.0.1:8000`:
- **Overview & Chart:** Windows vs. Linux recommendation, Ranked Bars & PP-vs-TG Frontier charts, quick filters (`All`, `Vanilla`, `Speculative`, `Windows`, `Linux`), quant fit table, and copyable download/storage manifests.
- **Rendered Markdown:** Live GFM report viewer with Rendered/Raw toggle, Copy, and `.md` download.
- **All Evidence:** Full provenance table with verbatim quotes and source links.
- **Compare Models**, **Evidence Inbox** (paste Discord snippets/notes), and **Adapter Health**.
- **Background Jobs:** Research jobs run asynchronously on the backend; refreshing the browser resumes polling the active job automatically via `GET /api/jobs` without canceling or duplicating work.

### 3. CLI Reference

On Linux, replace `.venv\Scripts\benchledger.exe` with `.venv/bin/benchledger`.

```powershell
.venv\Scripts\benchledger.exe config-check
.venv\Scripts\benchledger.exe health
.venv\Scripts\benchledger.exe profile mistralai/NemoChonk-Nano-95B-A7B-Preview
.venv\Scripts\benchledger.exe collect mistralai/NemoChonk-Nano-95B-A7B-Preview
.venv\Scripts\benchledger.exe research mistralai/NemoChonk-Nano-95B-A7B-Preview
.venv\Scripts\benchledger.exe ingest mistralai/NemoChonk-Nano-95B-A7B-Preview --file notes.txt --channel strix-halo
.venv\Scripts\benchledger.exe report mistralai/NemoChonk-Nano-95B-A7B-Preview
.venv\Scripts\benchledger.exe compare org/Model-A org/Model-B
.venv\Scripts\benchledger.exe refresh --stale-days 7
.venv\Scripts\benchledger.exe list
.venv\Scripts\benchledger.exe serve --host 127.0.0.1 --port 8000 --reload --debug
```

---

## Repository Layout

```text
BenchLedger/
├── config/          # Hardware profile, source lists, curated threads, query packs
├── backend/         # Collectors, HF profiler, physics engine, Tier 1/2 extractors, SQLite DB, FastAPI, CLI
├── frontend/        # Vite + React + TypeScript + Tailwind dashboard & Markdown viewer
├── tests/           # Unit, integration, and verbatim upstream golden fixture tests
├── data/            # Gitignored SQLite DB, HTTP/search disk cache, generated Markdown reports
├── start.ps1        # Windows dashboard launcher (-Reload, -Debug)
├── start.sh         # Linux dashboard launcher (--reload, --debug)
├── AGENTS.md        # Engineering & strict data-integrity rules
└── PLAN.md          # Detailed architecture and roadmap
```

---

## Running Tests

```powershell
.venv\Scripts\pytest.exe -v
```

All unit, integration, and golden fixture tests mock remote HTTP endpoints and run deterministically offline.

---

## Documentation

- [AGENTS.md](./AGENTS.md) — Engineering guidelines, engine taxonomy, and strict provenance/attribution rules
- [PLAN.md](./PLAN.md) — System architecture and implementation roadmap

---

## License

The **BenchLedger** source code is licensed under the [MIT License](./LICENSE).

Third-party benchmark data, model cards, documentation excerpts, and community posts collected or referenced by BenchLedger remain the property of their respective authors and upstream projects, and are attributed via `source_url` and verbatim `evidence_quote`.
