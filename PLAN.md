# Modelinfo — Detailed Architecture & Implementation Plan

> **Status:** Planning & initialization phase (no application code implemented yet). Review this plan, answer the open questions in [Section 10](#10-open-questions--design-decisions-for-review), and adjust anything before Phase 1 begins.

---

## 1. Vision & Problem Statement

Evaluating an open-weight LLM (newly released or older) for a specific local workstation is currently tedious and error-prone. Benchmark claims are scattered across Hugging Face model cards, Reddit threads (`r/LocalLLaMA`, `r/StrixHalo`, `r/ROCm`), GitHub issues/PRs/discussions, inference-engine blogs, and Discord channels—and they rarely report the same experimental conditions.

**The apples-to-oranges problem:**
Consider two reports for the same 30B model:
- Source A reports **~17 tok/s** single-user decode on a Strix Halo box.
- Source B claims **~70 tok/s** for the same model—which turns out to rely on **4-bit quantization + DFlash 2** block-diffusion speculative decoding (a separate draft checkpoint) and/or a different OS/backend (e.g., Linux ROCm vs. Windows Vulkan) or batched concurrency.

Without all of the surrounding context (OS, backend, engine commit, quant, draft model, context length, concurrency, and exact filenames), it is impossible to know whether a number is reproducible on your machine.

### Scope Boundary
- **In scope:** Automated discovery, evidence-backed extraction, physics sanity-checking, OS/engine/quant/spec-decoding normalization, consistent side-by-side comparison reports, and an exact **Download & Reproducibility Manifest** (HF repo IDs, filenames, shards, draft checkpoints, `mmproj` files, engine version, OS, env vars, and launch flags).
- **Out of scope:** Downloading model weights, managing model storage, or running inference benchmarks automatically (you already have separate systems for downloading and running models).

---

## 2. Target Machine & Reproducibility Profile

Stored in `config/hardware_profile.yaml` so you can tune presets or add other machines later.

> **Hardware Note:** Interpreting "strict salon" in the request as **AMD Ryzen AI Max+ 395 ("Strix Halo") 128 GB unified memory** (`gfx1151`, RDNA 3.5). Please confirm in Section 10.

```yaml
profile_id: strix_halo_128gb
display_name: "AMD Ryzen AI Max+ 395 (Strix Halo) 128GB"
architecture:
  gpu_target: "gfx1151"
  family: "RDNA 3.5"
  total_unified_ram_gb: 128
  est_bandwidth_gb_s_low: 215
  est_bandwidth_gb_s_high: 256
  est_bandwidth_gb_s_typical: 235
memory_presets:
  balanced_96gb:
    uma_vram_gb: 96
    os_system_reserve_gb: 32
  max_model_112gb:
    uma_vram_gb: 112
    os_system_reserve_gb: 16
  linux_dynamic_gtt:
    uma_vram_gb: 110
    os_system_reserve_gb: 18
os_preferences:
  primary: windows
  secondary: linux
  windows_preference_bonus: 0.15   # Recommend Windows unless Linux is clearly faster or unlocks required features
  dual_boot_recommend_threshold_pct: 20  # Flag "consider Linux dual-boot" when gain >= 20% or feature is Linux-only
ranking_weights:
  single_user_decode: 0.45
  prefill_speed: 0.25
  multi_user_throughput: 0.10
  reproducibility_confidence: 0.20
min_quant_quality_floor: "IQ3_XS"  # Flag ultra-low quants (1-2 bit) separately as experimental
```

Why this matters:
- **Memory-bandwidth physics:** On ~215–256 GB/s unified memory, dense models hit a hard autoregressive single-user decode wall while **Mixture-of-Experts (MoE)** models (which only activate a small fraction of parameters per token) run much faster.
- **Dual-boot clarity:** Every report explicitly separates **Windows** vs. **Linux** results and highlights when a feature (e.g., `vLLM` ROCm wheels, `SGLang`, newer `hipBLASLt` builds, or `DFlash 2` support) is Linux-only or substantially faster on Linux.

---

## 3. System Architecture (High-Level Pipeline)

```mermaid
flowchart TD
    Q["User Input: Model Name or Hugging Face Repo ID"] --> HF["1. Ground-Truth Profiler (Hugging Face Hub API)"]
    HF --> PHY["2. Hardware Fit & Physics Estimator"]
    HF --> DISC["3. Multi-Source Discovery & Fetcher"]

    subgraph Sources["Discovery & Ingestion Adapters"]
        SX["Local Docker SearXNG (LAN JSON API)"]
        FB["Optional Fallback Search (Direct APIs / DDG / Brave)"]
        RD["Reddit Multi-Tier (SearXNG Discovery + .json / RSS / OAuth)"]
        GH["GitHub API (llama.cpp, vLLM, SGLang, Lemonade, Strix Halo Trackers)"]
        BL["Engine Blogs & Release RSS (Unsloth, vLLM, LMSYS, ROCm, Z-Lab)"]
        DC["Manual Evidence Inbox (Discord Paste / Markdown / Screenshot)"]
    end

    DISC --> SX
    DISC --> FB
    DISC --> RD
    DISC --> GH
    DISC --> BL
    DC --> RAW

    SX & FB & RD & GH & BL --> RAW["Raw Response Cache (data/cache, URL-hashed)"]
    RAW --> EXT["4. Evidence-Backed LLM Extractor (Local or Cloud OpenAI-Compatible)"]
    EXT --> VER["5. Citation Verifier, Deduplicator & Physics Sanity-Checker"]
    PHY --> VER
    VER --> DB["6. SQLite Knowledge Base (with FTS5)"]
    DB --> DEC["7. Decision Engine & 'Why Numbers Differ' Analyzer"]
    DEC --> OUT["Outputs: Local Web Dashboard + CLI + Markdown Report + Download Manifest"]
```

---

## 4. Data Collection Strategy

### A. Hugging Face Hub Adapter (Deterministic Ground Truth — Always Works)
Runs **first** for every model query so the rest of the pipeline knows exact aliases, architectures, and files:
- Pulls official model card (`README.md`), `config.json`, tags, release date, license, and architecture metadata.
- Extracts **total parameters**, **active parameters** (distinguishing Dense vs. MoE—crucial for Strix Halo speed estimates), native context length, and vision/multimodal components.
- Discovers official and community quantization repos (e.g., `unsloth`, `bartowski`, `mradermacher`, `MaziyarPanahi`, `ggml-org`, AWQ/EXL2/FP8/MXFP4/GGUF repos).
- Records **exact on-disk file sizes (GB)**, split shard filenames, `mmproj` files, and recommended chat template / sampling settings.
- Explicitly searches Hugging Face for companion **speculative decoding draft models** (`DFlash`, `DFlash 2`, `EAGLE`, `EAGLE-3`, `MTP`, small sibling draft repos) and links them to the target model.

### B. Local Docker Search Engine Adapter (Primary Web Search — SearXNG)
- Connects to your LAN Docker search engine (assumed **SearXNG**, configurable via `SEARCH_BASE_URL` in `.env`) using `GET /search?q=<query>&format=json`.
- Includes a startup health check verifying connectivity and that `json` output format is enabled in SearXNG's `settings.yml` (with a clear diagnostic error if not).
- Builds structured **query packs** from the Hugging Face model name + normalized aliases:
  - `"{model}" ("Strix Halo" OR "AI Max+ 395" OR "395" OR "gfx1151")`
  - `"{model}" ("llama.cpp" OR "vLLM" OR "SGLang" OR "Lemonade" OR "ik_llama.cpp") (tok/s OR "t/s" OR benchmark OR pp512 OR tg128)`
  - `"{model}" ("DFlash" OR "DFlash 2" OR "speculative decoding" OR "EAGLE" OR "MTP")`
  - `"{model}" (Windows OR Linux) (Vulkan OR ROCm) (128GB OR Strix)`
  - `"{model}" quantization (Q4_K_M OR UD-Q4_K_XL OR IQ4_XS OR Q8_0 OR FP4 OR AWQ)`
- Also respects `time_range` filters so older models retrieve historical best-known setups while newly released models prioritize fresh threads and commits.

### C. Independent / Fallback Search
- Pluggable `SearchProvider` interface so the app never hard-fails if your Docker search container is stopped or unreachable:
  1. Direct APIs (Hugging Face Hub, GitHub Search API, RSS/Atom feeds) always run independently.
  2. Optional fallback web search provider (e.g., DuckDuckGo HTML/lite, Brave Search API, or Tavily API) configurable in `.env`.
  3. Clear status banner in CLI/UI showing which search backends succeeded, degraded, or were skipped.

### D. Reddit Multi-Tier Strategy (Handling Restricted Reddit Search)
Because Reddit restricts unauthenticated search and aggressively rate-limits scraping, Modelinfo uses a three-tier approach:

- **Tier 1 — Discovery via SearXNG / Search Engines:** Uses targeted `site:reddit.com` queries across priority subreddits:
  - `r/LocalLLaMA`
  - `r/StrixHalo`
  - `r/ROCm`
  - `r/vLLM`
  - `r/ollama`
  - `r/AMDHelp` / `r/LocalLLM` (secondary)
- **Tier 2 — Full Thread + Comment Extraction:** Once thread URLs are discovered, fetches thread contents via Reddit's public JSON endpoint (`<url>.json`) or `.rss` feeds with a compliant custom `User-Agent`, polite rate limiting, backoff, and disk caching. **Extracts nested comments**, not just the OP—because crucial details (actual quantization, Windows vs. Linux, BIOS UMA setting, `DFlash 2` flags, regressions) frequently appear in comment replies.
- **Tier 3 — Optional Personal Reddit OAuth2 App:** Optional `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` in `.env` enables authenticated `oauth.reddit.com` search and thread fetching whenever unauthenticated `.json` endpoints throttle or block.

### E. GitHub Adapter (REST / Optional GraphQL with PAT)
Searches issues, pull requests, discussions, release notes, and benchmark Markdown tables in high-signal repos:
- `ggml-org/llama.cpp`
- `ikawrakow/ik_llama.cpp`
- `vllm-project/vllm`
- `sgl-project/sglang`
- `lemonade-sdk/lemonade`
- `ROCm/TheRock` and `ROCm/ROCm`
- Community Strix Halo benchmark/toolbox repos (e.g., `kyuz0/amd-strix-halo-toolboxes` and user-configured repos in `config/sources.yaml`)

Also detects open PRs / commit hashes that add support for a newly released model architecture, speculative decoding method (like DFlash 2), or `gfx1151` kernel optimization.

### F. Inference Engine Blogs & Release Feeds
Configurable RSS/Atom and sitemap/changelog monitors in `config/sources.yaml`:
- Unsloth blog & docs (dynamic quants, day-0 model guides, exact disk sizes)
- vLLM blog & release notes
- LMSYS / SGLang blog & release notes
- AMD ROCm blog & Lemonade SDK releases
- Z-Lab / DFlash announcements & supported model lists
- Hugging Face blog

### G. Discord & Closed Communities (Practical, ToS-Compliant Path)
Automated bots cannot legally or reliably crawl private Discord servers without server-owner authorization or violating ToS. Instead, Modelinfo supports:
1. **Manual Evidence Inbox (CLI + Web UI):** Paste raw Discord message snippets, exported `.md`/`.txt` threads, or upload screenshots (processed via optional vision-capable LLM). Every pasted item passes through the exact same structured extractor, citation checker, and physics sanity check, tagged `source_type: "discord_manual"` with optional channel/author/date metadata.
2. **Public Web Mirrors:** SearXNG queries also check publicly indexed community forums and Discord web mirrors (such as Linen.dev or Discourse forums like Level1Techs) when available.

---

## 5. Normalized Data Schema & Verification Engine

### SQLite Schema (`data/modelinfo.db`)

| Table | Purpose |
| :--- | :--- |
| `models` | Canonical model identity: `id`, `hf_repo_id`, `aliases_json`, `architecture` (`dense` / `moe` / `hybrid`), `total_params_b`, `active_params_b`, `native_context_len`, `modality`, `release_date`, `license`, `last_researched_at`. |
| `model_artifacts` | Exact downloadable files from HF: `model_id`, `hf_repo_id`, `filename`, `artifact_type` (`weights`, `shard`, `mmproj`, `spec_draft`, `config`), `quantization`, `quantizer`, `format` (`gguf`, `safetensors`, `awq`, `exl2`, `fp8`, etc.), `disk_size_gb`, `sha256`, `url`. |
| `sources` | Deduplicated raw source metadata: `id`, `url`, `source_type` (`huggingface`, `reddit`, `github`, `blog`, `searxng_web`, `discord_manual`), `title`, `author`, `published_at`, `fetched_at`, `raw_cache_path`, `content_hash`. |
| `benchmark_entries` | Normalized, evidence-backed benchmark records (schema below). |
| `research_runs` | Audit log of each research run: `model_id`, `started_at`, `completed_at`, `providers_status_json`, `queries_executed`, `sources_fetched`, `entries_extracted`, `warnings_json`. |

### `benchmark_entries` Fields

Every benchmark record keeps strict separation between hardware, engine, quantization, speculative decoding, concurrency, and provenance:

- **Hardware & OS:** `hardware_name`, `hardware_match` (`exact_strix_halo` | `similar_unified_mem` | `other_gpu` | `unknown`), `ram_gb`, `uma_vram_gb`, `os` (`windows` | `linux` | `macos` | `unknown`), `os_detail`, `driver_rocm_vulkan_version`
- **Engine & Config:** `engine` (`llama.cpp` | `vllm` | `sglang` | `lemonade` | `ik_llama.cpp` | `ollama` | `lm_studio` | `koboldcpp` | `other`), `backend` (`vulkan` | `rocm_hip` | `cpu` | `npu_hybrid` | `unknown`), `engine_version`, `quantization`, `quant_source`, `kv_cache_quant`, `flash_attention`, `context_length`
- **Speculative Decoding / Acceleration:** `spec_decoding_method` (`none` | `dflash` | `dflash2` | `eagle3` | `mtp` | `ngram` | `draft_model` | `unknown`), `draft_model_repo`, `draft_model_file`, `acceptance_rate`
- **Performance Metrics:** `concurrency` (`1` vs `N` users), `prefill_tok_s` (`pp`), `prefill_prompt_len`, `decode_tok_s_single` (`tg`), `decode_tok_s_total`, `ttft_ms`, `disk_size_gb`, `memory_used_gb`
- **Provenance & Validation:** `record_kind` (`measured` | `physics_estimate`), `source_id`, `published_at`, `evidence_quote`, `cli_or_config_snippet`, `confidence_score` (`0.0–1.0`), `physics_flag` (`consistent` | `spec_decoding_likely` | `multi_user_or_other_hw` | `bandwidth_exceeded_unknown` | `incomplete_env`)

### Physics & Memory Sanity-Check Engine

1. **Memory Fit Calculator:** Estimates total memory footprint on Strix Halo for each quantization at `8K`, `32K`, and `128K` context:
   - Total RAM ≈ weight file size + KV cache (adjusted for GQA/MLA and `f16` / `q8_0` / `q4_0` KV quant) + compute buffer overhead (~1.5–4 GB).
   - Evaluates fit against your configured UMA presets (`96 GB`, `112 GB`, dynamic GTT) and clearly states `Fits comfortably`, `Tight (reduce ctx or KV quant)`, or `Exceeds 128GB`.
2. **Bandwidth Ceiling Estimator:**
   - Computes approximate single-user autoregressive decode ceiling from active weights:
     `theoretical_max_tok_s ≈ 235 GB/s / active_weight_GB` (with range for 215–256 GB/s).
   - Example (purely illustrating the math): a dense ~30B model at 4-bit (~17–18 GB active weights) has a raw single-user bandwidth ceiling around ~13–15 tok/s without speculative decoding. If a source reports ~70 tok/s, the checker automatically flags it as `spec_decoding_likely` (e.g., DFlash 2) or `multi_user_or_other_hw`—prompting closer inspection of the source and clearly explaining the discrepancy in the report!
3. **Rule:** Theoretical estimates are strictly tagged `record_kind: "physics_estimate"` and rendered in their own column/section so they are never confused with measured benchmarks.

---

## 6. LLM Extraction Layer (Local-First & Provider-Agnostic)

Uses a single OpenAI-compatible client interface configured via `.env`:
- **Option A — Local LLM on Strix Halo** (e.g., `llama-server`, Lemonade, or vLLM on LAN) for zero API cost and full privacy.
- **Option B — Cloud LLM API** (Gemini OpenAI-compat endpoint, OpenAI, OpenRouter, etc.) for faster extraction when researching many sources at once.

**Extraction Guardrails:**
1. Source text is chunked with context headers (thread title, author, date, parent comment) so replies inherit context without losing provenance.
2. Strict **Pydantic v2 JSON Schema** structured output produces zero-or-more `BenchmarkEntryDraft` objects per chunk.
3. **Post-extraction verifier** programmatically checks:
   - `evidence_quote` exists (exact or normalized substring match) inside the fetched source text.
   - Numeric speeds mentioned in the extracted entry appear in `evidence_quote`.
   - Missing fields stay `null`/`"unknown"` (never guessed).
   - Duplicate reposts quoting the same Reddit/GitHub/blog benchmark are clustered and merged with all source links retained.
4. Confidence scoring weights: `exact_strix_halo` match (+), engine version/commit present (+), CLI snippet or benchmark table present (+), primary source vs. secondary hearsay (+), recency (+), physics consistency (+), missing OS/quant/spec-decoding (-).

---

## 7. Decision Report & Reproducibility Output

Every researched model produces a consistent report (viewable in the Web UI, CLI summary, and exported to `data/reports/<model-slug>/<date>.md`):

1. **Verdict & OS Recommendation Card**
   - Best **Windows** setup (engine, backend, quant, spec decoding, expected `pp` / `tg`, confidence).
   - Best **Linux** setup (same structured summary).
   - Explicit dual-boot verdict: e.g., *"Stay on Windows (gap < 10%)"* vs. *"Consider Linux dual-boot (+X% or DFlash 2 / vLLM only on Linux)"*.
2. **Model Specs & Strix Halo Memory Fit Table**
   - Total vs. active parameters (Dense vs. MoE), native context, modality, license, release date.
   - Table of available quants with exact HF repo, on-disk size (GB), estimated memory at `8K` / `32K` / `128K` context, fit badge for `96 GB` & `112 GB` UMA, and physics decode ceiling.
3. **Inference Engine × Quant × Spec-Decoding Comparison Matrix**
   - Consistent columns across all models: Engine, Backend, Version/Commit, OS, Quant, Spec Decoding (+ Draft Model), Concurrency (`1` vs `N`), Prefill (`pp`), Decode 1-User (`tg`), Decode Total, Disk Size, Memory Used, Hardware Match, Physics Flag, Confidence, Source.
   - Default view highlights `exact_strix_halo` records; toggle expands `similar_unified_mem` and `other_gpu` references (never mixed silently).
4. **"Why Numbers Differ" Breakdown**
   - Automatically groups conflicting numbers for the same model and explains differences in plain language:
     - Vanilla autoregressive vs. speculative decoding (`DFlash` / `DFlash 2` / `EAGLE-3` / `MTP`).
     - Dense vs. MoE active-parameter behavior.
     - Vulkan vs. ROCm/HIP (`pp` vs `tg` trade-offs) and Windows vs. Linux driver differences.
     - Single-user vs. multi-user batched throughput, short vs. long context, engine commit regressions.
5. **Exact Download & Reproduction Manifest**
   - Copy-pasteable checklist of exact Hugging Face repo IDs, main file(s)/shards, `mmproj` file (if multimodal), speculative draft checkpoint (`DFlash 2` etc.), total disk size, target OS, BIOS UMA note, environment variables (e.g., `HSA_OVERRIDE_GFX_VERSION`), engine build/version, and exact launch command extracted from the source (clearly marked *copied from source* vs. *inferred template*).
6. **Verified Evidence & Sources Log**
   - Chronological list of every source with clickable URL, source type, date, hardware badge, and verbatim supporting quote.

---

## 8. Proposed Tech Stack & Repository Structure

- **Backend & CLI:** Python 3.12+ (already installed: `3.12.10`)
  - `typer` + `rich` (clean CLI workflows & report previews)
  - `fastapi` + `uvicorn` (local REST API for Web UI)
  - `pydantic` v2 (strict schemas & config validation)
  - `httpx` (async fetching with rate limiting, retries, and disk cache)
  - `sqlite3` + FTS5 (zero-dependency local knowledge base)
  - `trafilatura` (clean blog/article text extraction)
  - `feedparser` (RSS/Atom engine blog & release monitoring)
  - `openai` SDK (provider-agnostic OpenAI-compatible LLM extractor)
  - `pytest` + `pytest-asyncio` (unit & golden fixture tests)
- **Frontend (Local Web UI):** `Vite` + `React` + `TypeScript` + `Tailwind CSS` (Node `26.15.0` already installed)
  - Interactive filterable tables (OS, engine, backend, quant, spec decoding, concurrency, hardware match)
  - Side-by-side **model comparison view** across researched models
  - **Manual Discord / Snippet Inbox** form with instant preview of extracted fields
  - One-click **Markdown report & Download Manifest export** and re-research button
  - Clear source-adapter health panel (SearXNG status, Reddit tier status, GitHub rate limit, LLM endpoint)

### Planned Directory Tree

```text
Modelinfo/
├── agent.md
├── PLAN.md
├── .gitignore
├── .env.example                  # SEARCH_BASE_URL, LLM_BASE_URL/KEY/MODEL, GITHUB_TOKEN, REDDIT_*
├── config/
│   ├── hardware_profile.yaml     # Strix Halo 128GB presets, OS preferences, ranking weights
│   └── sources.yaml              # Subreddits, GitHub repos, RSS/blog feeds, query packs
├── backend/
│   ├── pyproject.toml
│   └── modelinfo/
│       ├── cli.py                # modelinfo research | report | compare | ingest | health
│       ├── api.py                # FastAPI endpoints for Web UI
│       ├── config.py             # Pydantic settings + YAML loader
│       ├── db.py                 # SQLite schema, migrations, FTS5 queries
│       ├── models.py             # Shared Pydantic domain models
│       ├── hf_profiler.py        # Hugging Face Hub ground-truth & quant/draft discovery
│       ├── physics.py            # Memory fit & bandwidth ceiling calculator / sanity flags
│       ├── search/
│       │   ├── base.py           # Pluggable SearchProvider interface
│       │   ├── searxng.py        # Local Docker SearXNG JSON client + healthcheck
│       │   └── fallback.py       # Optional direct/fallback web search provider
│       ├── collectors/
│       │   ├── reddit.py         # Tier 1 SearXNG discovery + Tier 2 .json/RSS + Tier 3 OAuth
│       │   ├── github.py         # Issues, PRs, discussions, releases, benchmark tables
│       │   ├── feeds.py          # Engine blog RSS/Atom & changelog fetcher
│       │   ├── webpage.py        # trafilatura article extractor + polite caching
│       │   └── manual.py         # Discord/snippet/screenshot ingestion helper
│       ├── extractor/
│       │   ├── llm_client.py     # OpenAI-compatible extractor client (local or cloud)
│       │   ├── prompts.py        # Versioned structured extraction prompts
│       │   └── verifier.py       # Verbatim quote check, dedup & physics flagging
│       └── reporting/
│           ├── analyzer.py       # Ranking, OS dual-boot verdict, "Why Numbers Differ"
│           ├── manifest.py       # Exact Download & Reproducibility Manifest builder
│           └── markdown.py       # Consistent Markdown report renderer
├── frontend/                     # Vite + React + TypeScript + Tailwind local dashboard
├── data/                         # Gitignored: modelinfo.db, cache/, reports/
└── tests/
    ├── fixtures/                 # Anonymized real-world Reddit/GitHub/blog/Discord snippets
    ├── test_physics.py
    ├── test_hf_profiler.py
    ├── test_verifier.py
    └── test_analyzer.py
```

---

## 9. Phased Implementation Roadmap

### Phase 1 — Foundation, Ground-Truth Profiler & Physics Engine
- Set up `backend/pyproject.toml`, `.env.example`, `config/hardware_profile.yaml`, `config/sources.yaml`.
- Implement SQLite schema (`db.py`) and Pydantic domain models (`models.py`).
- Implement `hf_profiler.py` (exact params, Dense vs. MoE, quant repos, disk sizes, `mmproj`, speculative draft discovery).
- Implement `physics.py` (memory fit at 8K/32K/128K + bandwidth decode ceiling).
- **Exit criteria:** `modelinfo profile <hf-repo>` outputs accurate model specs, exact file sizes, Strix Halo fit, and unit tests pass.

### Phase 2 — Multi-Source Collectors & Local Cache
- Implement pluggable `search/` layer starting with local Docker SearXNG JSON client + healthcheck + optional fallback.
- Implement `collectors/reddit.py` (SearXNG discovery + `.json`/RSS comment extraction + optional OAuth2).
- Implement `collectors/github.py`, `collectors/feeds.py`, `collectors/webpage.py` with URL-hashed disk caching and polite rate limits.
- **Exit criteria:** `modelinfo collect <model>` discovers, caches, and prints source counts and health status across all adapters.

### Phase 3 — Evidence-Backed LLM Extractor, Verifier & Manual Discord Inbox
- Implement `extractor/llm_client.py` (local or cloud OpenAI-compatible endpoint).
- Implement chunked structured extraction prompts (`prompts.py`) covering OS, backend, engine version, quant, concurrency, and speculative decoding (`DFlash` / `DFlash 2` / `EAGLE-3` / `MTP`).
- Implement `verifier.py` (substring quote verification, numeric checks, deduplication, physics anomaly flags).
- Implement `collectors/manual.py` (`modelinfo ingest`) for Discord text/markdown snippets (and optional screenshot input).
- **Exit criteria:** Golden fixture tests pass (including a fixture mirroring vanilla ~17 tok/s vs. 4-bit + DFlash 2 ~70 tok/s separation and Windows vs. Linux separation).

### Phase 4 — Decision Engine, Reports & CLI
- Implement `reporting/analyzer.py` (ranking, Windows vs. Linux verdict, "Why Numbers Differ" grouping).
- Implement `reporting/manifest.py` (exact HF files, draft checkpoints, engine version, OS, flags).
- Implement `reporting/markdown.py` and full `modelinfo research <model>` / `modelinfo report <model>` / `modelinfo compare <m1> <m2>` CLI commands.
- **Exit criteria:** End-to-end CLI run on 2–3 real models (one Dense, one MoE, one with DFlash/spec decoding) produces clean, verified Markdown reports.

### Phase 5 — Local Web Dashboard
- Build FastAPI backend routes (`api.py`) wrapping the SQLite knowledge base, research runner (with live progress), manual Discord inbox, and Markdown export.
- Build Vite + React + TypeScript dashboard:
  - Model library & search
  - Model detail view with OS/engine/quant/spec-decoding filters, "Why Numbers Differ" callouts, Download Manifest copy button, and source drawer
  - Multi-model side-by-side comparison page
  - Adapter health & Manual Evidence Inbox
- **Exit criteria:** Dashboard runs locally, filters accurately, ingests a manual Discord snippet, and exports matching Markdown reports.

### Phase 6 — Polish, Freshness & Packaging
- Add optional freshness re-check command (`modelinfo refresh --stale-days 7`) to catch new engine commits or DFlash 2 releases for tracked models.
- Expand golden fixture tests and document setup steps (`README.md`) for both Windows and Linux.
- Optional: one-command local launch script (`start.ps1` / `start.sh`).

---

## 10. Open Questions & Design Decisions for Review

Please review and let me know your preferences on these points before we start Phase 1:

1. **Hardware Confirmation:** Confirm "strict salon" means **AMD Ryzen AI Max+ 395 ("Strix Halo") 128 GB unified memory**, and let me know your usual **BIOS UMA VRAM carve-out** (e.g., 96 GB / 112 GB / dynamic) on Windows and Linux.
2. **Local Docker Search Engine:** Is your Docker search instance **SearXNG**? If so, what is its LAN URL pattern (you can share a placeholder or just confirm JSON format `format=json` is enabled in its `settings.yml`)?
3. **LLM Backend for Extraction:** Would you prefer to use a **local LLM running on your Strix Halo box** (zero cost, private) or a **cloud API** (Gemini / OpenAI / Anthropic / OpenRouter) for parsing messy Reddit/GitHub/Discord text into structured tables? (We can support both via `.env`.)
4. **UI Scope for v1:** Do you want to go straight through to the **Local Web Dashboard** (Phases 1–5), or start with **CLI + Markdown reports first** (Phases 1–4) and add the Web UI once you love the report format?
5. **Default Sources & Communities:** Besides `r/LocalLLaMA`, `r/StrixHalo`, `r/ROCm`, `r/vLLM`, `r/ollama`, and the main engine repos (`llama.cpp`, `ik_llama.cpp`, `vLLM`, `SGLang`, `Lemonade`), are there specific GitHub trackers, YouTube channels (transcripts), blogs, or forums you already trust and want included by default?
6. **File Naming Convention:** We initialized `agent.md` (lowercase) as requested. Would you like to keep `agent.md`, or also add/symlink `AGENTS.md` for tools that look for the uppercase convention?
