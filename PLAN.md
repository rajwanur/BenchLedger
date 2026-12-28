# Modelinfo — Detailed Architecture & Implementation Plan

> **Status:** Updated with your feedback (ready for Phase 1 approval; one small preference remains in [Section 10](#10-confirmed-decisions--final-preference-before-phase-1)). No application code has been written yet.

---

## 1. Vision & Problem Statement

Evaluating an open-weight LLM (newly released or older) for a specific local workstation is currently tedious and error-prone. Benchmark claims are scattered across Hugging Face model cards, specialized Strix Halo hubs (`radeon-arena.com`, `strixhalo.wiki`, `strix-halo-toolboxes.com`, `gufo.blog`), Reddit threads (`r/StrixHalo`, `r/LocalLLaMA`), GitHub repos/issues/PRs, and Discord channels—and they rarely report the same experimental conditions.

**The apples-to-oranges problem:**
Consider two reports for the same 30B model:
- Source A reports **~17 tok/s** single-user decode on a Strix Halo box.
- Source B claims **~70 tok/s** for the same model—which turns out to rely on **4-bit quantization + DFlash 2** block-diffusion speculative decoding (a separate draft checkpoint), a different OS/backend (e.g., Linux ROCm vs. Windows Vulkan), batched concurrency, or even **SSD streaming** / **2-node USB4** pairing.

Without all of the surrounding context (OS, backend, engine commit, quant, draft model, memory mode, node count, context length, concurrency, and exact filenames), it is impossible to know whether a number is reproducible on your machine.

### Scope Boundary
- **In scope:** Automated discovery, structured parsing & evidence-backed text extraction, physics sanity-checking, OS/engine/quant/spec-decoding/storage/node normalization, consistent side-by-side comparison reports, rendered Markdown dashboard view, and an exact **Download, Storage & Reproducibility Manifest**.
- **Out of scope:** Downloading model weights, storing models, or installing/running inference engines (you handle downloads to your local network NAS or Strix Halo SSD and install inference engines separately).

---

## 2. Target Machine, Storage & Reproducibility Profile

Stored in `config/hardware_profile.yaml` so you can tune presets or add other machines later.

```yaml
profile_id: strix_halo_128gb
display_name: "AMD Ryzen AI Max+ 395 (Strix Halo) 128GB"
architecture:
  gpu_target: "gfx1151"
  family: "RDNA 3.5"
  total_unified_ram_gb: 128
  node_count: 1                    # Default target is 1 node; 2-node USB4 runs are isolated separately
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
storage_context:
  primary_library: "network_nas"   # Larger/archive models often downloaded to LAN NAS
  fast_local: "local_nvme_ssd"     # Active models & SSD-streamed runs on local NVMe
  nas_ok_max_gb_hint: 96           # Hint only; SSD streaming ALWAYS requires fast local NVMe
os_preferences:
  primary: windows
  secondary: linux
  windows_preference_bonus: 0.15
  dual_boot_recommend_threshold_pct: 20
ranking_weights:
  single_user_decode: 0.45
  prefill_speed: 0.25
  multi_user_throughput: 0.10
  reproducibility_confidence: 0.20
min_quant_quality_floor: "IQ3_XS"
```

Why this matters:
- **Memory-bandwidth physics:** On ~215–256 GB/s unified memory, dense models hit a hard autoregressive single-user decode wall while **Mixture-of-Experts (MoE)** models (which only activate a small fraction of parameters per token) run much faster.
- **Storage placement guidance (NAS vs. Local NVMe):** Reports flag each configuration as `NAS OK` (cold load into RAM is fine for standard models), `Local SSD Recommended` (faster load / large context), or **`Local NVMe Required (SSD Streaming)`** (models >128 GB streamed from fast NVMe such as a Samsung 9100 Pro — never practical over a network NAS).
- **Single-node vs. multi-node USB4:** Repositories like `strix-halo-engine-lab` publish both 1-node and 2-node USB4 results. Tagging `node_count` ensures 2-node runs never distort single-node recommendations.
- **Dual-boot clarity:** Every report explicitly separates **Windows** vs. **Linux** results and highlights when a feature (e.g., `vLLM` ROCm wheels, `SGLang`, `Gufo`/`Crucible`/`engine-lab`, or `DFlash 2` support) is Linux-only or substantially faster on Linux.

---

## 3. System Architecture (High-Level Pipeline)

```mermaid
flowchart TD
    Q["User Input: Model Name or Hugging Face Repo ID"] --> HF["1. Ground-Truth Profiler (Hugging Face Hub API)"]
    HF --> PHY["2. Hardware Fit, Storage & Physics Estimator"]
    HF --> DISC["3. Multi-Source Discovery & Fetcher"]

    subgraph Tier1Sources["High-Trust Structured Sources"]
        HUBS["Strix Halo Hubs & Leaderboards (Radeon Arena, Strix Halo Wiki, Toolboxes, Gufo Blog)"]
        CUR["Curated Verified Mega-Threads (e.g., r/StrixHalo 1ytdr0v)"]
    end

    subgraph Tier2Sources["Open Discovery & Prose Sources"]
        SX["Local Docker SearXNG (LAN JSON API via .env)"]
        FB["Optional Fallback Search (Direct APIs / DDG / Brave)"]
        RD["Reddit Multi-Tier (r/StrixHalo, r/LocalLLaMA + .json / RSS / OAuth)"]
        GH["GitHub API (Gufo, Crucible, Strata, engine-lab, llama.cpp, vLLM, SGLang, Lemonade)"]
        BL["Engine Blogs & Release RSS"]
        DC["Manual Evidence Inbox (Discord Paste / Markdown / Screenshot)"]
    end

    DISC --> HUBS & CUR & SX & FB & RD & GH & BL
    DC --> RAW
    HUBS & CUR --> T1["4a. Tier 1 Deterministic Parsers (Zero LLM: API / HTML / Markdown Tables)"]
    SX & FB & RD & GH & BL --> RAW["Raw Response Cache (data/cache, URL-hashed)"]
    RAW --> T2["4b. Tier 2 Pluggable Text Reader (Cloud API / Optional Local LLM / Heuristic Fallback)"]

    T1 & T2 --> VER["5. Citation Verifier, Deduplicator & Physics / Mode Sanity-Checker"]
    PHY --> VER
    VER --> DB["6. SQLite Knowledge Base (with FTS5)"]
    DB --> DEC["7. Decision Engine & 'Why Numbers Differ' Analyzer"]
    DEC --> OUT["CLI + Markdown Reports + Phase 5 Web Dashboard (Tables + Rendered Markdown Viewer)"]
```

---

## 4. Data Collection Strategy

### A. Hugging Face Hub Adapter (Deterministic Ground Truth — Always Works)
Runs **first** for every model query so the rest of the pipeline knows exact aliases, architectures, and files:
- Pulls official model card (`README.md`), `config.json`, tags, release date, license, and architecture metadata.
- Extracts **total parameters**, **active parameters** (distinguishing Dense vs. MoE—crucial for Strix Halo speed estimates), native context length, and vision/multimodal components.
- Discovers official and community quantization repos (e.g., `unsloth`, `bartowski`, `mradermacher`, `MaziyarPanahi`, `ggml-org`, AWQ/EXL2/FP8/MXFP4/GGUF repos).
- Records **exact on-disk file sizes (GB)**, split shard filenames, `mmproj` files, and recommended chat template / sampling settings.
- Searches Hugging Face for companion **speculative decoding draft models** (`DFlash`, `DFlash 2`, `EAGLE`, `EAGLE-3`, `MTP`, small sibling draft repos) and links them to the target model.

### B. Verified Strix Halo Hubs, Leaderboards & Curated Threads (High-Trust, Deterministic-First)
Checked directly on every relevant query (higher `source_trust_tier` than random forum comments):
- **Radeon Arena Strix Halo Leaderboard:** `https://radeon-arena.com/strix/leaderboard` — community leaderboard, speeds, and deployment recipes.
- **Strix Halo Wiki:** `https://strixhalo.wiki/` — tuning guides, compatibility notes, and practical configs.
- **Strix Halo Toolboxes:** `https://strix-halo-toolboxes.com/` — container toolboxes, ROCm/Vulkan runtime stacks, and driver guidance.
- **Gufo Blog:** `https://gufo.blog/` — Gufo engine benchmarks, prefill/cache optimizations, and release posts.
- **Curated Verified Mega-Threads** (list in `config/sources.yaml`, re-checked on refresh, tagged `verified_curated`):
  - Seeded with: `https://www.reddit.com/r/StrixHalo/comments/1ytdr0v/my_strix_halo_models_settings_speeds_added_1tb/` — heavily tested Strix Halo models, settings, speeds, and **fast local NVMe SSD streaming** (1 TB Samsung 9100 Pro) reference.

### C. Local Docker Search Engine Adapter (Confirmed Primary Web Search — SearXNG)
- Connects to your local Docker **SearXNG** instance using `SEARCH_BASE_URL` stored strictly in your gitignored `.env` file (`.env.example` contains only a placeholder such as `http://<your-searxng-host>:<port>`).
- Uses `GET /search?q=<query>&format=json` with a startup health check verifying connectivity and that `json` output format is enabled in SearXNG's `settings.yml`.
- Structured Strix-Halo-aware **query packs**:
  - `"{model}" ("Strix Halo" OR "AI Max+ 395" OR "395" OR "gfx1151")`
  - `"{model}" ("gufo" OR "crucible" OR "strata" OR "halogen" OR "radiance" OR "strix-halo-engine-lab")`
  - `"{model}" ("llama.cpp" OR "ik_llama.cpp" OR "vLLM" OR "SGLang" OR "Lemonade") (tok/s OR "t/s" OR benchmark OR pp512 OR tg128)`
  - `"{model}" ("DFlash" OR "DFlash 2" OR "speculative decoding" OR "EAGLE" OR "MTP")`
  - `"{model}" ("SSD streaming" OR "NVMe" OR "USB4") Strix Halo`
  - `"{model}" (Windows OR Linux) (Vulkan OR ROCm) (128GB OR Strix)`

### D. Independent / Fallback Search
- Pluggable `SearchProvider` interface so direct APIs (Hugging Face, GitHub, Strix Halo hubs, RSS, curated threads) continue working even if the Docker SearXNG container is stopped.
- Optional fallback web search provider (e.g., DuckDuckGo HTML/lite, Brave Search API, or Tavily API) configurable in `.env`.

### E. Reddit Multi-Tier Strategy
- **Priority Subreddits (Tier 1):** `r/StrixHalo`, `r/LocalLLaMA`
- **Secondary Subreddits (Tier 2):** `r/ROCm`, `r/vLLM`, `r/ollama`, `r/LocalLLM`
- **Discovery & Extraction:**
  - *Tier 1:* SearXNG `site:reddit.com/r/StrixHalo` and `site:reddit.com/r/LocalLLaMA` discovery (bypasses Reddit's restricted native search).
  - *Tier 2:* Polite rate-limited `.json` / `.rss` thread fetching extracting **both OP and nested comments** (where actual quant, OS, flags, DFlash 2, and SSD streaming details usually live).
  - *Tier 3:* Optional personal Reddit OAuth2 script credentials in `.env` if unauthenticated endpoints throttle.
- Curated pinned mega-threads (like `1ytdr0v`) are fetched directly even without a search hit.

### F. GitHub Adapter (REST / Optional GraphQL with PAT)
Pre-configured in `config/sources.yaml`:
- **Strix-Halo-Specialized Engines & Labs:**
  - `gufo-org/gufo` — vertical local inference engine for Strix Halo (`gufo.blog` companion)
  - `jaedync/crucible-strix-halo` — native C++/HIP + Rust engine for `gfx1151`
  - `hyukudan/strix-halo-engine-lab` — per-model C++/HIP engines (e.g., Qwen3.8-Flash-Next, Qwen3.8-27B, DeepSeek V4.1 Flash, GLM-5.3 Flash, Hy4-flash, MiniMax M3.1 Flash / H3, Nemotron 3.5 Bolt E4B), **1-node and 2-node USB4**
  - `Niko1221/Strata` — cross-platform Windows/Linux/Mac engine with Strix Halo HIP optimizations & `hipBLASLt` tuning
- **General Engines & Runtime Stacks:**
  - `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp`, `vllm-project/vllm`, `sgl-project/sglang`, `lemonade-sdk/lemonade`, `ROCm/TheRock`, `ROCm/ROCm`
- **Keyword / Repo Discovery:** GitHub search queries for **`halogen`** and **`radiance`** alongside the researched model name so their repos, releases, and benchmark tables are automatically captured.

### G. Engine Blogs/RSS & H. Manual Discord Inbox
- **Blogs/RSS:** `gufo.blog`, Unsloth, vLLM, LMSYS/SGLang, AMD ROCm, Lemonade SDK releases, Z-Lab (DFlash), Hugging Face blog.
- **Discord (ToS-Compliant):** Private Discord servers cannot be crawled automatically. Use the **Manual Evidence Inbox** (CLI + Phase 5 Web UI) to paste Discord snippets, markdown exports, or screenshots; they run through the exact same extractor, citation checker, and physics sanity check with `source_type: "discord_manual"`. Public web mirrors (e.g., Linen.dev) are also checked via SearXNG.

---

## 5. Normalized Data Schema & Verification Engine

### SQLite Schema (`data/modelinfo.db`)

| Table | Purpose |
| :--- | :--- |
| `models` | Canonical identity: `id`, `hf_repo_id`, `aliases_json`, `architecture` (`dense` / `moe` / `hybrid`), `total_params_b`, `active_params_b`, `native_context_len`, `modality`, `release_date`, `license`, `last_researched_at`. |
| `model_artifacts` | Exact downloadable files from HF: `model_id`, `hf_repo_id`, `filename`, `artifact_type` (`weights`, `shard`, `mmproj`, `spec_draft`, `config`), `quantization`, `quantizer`, `format`, `disk_size_gb`, `sha256`, `url`. |
| `sources` | Deduplicated raw source metadata: `id`, `url`, `source_type` (`huggingface`, `strix_hub`, `reddit`, `github`, `blog`, `searxng_web`, `discord_manual`), `source_trust_tier` (`verified_curated`, `official_engine`, `leaderboard`, `community_measured`, `community_unverified`), `title`, `author`, `published_at`, `fetched_at`, `raw_cache_path`, `content_hash`. |
| `benchmark_entries` | Normalized, evidence-backed benchmark records (detailed below). |
| `research_runs` | Audit log of each run: `model_id`, `started_at`, `completed_at`, `providers_status_json`, `queries_executed`, `sources_fetched`, `entries_extracted`, `warnings_json`. |

### `benchmark_entries` Fields
- **Hardware, Node & Storage Mode:** `hardware_name`, `hardware_match` (`exact_strix_halo` | `similar_unified_mem` | `other_gpu` | `unknown`), `node_count` (`1` | `2` | `N`), `ram_gb`, `uma_vram_gb`, `memory_mode` (`full_unified_ram` | `ssd_streaming` | `ram_plus_ssd_offload` | `unknown`), `storage_note` (e.g., `Samsung 9100 Pro 1TB NVMe`), `os` (`windows` | `linux` | `macos` | `unknown`), `os_detail`, `driver_rocm_vulkan_version`
- **Engine & Config:** `engine` (`gufo` | `crucible` | `strata` | `strix_halo_engine_lab` | `halogen` | `radiance` | `llama.cpp` | `ik_llama.cpp` | `vllm` | `sglang` | `lemonade` | `ollama` | `lm_studio` | `koboldcpp` | `other`), `backend` (`vulkan` | `rocm_hip` | `cpu` | `npu_hybrid` | `unknown`), `engine_version`, `quantization`, `quant_source`, `kv_cache_quant`, `flash_attention`, `context_length`
- **Speculative Decoding / Acceleration:** `spec_decoding_method` (`none` | `dflash` | `dflash2` | `eagle3` | `mtp` | `ngram` | `draft_model` | `unknown`), `draft_model_repo`, `draft_model_file`, `acceptance_rate`
- **Performance Metrics:** `concurrency` (`1` vs `N` users), `prefill_tok_s` (`pp`), `prefill_prompt_len`, `decode_tok_s_single` (`tg`), `decode_tok_s_total`, `ttft_ms`, `disk_size_gb`, `memory_used_gb`
- **Provenance & Validation:** `record_kind` (`measured` | `physics_estimate`), `source_id`, `source_trust_tier`, `published_at`, `evidence_quote`, `cli_or_config_snippet`, `confidence_score` (`0.0–1.0`), `physics_flag` (`consistent` | `spec_decoding_likely` | `ssd_streaming_bound` | `multi_node_usb4` | `multi_user_or_other_hw` | `bandwidth_exceeded_unknown` | `incomplete_env`)

### Physics, Storage & Mode Sanity-Check Engine
1. **Memory Fit & Storage Placement Calculator:** Estimates footprint at `8K`, `32K`, and `128K` context (weights + KV cache for `f16`/`q8_0`/`q4_0` + compute overhead) against `96 GB` / `112 GB` UMA presets, assigning storage guidance:
   - `NAS OK` — fits comfortably in RAM; cold-loading from LAN NAS is fine.
   - `Local SSD Recommended` — large footprint/frequent reloads benefit from local NVMe.
   - `Local NVMe Required (SSD Streaming)` — exceeds unified RAM and streams weights from SSD; NAS is unsuitable.
2. **Bandwidth Ceiling Estimator (`full_unified_ram`, `node_count = 1`):**
   - `theoretical_max_tok_s ≈ 235 GB/s / active_weight_GB` (range 215–256 GB/s).
   - Purely illustrative: a dense ~30B 4-bit model (~17–18 GB active) has a raw single-user RAM ceiling around ~13–15 tok/s without speculative decoding. A ~70 tok/s claim gets flagged `spec_decoding_likely` (e.g., DFlash 2) or `multi_user_or_other_hw`—explaining the gap instead of hiding it.
3. **SSD-Streaming & Multi-Node Isolation:**
   - `ssd_streaming` runs are flagged `ssd_streaming_bound` (never falsely compared against the RAM bandwidth ceiling).
   - `node_count > 1` runs are flagged `multi_node_usb4` and excluded from default 1-node rankings (shown in their own toggleable section).
4. **Strict Separation:** Theoretical estimates carry `record_kind: "physics_estimate"` and never mix with measured data.

---

## 6. Two-Tier Text-to-Table Parsing ("Extraction")

> **Plain-English Clarification:** "Extraction" has **nothing** to do with installing inference engines or downloading/running the LLMs you're researching. It simply means **turning messy text into a clean table row**—for example, reading a Reddit comment like *"getting 42 t/s tg / 900 pp on my 395 win11 vulkan w/ Q4_K_XL + dflash2"* and filling in the database columns (`os=windows`, `backend=vulkan`, `quant=Q4_K_XL`, `spec=dflash2`, `tg=42`, `pp=900`).

Modelinfo splits this into two tiers so you stay completely in control:

### Tier 1 — Deterministic Parsers (Zero AI / Zero API Cost)
Used automatically whenever a source is already structured:
- **Hugging Face Hub API** (JSON)
- **Radeon Arena leaderboard**, **Strix Halo Wiki**, **Strix Halo Toolboxes**, **Gufo Blog** (HTML/JSON/table parsers)
- **Markdown tables** in GitHub READMEs/issues and well-formatted Reddit mega-threads (like `1ytdr0v`)

### Tier 2 — Pluggable Unstructured Text Reader (Configurable via `.env`)
Used only for messy prose (nested Reddit comments, free-form GitHub issue replies, Discord pastes):

| Mode (`EXTRACTOR_MODE`) | How it works | Cost & Trade-off |
| :--- | :--- | :--- |
| **`cloud_api`** | Sends fetched text chunks to a lightweight cloud API (e.g., Gemini Flash / OpenRouter / OpenAI). | Very low cost, fastest, highest accuracy on messy comments, works even when Strix Halo is turned off. |
| **`heuristic_only`** | Zero-LLM regex & table heuristics + saves raw matching snippets for quick manual review. | Completely free & offline; great for clean numbers/flags, but misses subtle phrasing in messy replies. |
| **`local_openai_compat`** | Optional — points to an OpenAI-compatible server you already happen to run separately. | Free & private if you already have a server running; otherwise unnecessary. |

**Mandatory Guardrails (all Tier 2 modes):**
- Programmatic check that `evidence_quote` exists verbatim (or whitespace-normalized) inside the fetched source.
- Every extracted number (`pp`, `tg`, `disk_size_gb`) must appear in `evidence_quote`.
- Unstated fields stay `"unknown"` / `null` (never guessed).
- Duplicate reposts citing the same original benchmark are clustered with all links preserved.

---

## 7. Decision Report & Reproducibility Output

Generated consistently for every model (`data/reports/<model-slug>/<date>.md`, CLI summary, and **live rendered Markdown** inside the Phase 5 Web Dashboard):

1. **Verdict & OS Recommendation Card** — Best Windows setup vs. Best Linux setup, and whether dual-booting to Linux is worth it (speed gain % or Linux-only engine/feature).
2. **Model Specs, Memory Fit & Storage Placement Table** — Total vs. active params (Dense vs. MoE), native context, quants with exact disk sizes, `8K`/`32K`/`128K` fit for `96 GB`/`112 GB` UMA, physics decode ceiling, and **`NAS OK` / `Local SSD Recommended` / `Local NVMe Required (SSD Streaming)`** badge.
3. **Inference Engine × Quant × Spec-Decoding Comparison Matrix** — Columns: Engine (`gufo`, `crucible`, `strata`, `halogen`, `radiance`, `engine-lab`, `llama.cpp`, `vLLM`, `SGLang`, `Lemonade`, etc.), Backend, Version/Commit, OS, Quant, Spec Decoding (+ Draft Model), Memory Mode (`RAM` vs `SSD Streaming`), Nodes (`1` vs `2`), Concurrency, Prefill (`pp`), Decode 1-User (`tg`), Decode Total, Disk Size, Memory Used, Trust Tier, Physics Flag, Confidence, Source.
4. **"Why Numbers Differ" Breakdown** — Explicitly contrasts vanilla vs. `DFlash 2` / speculative decoding, Dense vs. MoE, Vulkan vs. ROCm, Windows vs. Linux, `RAM` vs. `SSD streaming`, and `1-node` vs. `2-node USB4`.
5. **Exact Download, Storage & Reproduction Manifest** — Exact HF repo IDs, shards, `mmproj`, draft checkpoint (`DFlash 2` etc.), total disk size, **where to store it (NAS vs. local NVMe)**, target OS, BIOS UMA note, env vars, engine build/commit, and launch command (*copied from source* vs. *inferred template*).
6. **Verified Evidence & Sources Log** — Dated clickable URLs, trust tier badges, and verbatim quotes.

---

## 8. Proposed Tech Stack & Repository Structure

- **Backend & CLI:** Python 3.12+ (`3.12.10` installed) — `typer`, `rich`, `fastapi`, `uvicorn`, `pydantic` v2, `httpx`, `sqlite3` (FTS5), `trafilatura`, `feedparser`, optional `openai` SDK (for Tier 2 `cloud_api` / `local_openai_compat`), `pytest` + `pytest-asyncio`.
- **Frontend (Phase 5 Local Web UI):** `Vite` + `React` + `TypeScript` + `Tailwind CSS` (Node `26.15.0` installed) — includes `react-markdown` + `remark-gfm` + `rehype-highlight` + Mermaid rendering for the **live rendered Markdown report viewer**.

```text
Modelinfo/
├── AGENTS.md
├── PLAN.md
├── .gitignore
├── .env.example                  # Generic placeholders only (no private LAN IPs or secrets)
├── config/
│   ├── hardware_profile.yaml     # Strix Halo 128GB presets, storage hints, OS weights
│   └── sources.yaml              # Strix Halo hubs, curated mega-threads, repos, RSS, query packs
├── backend/
│   ├── pyproject.toml
│   └── modelinfo/
│       ├── cli.py                # modelinfo profile | collect | research | report | compare | ingest | health
│       ├── api.py                # FastAPI endpoints for Phase 5 Web UI
│       ├── config.py             # Pydantic settings + YAML loader
│       ├── db.py                 # SQLite schema, migrations, FTS5 queries
│       ├── models.py             # Shared Pydantic domain models
│       ├── hf_profiler.py        # Hugging Face Hub ground-truth & quant/draft discovery
│       ├── physics.py            # Memory fit, storage placement & bandwidth/mode sanity checks
│       ├── search/
│       │   ├── base.py           # Pluggable SearchProvider interface
│       │   ├── searxng.py        # Local Docker SearXNG JSON client + healthcheck
│       │   └── fallback.py       # Optional fallback web search provider
│       ├── collectors/
│       │   ├── strix_hubs.py     # Radeon Arena, Strix Halo Wiki, Toolboxes, Gufo Blog parsers
│       │   ├── reddit.py         # Curated mega-threads + Tier 1/2/3 Reddit collector
│       │   ├── github.py         # Gufo, Crucible, Strata, engine-lab, llama.cpp, vLLM, etc.
│       │   ├── feeds.py          # Engine blog RSS/Atom & changelog fetcher
│       │   ├── webpage.py        # trafilatura extractor + polite disk caching
│       │   └── manual.py         # Discord/snippet/screenshot ingestion helper
│       ├── extractor/
│       │   ├── heuristic.py      # Zero-LLM regex/table parser (Tier 1 & fallback Tier 2)
│       │   ├── llm_client.py     # Optional Tier 2 reader (cloud_api / local_openai_compat)
│       │   ├── prompts.py        # Versioned structured extraction prompts
│       │   └── verifier.py       # Verbatim quote check, dedup & physics/mode flagging
│       └── reporting/
│           ├── analyzer.py       # Ranking, OS dual-boot verdict, "Why Numbers Differ"
│           ├── manifest.py       # Exact Download, Storage (NAS/NVMe) & Repro Manifest
│           └── markdown.py       # Consistent Markdown report renderer (GFM + Mermaid)
├── frontend/                     # Phase 5: Vite + React + TS + Tailwind + Rendered Markdown Viewer
├── data/                         # Gitignored: modelinfo.db, cache/, reports/
└── tests/
    ├── fixtures/                 # Real-world Reddit (incl. 1ytdr0v format), hubs, GitHub, Discord
    ├── test_physics.py
    ├── test_hf_profiler.py
    ├── test_strix_hubs.py
    ├── test_verifier.py
    └── test_analyzer.py
```

---

## 9. Phased Implementation Roadmap (CLI-First → Web Dashboard)

### Phase 1 — Foundation, Ground-Truth Profiler & Physics/Storage Engine
- Create `backend/pyproject.toml`, `.env.example`, `config/hardware_profile.yaml`, `config/sources.yaml` (seeded with all confirmed hubs, repos, subreddits, and the verified `1ytdr0v` thread).
- Implement SQLite schema (`db.py`), domain models (`models.py`), `hf_profiler.py`, and `physics.py` (RAM fit, `NAS OK` / `Local SSD` / `Local NVMe Required` hints, bandwidth ceiling, SSD-streaming & multi-node flags).
- **Exit criteria:** `modelinfo profile <hf-repo>` outputs specs, exact file sizes, Strix Halo fit, storage guidance, and passing unit tests.

### Phase 2 — Multi-Source Collectors & Local Cache
- Implement `search/searxng.py` (connecting via `SEARCH_BASE_URL` in gitignored `.env`) + healthcheck + optional fallback.
- Implement `collectors/strix_hubs.py` (`radeon-arena.com/strix/leaderboard`, `strixhalo.wiki`, `strix-halo-toolboxes.com`, `gufo.blog`).
- Implement `collectors/reddit.py` (curated mega-thread `1ytdr0v` + `r/StrixHalo` & `r/LocalLLaMA` + nested comments), `collectors/github.py` (`gufo`, `crucible-strix-halo`, `strix-halo-engine-lab`, `Strata`, `llama.cpp`, `ik_llama.cpp`, `vLLM`, `SGLang`, `Lemonade`, `halogen`/`radiance` search), `collectors/feeds.py`, and `collectors/webpage.py`.
- **Exit criteria:** `modelinfo collect <model>` caches sources and reports adapter health and hit counts.

### Phase 3 — Two-Tier Parsing, Verification & Manual Discord Inbox
- Implement `extractor/heuristic.py` (Tier 1 Markdown/table parsers + zero-LLM Tier 2 fallback).
- Implement `extractor/llm_client.py` + `prompts.py` (pluggable `cloud_api` / `local_openai_compat` reader).
- Implement `extractor/verifier.py` (verbatim quote check, numeric checks, dedup, physics/SSD-streaming/USB4 flags).
- Implement `collectors/manual.py` (`modelinfo ingest`) for Discord text/markdown snippets.
- **Exit criteria:** Golden fixture tests pass (including vanilla vs. DFlash 2 separation, Windows vs. Linux separation, SSD streaming vs. full RAM, and 1-node vs. 2-node USB4).

### Phase 4 — Decision Engine, Markdown Reports & CLI
- Implement `reporting/analyzer.py`, `reporting/manifest.py` (including NAS vs. local NVMe placement), and `reporting/markdown.py`.
- Expose full `modelinfo research <model>`, `modelinfo report <model>`, and `modelinfo compare <m1> <m2>` commands.
- **Exit criteria:** End-to-end CLI runs on 2–3 real models produce clean, verified, reproducible Markdown reports.

### Phase 5 — Local Web Dashboard (with Rendered Markdown Viewer)
- Build FastAPI routes (`api.py`) serving models, benchmarks, research jobs, manual Discord inbox, adapter health, and raw/rendered report endpoints.
- Build Vite + React + TypeScript dashboard featuring:
  - Model library & search
  - **Live Rendered Markdown Report Viewer** (full GFM tables, Mermaid architecture/comparison diagrams, syntax-highlighted launch commands, one-click Copy/Download `.md`)
  - Toggle between **Interactive Filterable Tables** (OS, engine, backend, quant, spec decoding, memory mode, node count, trust tier) and **Rendered Markdown Report**
  - Side-by-side multi-model comparison page
  - Manual Discord / Snippet Inbox & adapter health panel
- **Exit criteria:** Dashboard runs locally, renders generated Markdown reports cleanly, filters accurately, and ingests manual Discord snippets.

### Phase 6 — Polish, Freshness & Packaging
- Add `modelinfo refresh --stale-days 7` to re-check tracked models, leaderboards, and curated mega-threads (`1ytdr0v`, etc.).
- Expand golden fixture tests, cross-platform setup docs (`README.md`), and optional launch scripts (`start.ps1` / `start.sh`).

---

## 10. Confirmed Decisions & Final Preference Before Phase 1

### Confirmed
1. **Hardware:** AMD Ryzen AI Max+ 395 ("Strix Halo") 128 GB unified memory (`gfx1151`), Windows primary + Linux dual-boot, 1 node default (2-node USB4 isolated).
2. **Search Engine:** Local Docker **SearXNG** configured via gitignored `.env` (`SEARCH_BASE_URL`).
3. **Scope & Storage:** Downloads (local network NAS or local Strix Halo NVMe SSD) and inference-engine installs stay **outside** Modelinfo; reports include explicit `NAS OK` / `Local SSD` / `Local NVMe Required (SSD Streaming)` guidance.
4. **Delivery Order:** **CLI + Markdown reports first (Phases 1–4)**, followed by **Phase 5 Local Web Dashboard with a live Rendered Markdown Report Viewer**.
5. **Pre-configured Sources & Engines:** `r/StrixHalo`, `r/LocalLLaMA`, `gufo.blog`, `gufo-org/gufo`, `jaedync/crucible-strix-halo`, `strix-halo-toolboxes.com`, `radeon-arena.com/strix/leaderboard`, `hyukudan/strix-halo-engine-lab`, `strixhalo.wiki`, `Niko1221/Strata`, `halogen`, `radiance`, standard engines (`llama.cpp`, `ik_llama.cpp`, `vLLM`, `SGLang`, `Lemonade`), and curated verified thread `r/StrixHalo/comments/1ytdr0v`.
6. **File Naming:** Renamed `agent.md` → `AGENTS.md`.

### One Small Preference Before We Start Phase 1
- For **Tier 2** (turning messy unstructured Reddit comments and Discord pastes into table rows — see [Section 6](#6-two-tier-text-to-table-parsing-extraction)), which default would you like built in Phase 3?
  - **Zero-LLM Heuristic-First** (free, offline, regex/table parsers — zero API keys needed),
  - **Cloud API** (lightweight API like Gemini Flash / OpenRouter for messy prose, alongside Tier 1 zero-LLM parsers), or
  - **Both** (heuristic-first default with optional cloud API key in `.env`).
- Also let me know if you'd like Phase 1 to create your local gitignored `.env` file pre-filled with your LAN SearXNG URL (while keeping `.env.example` generic in git).
