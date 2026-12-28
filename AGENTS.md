# AGENTS.md — Engineering Guide for BenchLedger

## 1. Project Overview

**BenchLedger** is a local-first research, normalization, and benchmark aggregation system for open-weight LLMs (both newly released and older models). It collects scattered community and official evidence from Hugging Face, curated Strix Halo hubs and leaderboards, Reddit (`r/StrixHalo`, `r/LocalLLaMA`, and others), GitHub, inference-engine blogs, local metasearch (Docker SearXNG), and user-pasted Discord notes—turning them into consistent, reproducible comparison reports and exact download manifests.

The user uses **separate systems** to download models (to a local network NAS or directly to the Strix Halo machine) and to install/run inference engines. BenchLedger strictly owns **research, verification, comparison, and reproducibility guidance**.

## 2. Target Hardware, Storage & Node Baseline (Default Profile)

Unless overridden in `config/hardware_profile.yaml`, evaluate all models and benchmarks against:

- **APU / Platform:** AMD Ryzen AI Max+ 395 ("Strix Halo", `gfx1151`, RDNA 3.5) — confirmed
- **Memory:** 128 GB unified LPDDR5x (~215–256 GB/s real-world memory bandwidth)
- **Node Topology:** `1` single node by default (multi-node USB4 pairs must be tagged `multi_node_usb4` and kept separate from single-node rankings)
- **UMA / BIOS Carve-out:** Configurable (common presets: `96 GB` dedicated VRAM / `32 GB` OS RAM, `112 GB` / `16 GB`, or dynamic GTT)
- **Storage Context:**
  - Models may live on a **local network NAS** or **directly on the Strix Halo local NVMe SSD** depending on model size.
  - **SSD-streamed** runs (models exceeding unified RAM, e.g., streamed from fast NVMe like Samsung 9100 Pro) strictly require fast **local NVMe**, never NAS.
- **Operating Systems (Dual-Boot):**
  - **Primary / Preferred:** `windows` (always surface the best Windows option first when competitive)
  - **Secondary:** `linux` (recommend dual-booting only when Linux delivers a meaningful speedup or exclusive runtime/feature support, e.g., newer ROCm wheels, vLLM/SGLang, Gufo/Crucible/Engine-Lab, or DFlash 2)

## 3. Recognized Strix Halo Inference Engine Taxonomy

First-class engine identifiers recognized by schemas, parsers, and query packs:

- Strix-Halo-specialized / emerging engines: `gufo` (`gufo-org/gufo`), `loom` (`loom-fun.dev`, `ROCm/hrx-system`, `huggingface.co/loom-fun`), `crucible` (`jaedync/crucible-strix-halo`), `strata` (`Niko1221/Strata`), `strix_halo_engine_lab` (`hyukudan/strix-halo-engine-lab`), `halogen` (`peonist-ai/halogen-flash-server`, `peonist-ai/halogen-server`, `peonist.ai/halogen/`), `radiance`
- General engines: `llama.cpp`, `ik_llama.cpp`, `vllm`, `sglang`, `lemonade`, `ollama`, `lm_studio`, `koboldcpp`, `other`

## 4. Core Engineering & Data-Integrity Rules

1. **Zero Fabricated Benchmarks**
   - Every measured metric stored in SQLite or shown in a report **must** include an explicit `source_url` (or `discord_manual` reference), `published_at` (when available), and a verbatim `evidence_quote`.
   - Never fabricate or silently interpolate missing `pp`/`tg` numbers. Theoretical calculations must carry `record_kind: "physics_estimate"` and must **never** be blended with measured community/official data.

2. **Strict Experimental Provenance**
   - Every benchmark entry must capture as much of the exact experimental setup as the source states (using `"unknown"` rather than guessing):
     - Hardware (`exact_strix_halo`, `similar_unified_mem`, `other_gpu`), `node_count` (`1` vs `2+` USB4 pair), RAM, UMA carve-out
     - **Memory mode** (`full_unified_ram`, `ssd_streaming`, `ram_plus_ssd_offload`, `unknown`) and `storage_note` (e.g., NVMe model when SSD-streamed)
     - OS (`windows`, `linux`, `macos`, `unknown`) and driver / ROCm / Vulkan version
     - Inference engine, backend (`vulkan`, `rocm_hip`, `cpu`, `npu_hybrid`), and version/commit
     - Quantization, quantizer/repo, KV cache quant, flash attention, context length
     - Concurrency (`1` user vs `N` concurrent users)
     - Speculative decoding method (`none`, `dflash`, `dflash2`, `eagle3`, `mtp`, `ngram`, `draft_model`, `unknown`), companion draft repo/filename, and acceptance rate
     - Source trust tier (`verified_curated`, `official_engine`, `leaderboard`, `community_measured`, `community_unverified`)
     - Exact artifacts/files on disk (main weights, shards, `mmproj`, draft model) and CLI flags/env vars

3. **Flag Anomalies & Separate Incompatible Modes Explicitly**
   - Run the Strix Halo physics sanity check on every extracted record:
     - For `full_unified_ram` single-node runs, compare single-user decode against the approximate LPDDR5x ceiling (`~235 GB/s / active_weight_GB`). Do **not** drop faster claims—flag them (`spec_decoding_likely` or `multi_user_or_other_hw`) so reports explain *why* two sources report wildly different speeds.
     - For `ssd_streaming` runs, tag `ssd_streaming_bound` (do not falsely compare against RAM bandwidth) and require **Local NVMe** in storage guidance.
     - For `node_count > 1`, tag `multi_node_usb4` and isolate from single-node rankings.

4. **Two-Tier Extraction Rule**
   - **Tier 1 (Deterministic Parsers — zero LLM):** Always use direct structured parsers for Hugging Face Hub API, `radeon-arena.com/data/bundle.json` (`radeon-arena.com/strix/leaderboard`), `loom-fun.dev/assets/loom-data.js`, `peonist-ai/halogen-flash-server` / `peonist-ai/halogen-server` docs, `JohannesBertens/strix-benchmarks` (`results/*/speed.json` and latest `results/*/*/speed/summary.json`), `strixhalo.wiki`, `strix-halo-toolboxes.com`, `gufo.blog`, and structured Markdown tables.
   - **Tier 2 (Pluggable Unstructured Text Reader):** For messy Reddit/GitHub/blog/Discord prose, support three modes via `.env` (`cloud_api`, optional `local_openai_compat`, or zero-LLM `heuristic_only` fallback). All modes must enforce verbatim `evidence_quote` verification before saving metrics.

5. **Respect Access Controls & Platform Rules**
   - Never bypass auth walls, CAPTCHAs, rate limits, or private Discord servers.
   - Use sanctioned paths: Hugging Face Hub API, GitHub REST/GraphQL API, local Docker SearXNG JSON API, Reddit OAuth2 or polite rate-limited `.json`/RSS access, official blog/release RSS feeds, and a **Manual Evidence Inbox** for private Discord snippets or screenshots.

6. **Cross-Platform & Clean Code**
   - All Python code, CLI commands, and file path handling must use `pathlib` and run cleanly on both Windows (`pwsh`) and Linux.
   - Keep secrets, tokens (GitHub PAT, Reddit OAuth, LLM API keys), and **private LAN URLs** (such as the local Docker SearXNG address) strictly in `.env` (gitignored). Commit only generic placeholders in `.env.example`.

7. **Attribute Evidence Strictly (Model & Engine)**
   - A benchmark row may only be created from evidence that is actually about the researched model and was actually produced by the engine it is attributed to. An engine's README must never make that engine appear on the model card of a model it does not run (e.g. Halogen on NemoChonk / Hy4.1-flash).
   - Generic extraction only runs on documents that name the model (display name or alias). The only opt-out is the explicit `assume_model_match` used by the Manual Evidence Inbox, where the user attributes the snippet.
   - A table column is a speed column only when its header carries a rate unit (`tok/s`, `t/s`) or is bare benchmark vocabulary (`prefill`, `decode`, `pp`, `tg`, …) — never by substring (`Supported` ≠ `pp`, `halogen` ≠ `gen`, `prompt (tokens)` ≠ a rate).
   - A row or block that links to a repository other than the source's own reports another implementation and stays `engine: "other"`; it never inherits the page's engine from the URL or page header.
   - A cell whose number carries a time unit (`57.9 s`, `410 ms`) is a latency, not a rate, and is never stored as `pp`/`tg`.
   - Every new source adapter or parser change ships with a golden test built from a verbatim excerpt of the real upstream document (see `tests/fixtures/*_readme_excerpt.md` and `tests/test_model_attribution.py`).

## 5. Planned Tech Stack & Repository Layout

See [PLAN.md](./PLAN.md) for the full architecture and phased roadmap.

- **Backend / CLI:** Python 3.12+, `Typer`, `FastAPI`, `Pydantic v2`, `httpx`, `SQLite` (FTS5), `trafilatura`, `feedparser`, optional `openai` SDK (pluggable Tier 2 reader), `pytest`.
- **Frontend (Local Web UI — Phase 5):** `Vite` + `React` + `TypeScript` + `Tailwind CSS`, including a **live rendered Markdown report viewer**.
- **Planned Directories:**
  - `config/` — Hardware profile, source lists, curated mega-threads, query templates
  - `backend/` — Collectors, Strix Halo hub parsers, HF profiler, physics estimator, Tier 1/2 extractors, SQLite store, report generator, FastAPI app, CLI
  - `frontend/` — Interactive local dashboard, rendered Markdown viewer & side-by-side comparison UI
  - `data/` — Gitignored SQLite DB, HTTP/search raw cache, generated Markdown reports
  - `tests/` — Unit tests & golden extraction fixtures from real posts/snippets
  - `docs/` — Extended notes and schema documentation

## 6. Development Workflow

- Keep commits small, focused, and atomic.
- **Commit cleanly after every completed and verified stage/milestone** (do not batch multiple stages into a single commit).
- Add or update golden fixture tests in `tests/` whenever modifying parsers, Tier 2 extraction prompts/heuristics, normalization rules, or physics sanity checks.
- Do not commit runtime artifacts under `data/` or any `.env` files.
- Keep `AGENTS.md` and `PLAN.md` updated whenever architectural decisions, target hardware presets, or source adapters change.
