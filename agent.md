# agent.md — Engineering Guide for Modelinfo

## 1. Project Overview

**Modelinfo** is a local-first research, normalization, and benchmark aggregation system for open-weight LLMs (both newly released and older models). It collects scattered community and official evidence from Hugging Face, Reddit, GitHub, inference-engine blogs, local metasearch (Docker SearXNG), and user-pasted Discord notes—turning them into consistent, reproducible comparison reports and exact download manifests.

The user uses **other tools** to actually download and run models; Modelinfo strictly owns **research, verification, comparison, and reproducibility guidance**.

## 2. Target Hardware Baseline (Default Profile)

Unless overridden in `config/hardware_profile.yaml`, evaluate all models and benchmarks against:

- **APU / Platform:** AMD Ryzen AI Max+ 395 ("Strix Halo", `gfx1151`, RDNA 3.5)
- **Memory:** 128 GB unified LPDDR5x (~215–256 GB/s real-world memory bandwidth)
- **UMA / BIOS Carve-out:** Configurable (common presets: `96 GB` dedicated VRAM / `32 GB` OS RAM, `112 GB` / `16 GB`, or dynamic GTT)
- **Operating Systems (Dual-Boot):**
  - **Primary / Preferred:** `windows` (always surface the best Windows option first when competitive)
  - **Secondary:** `linux` (recommend dual-booting only when Linux delivers a meaningful speedup or exclusive runtime/feature support, e.g., newer ROCm wheels, vLLM/SGLang, or DFlash 2)

## 3. Core Engineering & Data-Integrity Rules

1. **Zero Fabricated Benchmarks**
   - Every measured metric stored in SQLite or shown in a report **must** include an explicit `source_url` (or `discord_manual` reference), `published_at` (when available), and a verbatim `evidence_quote`.
   - Never fabricate or silently interpolate missing `pp`/`tg` numbers. Theoretical calculations must carry `record_kind: "physics_estimate"` and must **never** be blended with measured community/official data.

2. **Strict Experimental Provenance**
   - Every benchmark entry must capture as much of the exact experimental setup as the source states (using `"unknown"` rather than guessing):
     - Hardware (`exact_strix_halo`, `similar_unified_mem`, `other_gpu`), RAM, UMA carve-out
     - OS (`windows`, `linux`, `macos`, `unknown`) and driver / ROCm / Vulkan version
     - Inference engine (`llama.cpp`, `vllm`, `sglang`, `lemonade`, `ik_llama.cpp`, `ollama`, `lm_studio`, etc.), backend (`vulkan`, `rocm_hip`, `cpu`, `npu_hybrid`), and version/commit
     - Quantization, quantizer/repo, KV cache quant, flash attention, context length
     - Concurrency (`1` user vs `N` concurrent users)
     - Speculative decoding method (`none`, `dflash`, `dflash2`, `eagle3`, `mtp`, `ngram`, `draft_model`, `unknown`), companion draft repo/filename, and acceptance rate
     - Exact artifacts/files on disk (main weights, shards, `mmproj`, draft model) and CLI flags/env vars

3. **Flag Anomalies Explicitly**
   - Run the Strix Halo memory-bandwidth physics sanity check on every extracted record. If a single-user decode claim exceeds the approximate bandwidth ceiling (`~235 GB/s / active_weight_GB`), do **not** drop it—flag it (`spec_decoding_likely` or `multi_user_or_other_hw`) so reports transparently explain *why* two sources report wildly different speeds.

4. **Respect Access Controls & Platform Rules**
   - Never bypass auth walls, CAPTCHAs, rate limits, or private Discord servers.
   - Use sanctioned paths: Hugging Face Hub API, GitHub REST/GraphQL API, local Docker SearXNG JSON API, Reddit OAuth2 or polite rate-limited `.json`/RSS access, official blog/release RSS feeds, and a **Manual Evidence Inbox** for private Discord snippets or screenshots.

5. **Cross-Platform & Clean Code**
   - All Python code, CLI commands, and file path handling must use `pathlib` and run cleanly on both Windows (`pwsh`) and Linux.
   - Keep secrets, tokens (GitHub PAT, Reddit OAuth, LLM API keys), and local SearXNG URLs/credentials strictly in `.env` (gitignored). Commit only `.env.example`.

## 4. Planned Tech Stack & Repository Layout

See [PLAN.md](./PLAN.md) for the full architecture and phased roadmap.

- **Backend / CLI:** Python 3.12+, `Typer`, `FastAPI`, `Pydantic v2`, `httpx`, `SQLite` (FTS5), `trafilatura`, `openai` SDK (OpenAI-compatible client supporting both local Strix Halo LLMs and cloud providers), `pytest`.
- **Frontend (Local Web UI):** `Vite` + `React` + `TypeScript` + `Tailwind CSS`.
- **Planned Directories:**
  - `config/` — Hardware profile, source lists, query templates
  - `backend/` — Collectors, HF profiler, physics estimator, LLM extractor, SQLite store, report generator, FastAPI app, CLI
  - `frontend/` — Interactive local dashboard & side-by-side comparison UI
  - `data/` — Gitignored SQLite DB, HTTP/search raw cache, generated Markdown reports
  - `tests/` — Unit tests & golden extraction fixtures from real posts/snippets
  - `docs/` — Extended notes and schema documentation

## 5. Development Workflow

- Keep commits small, focused, and atomic.
- Add or update golden fixture tests in `tests/` whenever modifying the LLM extraction prompt, normalization rules, or physics sanity checks.
- Do not commit runtime artifacts under `data/` or any `.env` files.
- Keep `agent.md` and `PLAN.md` updated whenever architectural decisions, target hardware presets, or source adapters change.
- For this repo initialization phase, no application source code is implemented until the plan in `PLAN.md` is reviewed and confirmed.
