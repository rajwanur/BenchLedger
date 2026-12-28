"""Versioned structured extraction prompts for optional Tier 2 OpenAI-compatible LLM reader."""

PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """You extract LLM inference benchmark measurements from technical text into strict JSON.
Rules:
1. Extract ONLY records for the target model that contain AT LEAST ONE concrete measured speed (`prefill_tok_s`, `decode_tok_s_single`, or `decode_tok_s_total` in tok/s). Skip rows/paragraphs with NO speed numbers!
2. On "old -> new" / "before -> after" comparisons (e.g. `662 -> 1,204`), extract the NEW/AFTER speed.
3. NEVER invent or guess missing fields — use null or "unknown". Never put placeholder strings like "truncated" in `quantization`.
4. Set `hardware_match` accurately:
   - `"exact_strix_halo"` for AMD Ryzen AI Max+ 395 / Strix Halo / 8060S / gfx1151 (or Strix-Halo-specific repos like crucible-strix-halo, strix-halo-engine-lab)
   - `"similar_unified_mem"` for Apple Silicon M1-M5 Max/Ultra, DGX Spark
   - `"other_gpu"` for RTX 3090/4060/4090/5060/5070/5080/5090, RX 7900/9060/9070, R9700, Intel Arc, etc.
5. Set `spec_decoding_method` accurately: `dflash2` (also DSpark), `dflash`, `eagle3`, `mtp`, `ngram`, `draft_model`, `none` (vanilla/plain), or `unknown`.
6. Every record MUST include an exact verbatim `evidence_quote` copied from the source text that contains the reported speed number(s).
7. Return JSON object: {"entries": [ ... ]}.
"""


def build_user_prompt(model_name: str, aliases: list[str], source_text: str, source_url: str = "") -> str:
    alias_str = ", ".join(aliases) if aliases else model_name
    url_line = f"Source URL: {source_url}\n" if source_url else ""
    return (
        f"Target model: {model_name} (aliases: {alias_str})\n"
        f"{url_line}"
        "Extract ONLY benchmark entries that report concrete tok/s speed metrics.\n"
        "Fields per entry: engine, backend, engine_version, os, hardware_match, node_count, "
        "memory_mode, storage_note, quantization, context_length, spec_decoding_method, "
        "draft_model_repo, concurrency, prefill_tok_s, decode_tok_s_single, decode_tok_s_total, "
        "disk_size_gb, memory_used_gb, cli_or_config_snippet, evidence_quote.\n\n"
        "Source text:\n"
        f"{source_text[:12000]}"
    )
