"""Versioned structured extraction prompts for optional Tier 2 OpenAI-compatible LLM reader."""

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You extract LLM inference benchmark claims from text into strict JSON.
Rules:
1. Extract ONLY metrics explicitly stated in the text for the target model.
2. NEVER guess or invent missing numbers or fields — use null or "unknown".
3. Every item MUST include an exact verbatim `evidence_quote` copied from the source text containing the reported speed numbers.
4. Distinguish speculative decoding (`none`, `dflash`, `dflash2`, `eagle3`, `mtp`, `ngram`, `draft_model`, `unknown`), memory mode (`full_unified_ram`, `ssd_streaming`, `ram_plus_ssd_offload`, `unknown`), OS (`windows`, `linux`, `macos`, `unknown`), and `node_count` (1 vs 2+ USB4 pair).
5. Return JSON: {"entries": [ ... ]} matching the requested field names.
"""


def build_user_prompt(model_name: str, aliases: list[str], source_text: str) -> str:
    alias_str = ", ".join(aliases) if aliases else model_name
    return (
        f"Target model: {model_name} (aliases: {alias_str})\n"
        "Extract benchmark records as JSON object {\"entries\": [...]}.\n"
        "Fields per entry: engine, backend, engine_version, os, hardware_match, node_count, "
        "memory_mode, storage_note, quantization, context_length, spec_decoding_method, "
        "draft_model_repo, concurrency, prefill_tok_s, decode_tok_s_single, decode_tok_s_total, "
        "disk_size_gb, memory_used_gb, cli_or_config_snippet, evidence_quote.\n\n"
        "Source text:\n"
        f"{source_text[:12000]}"
    )
