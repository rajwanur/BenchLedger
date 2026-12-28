"""Unit tests for HalogenCollector, RadeonArenaCollector, and Windows OS detection."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from modelinfo.cache import DiskCache
from modelinfo.collectors.halogen_arena import HalogenCollector, RadeonArenaCollector
from modelinfo.extractor.patterns import detect_os
from modelinfo.models import (
    EngineName,
    HardwareMatch,
    ModelRecord,
    OSType,
    SourceTrustTier,
    SpecDecodingMethod,
)

INKLING_MD = """# Inkling-2-Mini preview

```bash
hf download peonist-ai/halogen-inkling-2-mini --local-dir ~/halogen-models
podman run --rm -p 8731:8731 ghcr.io/peonist-ai/halogen-flash-server:0.20.7-inkling-preview
```

The download is about 19 GB: the converted weights, the vision tower, the draft head and the tokenizer.

## Speed

Measured on Strix Halo (Ryzen AI Max+ 395, 128 GB):

| | tokens/s |
|---|---|
| decode, greedy (`temperature` 0), short prompt | ~54 |
| decode, greedy, 32k context | ~43-48 |
| decode, sampled (what a request with no temperature gets), mean of twelve prompts | ~53-59 |
| sampled, by kind of reply: code, summaries, step-by-step reasoning | ~65-70 |
| four requests at once, total | ~96 |
| eight requests at once, total | ~127 |
| prefill, 1.3k to 37k prompt | ~1,850-2,150 |

Up to 1,048,576 tokens of context.
"""

ARENA_BUNDLE = {
    "version": 2,
    "records": {
        "strix": [
            {
                "file": "results/strix/inkling-2-mini-ud-q4-k-xl-strata.json",
                "model": {
                    "name": "Inkling-2-Mini",
                    "source": "unsloth/Inkling-2-Mini-GGUF",
                    "quantization": "UD-Q4_K_XL",
                },
                "launch": {
                    "runtime": "strata",
                    "backend": "ROCm/HIP (Strata engine)",
                    "image": "ghcr.io/niko1221/strata:0.2.22-rocm-gfx1151",
                    "topology": {"node_count": 1},
                },
                "data": {
                    "generated_at": "2026-12-26T18:00:00Z",
                    "measurements": [
                        {
                            "depth": 0,
                            "concurrency": 1,
                            "pp": 512,
                            "prefill_toks_per_s": 741.98,
                            "decode_toks_per_s_per_req": 33.47,
                            "prompt_tokens": 713,
                        }
                    ],
                },
            },
            {
                "file": "results/strix/inkling-2-mini-ud-q4-k-m-dspark-llamacpp-chat512-halo.json",
                "model": {
                    "name": "Inkling-2-Mini",
                    "source": "unsloth/Inkling-2-Mini-GGUF",
                    "quantization": "UD-Q4_K_M + DSpark",
                    "spec_args": "-md /models/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark",
                    "draft": {"path": "/models/dspark-Inkling-2-Mini-Q8_0.gguf"},
                },
                "launch": {
                    "runtime": "llamacpp",
                    "backend": "ROCm/HIP",
                    "image": "ghcr.io/radeon-arena/halo-llamacpp:latest",
                    "topology": {"node_count": 1},
                },
                "data": {
                    "generated_at": "2026-12-26T18:00:00Z",
                    "measurements": [
                        {
                            "depth": 0,
                            "concurrency": 1,
                            "decode_toks_per_s_per_req": 43.55,
                            "prompt_tokens": 61,
                            "acceptance": {"rate": 0.461},
                        }
                    ],
                },
            },
            {
                "file": "results/strix/inkling-2-mini-ud-iq1-s-strata.json",
                "model": {
                    "name": "Inkling-2-Mini",
                    "source": "unsloth/Inkling-2-Mini-GGUF",
                    "quantization": "UD-IQ1_S",
                },
                "launch": {"runtime": "strata", "backend": "ROCm/HIP"},
                "data": {"measurements": [{"depth": 0, "concurrency": 1, "decode_toks_per_s_per_req": 40.0}]},
            },
        ]
    },
}


def test_halogen_collector_inkling_preview(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "inkling-preview.md" in str(request.url):
            return httpx.Response(200, text=INKLING_MD)
        return httpx.Response(404)

    cache = DiskCache(tmp_path / "cache")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    model = ModelRecord(id=1, hf_repo_id="thinkingmachines/Inkling-2-Mini", display_name="Inkling-2-Mini")

    docs, entries, warns = HalogenCollector(cache=cache, client=client).collect(model)
    assert not warns
    assert len(docs) == 1
    assert len(entries) == 5

    single = [e for e in entries if e.concurrency == 1]
    assert {e.decode_tok_s_single for e in single} == {54.0, 56.0, 67.5}
    assert all(e.prefill_tok_s == 2000.0 for e in single)
    assert all(e.engine == EngineName.HALOGEN for e in entries)
    assert all(e.disk_size_gb == 19.0 for e in entries)
    assert all(e.spec_decoding_method == SpecDecodingMethod.DRAFT_MODEL for e in entries)
    assert all(e.source_trust_tier == SourceTrustTier.OFFICIAL_ENGINE for e in entries)

    multi = {e.concurrency: e.decode_tok_s_total for e in entries if (e.concurrency or 1) > 1}
    assert multi == {4: 96.0, 8: 127.0}

    other = ModelRecord(id=2, hf_repo_id="foo/Bar-7B", display_name="Bar-7B")
    o_docs, o_entries, _ = HalogenCollector(cache=cache, client=client).collect(other)
    assert o_docs == []
    assert o_entries == []


def test_radeon_arena_collector_strix_records(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=json.dumps(ARENA_BUNDLE))

    cache = DiskCache(tmp_path / "cache")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    model = ModelRecord(id=1, hf_repo_id="thinkingmachines/Inkling-2-Mini", display_name="Inkling-2-Mini")

    docs, entries, warns = RadeonArenaCollector(cache=cache, client=client).collect(model)
    assert not warns
    assert len(docs) == 1
    # UD-IQ1_S should be skipped since higher quants exist
    assert len(entries) == 2

    strata = next(e for e in entries if e.engine == EngineName.STRATA)
    assert strata.quantization == "UD-Q4_K_XL"
    assert strata.prefill_tok_s == 742.0
    assert strata.decode_tok_s_single == 33.47
    assert strata.hardware_match == HardwareMatch.EXACT_STRIX_HALO
    assert strata.source_trust_tier == SourceTrustTier.LEADERBOARD
    assert strata.spec_decoding_method == SpecDecodingMethod.NONE

    llama = next(e for e in entries if e.engine == EngineName.LLAMA_CPP)
    assert llama.spec_decoding_method == SpecDecodingMethod.DFLASH2
    assert llama.acceptance_rate == 0.461
    assert llama.draft_model_file == "dspark-Inkling-2-Mini-Q8_0.gguf"

    other = ModelRecord(id=2, hf_repo_id="foo/Other-8B", display_name="Other-8B")
    o_docs, o_entries, _ = RadeonArenaCollector(cache=cache, client=client).collect(other)
    assert o_docs == []
    assert o_entries == []


def test_detect_os_windows_markers() -> None:
    assert detect_os("Tested on Win11 Adrenalin 26.x with Vulkan") == OSType.WINDOWS
    assert detect_os("llama-server.exe -ngl 99") == OSType.WINDOWS
    assert detect_os("Using DirectML backend on Ryzen AI Max") == OSType.WINDOWS
    assert detect_os("Set Variable Graphics Memory to 96GB") == OSType.WINDOWS
    assert detect_os("Ubuntu 26.04 ROCm 7.14") == OSType.LINUX
