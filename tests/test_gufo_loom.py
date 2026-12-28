"""Unit tests for deterministic Gufo (gufo.blog + GitHub docs) and Loom (loom-data.js + HF fallback) collectors."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx

from modelinfo.cache import DiskCache
from modelinfo.collectors.gufo_loom import (
    GUFO_BENCHMARKS_INDEX,
    GUFO_RAW_DOCS_BASE,
    LOOM_DATA_JS_URL,
    GufoCollector,
    LoomCollector,
)
from modelinfo.models import (
    EngineName,
    HardwareMatch,
    ModelArchitecture,
    ModelRecord,
    OSType,
    SpecDecodingMethod,
)


def _inkling_model() -> ModelRecord:
    return ModelRecord(
        id=1,
        hf_repo_id="thinkingmachines/Inkling-2-Mini",
        display_name="Inkling-2-Mini",
        aliases=["Inkling-2-Mini", "Inkling 2 Mini"],
        architecture=ModelArchitecture.MOE,
        total_params_b=26.39,
        active_params_b=2.97,
        native_context_len=1048576,
    )


@respx.mock
def test_gufo_collector_parses_ar_drafter_dspark_and_baseline(tmp_path: Path) -> None:
    respx.get(GUFO_BENCHMARKS_INDEX).mock(
        return_value=httpx.Response(
            200,
            text='<a href="/benchmarks/inkling-2-mini">Inkling</a><a href="/benchmarks/samples/x.webp">img</a>',
        )
    )
    respx.get(f"{GUFO_RAW_DOCS_BASE}/inkling-2-mini.md").mock(
        return_value=httpx.Response(
            200,
            text="Runs Unsloth `Inkling-2-Mini-UD-Q4_K_XL.gguf`.\n`gufo serve llm --model inkling-2-mini`\n",
        )
    )
    page_html = """
    <html><body>
      <h1>Inkling 2 Mini</h1>
      <h3>Single user, autoregressive</h3>
      <table>
        <tr><th>Depth (tokens)</th><th>Gufo prefill (tok/s)</th><th>llama.cpp prefill (tok/s)</th><th>Gain</th><th>Gufo decode (tok/s)</th><th>llama.cpp decode (tok/s)</th><th>Gain</th></tr>
        <tr><td>4,096</td><td>2663.55</td><td>275.54</td><td>+866%</td><td>48.21</td><td>21.11</td><td>+128%</td></tr>
      </table>
      <h3>Single user, drafter</h3>
      <table>
        <tr><th>Depth (tokens)</th><th>mixed prefill (tok/s)</th><th>repetitive prefill (tok/s)</th><th>mixed decode (tok/s)</th><th>repetitive decode (tok/s)</th></tr>
        <tr><td>4,096</td><td>2592.86</td><td>2587.61</td><td>69.09</td><td>75.30</td></tr>
      </table>
      <h3>Single user, DSpark</h3>
      <table>
        <tr><th>Depth (tokens)</th><th>mixed prefill (tok/s)</th><th>repetitive prefill (tok/s)</th><th>mixed decode (tok/s)</th><th>repetitive decode (tok/s)</th></tr>
        <tr><td>0</td><td>2297.69</td><td>2298.49</td><td>59.35</td><td>63.63</td></tr>
      </table>
      <h3>Loading time</h3>
      <table>
        <tr><th>Variant</th><th>Gufo (s)</th></tr>
        <tr><td>UD-Q4_K_XL</td><td>4.34</td></tr>
      </table>
    </body></html>
    """
    respx.get("https://gufo.blog/benchmarks/inkling-2-mini").mock(
        return_value=httpx.Response(200, text=page_html)
    )

    docs, entries, warns = GufoCollector(DiskCache(tmp_path / "cache")).collect(_inkling_model())
    assert not warns
    assert len(docs) == 1
    assert len(entries) == 4

    ar_gufo = next(e for e in entries if e.engine == EngineName.GUFO and e.spec_decoding_method == SpecDecodingMethod.NONE)
    assert ar_gufo.quantization == "UD-Q4_K_XL"
    assert ar_gufo.prefill_tok_s == 2663.55
    assert ar_gufo.decode_tok_s_single == 48.21
    assert ar_gufo.os == OSType.LINUX

    ar_llama = next(e for e in entries if e.engine == EngineName.LLAMA_CPP)
    assert ar_llama.decode_tok_s_single == 21.11
    assert ar_llama.prefill_tok_s == 275.54

    spec_entries = [e for e in entries if e.engine == EngineName.GUFO and e.spec_decoding_method == SpecDecodingMethod.DFLASH2]
    assert {e.decode_tok_s_single for e in spec_entries} == {69.09, 59.35}


@respx.mock
def test_loom_collector_separates_strix_halo_and_890m(tmp_path: Path) -> None:
    payload = {
        "generated": "2026-12-27",
        "models": [
            {
                "name": "Inkling-2-Mini",
                "repo": "loom-fun/unsloth-Inkling-2-Mini-loom",
                "weights": {
                    "checkpoint": {"repo": "unsloth/Inkling-2-Mini-GGUF", "quant": "UD-Q4_K_XL", "size": 17629760736},
                    "drafter": {"repo": "unsloth/Inkling-2-Mini-GGUF", "file": "dspark-Inkling-2-Mini-Q8_0.gguf"},
                },
                "serve": {"context_tokens": 262144},
                "performance": {
                    "date": "2026-12-20",
                    "llamacpp_build": "b1394",
                    "drafting": {"loom": "DSpark depth 7", "llamacpp": "draft-dspark"},
                    "source": {"device": {}},
                    "metrics": {
                        "decode": {"loom": 71.9, "llamacpp": 30.3},
                        "prefill_2k": {"loom": 2502.0, "llamacpp": 564.0},
                        "streams4": {"loom": 124.3},
                        "spec_acceptance": 0.70,
                    },
                },
            },
            {
                "name": "Inkling-2-Mini",
                "repo": "loom-fun/Inkling-2-Mini-Loom-780M-890M",
                "weights": {
                    "checkpoint": {"repo": "unsloth/Inkling-2-Mini-GGUF", "quant": "UD-Q4_K_XL", "size": 17629760736},
                },
                "performance": {
                    "date": "2026-12-14",
                    "source": {"device": {"gpu": "AMD Radeon 890M Graphics (gfx1150)", "os": "Ubuntu 26.04"}},
                    "metrics": {
                        "decode": {"loom": 27.2},
                        "prefill_2k": {"loom": 813.6},
                    },
                },
            },
        ],
    }
    respx.get(LOOM_DATA_JS_URL).mock(
        return_value=httpx.Response(200, text=f"// gen\nwindow.LOOM_DATA = {json.dumps(payload)};\n")
    )

    docs, entries, warns = LoomCollector(DiskCache(tmp_path / "cache")).collect(_inkling_model())
    assert not warns
    assert len(docs) == 2

    strix_loom = next(e for e in entries if e.engine == EngineName.LOOM and e.concurrency == 1 and e.hardware_match == HardwareMatch.EXACT_STRIX_HALO)
    assert strix_loom.decode_tok_s_single == 71.9
    assert strix_loom.prefill_tok_s == 2502.0
    assert strix_loom.quantization == "UD-Q4_K_XL"
    assert strix_loom.spec_decoding_method == SpecDecodingMethod.DFLASH2
    assert strix_loom.source_url == "https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom"

    s4 = next(e for e in entries if e.engine == EngineName.LOOM and e.concurrency == 4)
    assert s4.decode_tok_s_total == 124.3

    llama_base = next(e for e in entries if e.engine == EngineName.LLAMA_CPP)
    assert llama_base.decode_tok_s_single == 30.3
    assert llama_base.prefill_tok_s == 564.0
    assert llama_base.engine_version == "b1394"

    other_loom = next(e for e in entries if e.engine == EngineName.LOOM and e.hardware_match == HardwareMatch.OTHER_GPU)
    assert other_loom.decode_tok_s_single == 27.2


@respx.mock
def test_loom_collector_hf_fallback_when_not_in_loom_data(tmp_path: Path) -> None:
    respx.get(LOOM_DATA_JS_URL).mock(
        return_value=httpx.Response(200, text="window.LOOM_DATA = {\"models\": []};")
    )
    respx.get("https://huggingface.co/api/models").mock(
        return_value=httpx.Response(200, json=[{"id": "loom-fun/unsloth-Inkling-2-Mini-loom"}])
    )
    respx.get("https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom/raw/main/README.md").mock(
        return_value=httpx.Response(200, text="# Inkling-2-Mini Loom\ndecode 71.9 tok/s")
    )
    docs, entries, warns = LoomCollector(DiskCache(tmp_path / "cache")).collect(_inkling_model())
    assert not warns
    assert len(entries) == 0
    assert len(docs) == 1
    assert docs[0].url == "https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom"
