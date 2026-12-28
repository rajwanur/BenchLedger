"""Tests for Hugging Face Hub ground-truth profiler using respx mocks."""

from __future__ import annotations

import httpx
import respx

from modelinfo.hf_profiler import HFProfiler, group_gguf_shards, parse_model_config, parse_quant_label
from modelinfo.models import ArtifactType, ModelArchitecture

GIB = 1024**3


def test_parse_quant_label() -> None:
    assert parse_quant_label("Model-UD-Q4_K_XL.gguf") == "UD-Q4_K_XL"
    assert parse_quant_label("Model-IQ4_XS-00001-of-00002.gguf") == "IQ4_XS"
    assert parse_quant_label("Model-Q8_0.gguf") == "Q8_0"
    assert parse_quant_label("org/Model-MXFP4") == "MXFP4"
    assert parse_quant_label("readme.md") is None


def test_group_gguf_shards_and_mmproj() -> None:
    siblings = [
        {"rfilename": "Big-Q4_K_M-00001-of-00003.gguf", "size": 10 * GIB},
        {"rfilename": "Big-Q4_K_M-00002-of-00003.gguf", "size": 10 * GIB},
        {"rfilename": "Big-Q4_K_M-00003-of-00003.gguf", "size": 5 * GIB},
        {"rfilename": "mmproj-F16.gguf", "size": 1 * GIB},
    ]
    artifacts = group_gguf_shards("unsloth/Big-GGUF", siblings, quantizer="unsloth")
    assert len(artifacts) == 2

    mmproj = next(a for a in artifacts if a.artifact_type == ArtifactType.MMPROJ)
    assert mmproj.disk_size_gb == 1.0

    sharded = next(a for a in artifacts if a.artifact_type == ArtifactType.SHARD)
    assert sharded.shard_count == 3
    assert sharded.disk_size_gb == 25.0
    assert sharded.quantization == "Q4_K_M"
    assert len(sharded.filenames) == 3


def test_parse_model_config_dense_and_moe() -> None:
    dense = parse_model_config(
        "Qwen/Qwen2.5-32B-Instruct",
        {"safetensors": {"total": 32_500_000_000}, "tags": ["license:apache-2.0"], "createdAt": "2024-09-18T00:00:00Z"},
        {
            "num_hidden_layers": 64,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "hidden_size": 5120,
            "max_position_embeddings": 32768,
        },
    )
    assert dense.architecture == ModelArchitecture.DENSE
    assert dense.total_params_b == 32.5
    assert dense.active_params_b == 32.5
    assert dense.head_dim == 128
    assert dense.license == "apache-2.0"

    moe = parse_model_config(
        "Qwen/Qwen3-30B-A3B",
        {"safetensors": {"total": 30_500_000_000}},
        {
            "num_hidden_layers": 48,
            "num_local_experts": 128,
            "num_experts_per_tok": 8,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
        },
    )
    assert moe.architecture == ModelArchitecture.MOE
    assert moe.total_params_b == 30.5
    assert moe.active_params_b == 3.0


@respx.mock
def test_profile_model_discovers_quants_and_dflash_draft() -> None:
    respx.get("https://huggingface.co/api/models/org/Demo-30B-Instruct").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "org/Demo-30B-Instruct",
                "safetensors": {"total": 30_000_000_000},
                "siblings": [{"rfilename": "model.safetensors", "size": 56 * GIB}],
                "createdAt": "2026-11-01T10:00:00Z",
                "tags": ["license:mit"],
            },
        )
    )
    respx.get("https://huggingface.co/org/Demo-30B-Instruct/raw/main/config.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "num_hidden_layers": 64,
                "num_attention_heads": 40,
                "num_key_value_heads": 8,
                "hidden_size": 5120,
                "max_position_embeddings": 131072,
            },
        )
    )
    respx.get("https://huggingface.co/api/models", params={"search": "Demo-30B-Instruct GGUF", "limit": 25, "sort": "downloads", "direction": -1}).mock(
        return_value=httpx.Response(200, json=[{"id": "unsloth/Demo-30B-Instruct-GGUF"}])
    )
    respx.get("https://huggingface.co/api/models/unsloth/Demo-30B-Instruct-GGUF").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "unsloth/Demo-30B-Instruct-GGUF",
                "siblings": [
                    {"rfilename": "Demo-30B-Instruct-UD-Q4_K_XL.gguf", "size": 18 * GIB},
                    {"rfilename": "mmproj-F16.gguf", "size": 1 * GIB},
                ],
            },
        )
    )
    respx.get("https://huggingface.co/api/models", params={"search": "Demo-30B dflash", "limit": 8, "sort": "downloads", "direction": -1}).mock(
        return_value=httpx.Response(200, json=[{"id": "z-lab/Demo-30B-DFlash2-GGUF"}])
    )
    respx.get("https://huggingface.co/api/models/z-lab/Demo-30B-DFlash2-GGUF").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "z-lab/Demo-30B-DFlash2-GGUF",
                "siblings": [{"rfilename": "Demo-30B-DFlash2-Q8_0.gguf", "size": 1 * GIB}],
            },
        )
    )
    respx.get("https://huggingface.co/api/models", params={"search": "Demo-30B eagle", "limit": 8, "sort": "downloads", "direction": -1}).mock(
        return_value=httpx.Response(200, json=[])
    )

    with HFProfiler() as profiler:
        result = profiler.profile_model("org/Demo-30B-Instruct", quantizers=["unsloth"])

    assert result.model.architecture == ModelArchitecture.DENSE
    assert result.model.total_params_b == 30.0
    assert any(a.quantization == "UD-Q4_K_XL" and a.disk_size_gb == 18.0 for a in result.artifacts)
    assert any(a.artifact_type == ArtifactType.MMPROJ for a in result.artifacts)
    assert any(a.artifact_type == ArtifactType.SPEC_DRAFT and "DFlash2" in a.hf_repo_id for a in result.artifacts)


@respx.mock
def test_resolve_repo_id_picks_canonical_base_over_unsloth_gguf() -> None:
    respx.get("https://huggingface.co/api/models").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "unsloth/Inkling-2-Mini-GGUF",
                    "downloads": 9_000_000,
                    "tags": ["gguf", "base_model:quantized:thinkingmachines/Inkling-2-Mini"],
                },
                {
                    "id": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
                    "downloads": 6_000_000,
                    "tags": ["gguf", "base_model:thinkingmachines/Inkling-2-Mini"],
                },
                {
                    "id": "thinkingmachines/Inkling-2-Mini",
                    "downloads": 500_000,
                    "tags": ["safetensors", "license:apache-2.0"],
                },
            ],
        )
    )
    with HFProfiler() as profiler:
        assert profiler.resolve_repo_id("inkling 2 mini") == "thinkingmachines/Inkling-2-Mini"


def test_group_gguf_classifies_dspark_and_imatrix_as_auxiliary() -> None:
    siblings = [
        {"rfilename": "dspark-Inkling-2-Mini-Q8_0.gguf", "size": int(0.47 * GIB)},
        {"rfilename": "imatrix.gguf", "size": int(0.08 * GIB)},
        {"rfilename": "mmproj-Inkling-2-Mini-BF16.gguf", "size": int(0.60 * GIB)},
        {"rfilename": "Inkling-2-Mini-UD-Q4_K_XL.gguf", "size": 17 * GIB},
    ]
    artifacts = group_gguf_shards("unsloth/Inkling-2-Mini-GGUF", siblings, quantizer="unsloth")
    by_name = {a.filename: a for a in artifacts}
    assert by_name["dspark-Inkling-2-Mini-Q8_0.gguf"].artifact_type == ArtifactType.SPEC_DRAFT
    assert by_name["imatrix.gguf"].artifact_type == ArtifactType.OTHER
    assert by_name["mmproj-Inkling-2-Mini-BF16.gguf"].artifact_type == ArtifactType.MMPROJ
    assert by_name["Inkling-2-Mini-UD-Q4_K_XL.gguf"].artifact_type == ArtifactType.WEIGHTS
