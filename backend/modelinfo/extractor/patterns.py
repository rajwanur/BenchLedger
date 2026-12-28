"""Shared parsing helpers for engine, backend, OS, quant, spec decoding, memory mode, and numbers."""

from __future__ import annotations

import re

from modelinfo.models import (
    BackendType,
    EngineName,
    HardwareMatch,
    MemoryMode,
    OSType,
    SpecDecodingMethod,
)

ENGINE_PATTERNS: list[tuple[re.Pattern[str], EngineName]] = [
    (re.compile(r"\bstrix[-_\s]?halo[-_\s]?engine[-_\s]?lab\b|\bengine[-_\s]?lab\b", re.I), EngineName.STRIX_HALO_ENGINE_LAB),
    (re.compile(r"\bik[-_\s]?llama\.cpp\b|\bik_llama\b", re.I), EngineName.IK_LLAMA_CPP),
    (re.compile(r"\bllama\.cpp\b|\bllama[-_\s]?(?:server|bench)\b", re.I), EngineName.LLAMA_CPP),
    (re.compile(r"\bgufo\b", re.I), EngineName.GUFO),
    (re.compile(r"\bcrucible\b", re.I), EngineName.CRUCIBLE),
    (re.compile(r"\bstrata\b", re.I), EngineName.STRATA),
    (re.compile(r"\bhalogen\b", re.I), EngineName.HALOGEN),
    (re.compile(r"\bradiance\b", re.I), EngineName.RADIANCE),
    (re.compile(r"\bvllm\b", re.I), EngineName.VLLM),
    (re.compile(r"\bsglang\b", re.I), EngineName.SGLANG),
    (re.compile(r"\blemonade\b", re.I), EngineName.LEMONADE),
    (re.compile(r"\bollama\b", re.I), EngineName.OLLAMA),
    (re.compile(r"\blm[-_\s]?studio\b", re.I), EngineName.LM_STUDIO),
    (re.compile(r"\bkoboldcpp\b", re.I), EngineName.KOBOLDCPP),
]

QUANT_RE = re.compile(
    r"\b(UD-IQ\d_[A-Z0-9]+|UD-Q\d_K(?:_[A-Z0-9]+)?|IQ\d_[A-Z0-9]+|Q\d_K(?:_[A-Z0-9]+)?|Q\d_[01]|MXFP4|NVFP4|FP8|BF16|FP16|AWQ|GPTQ|EXL2)\b",
    re.I,
)
BIT_QUANT_RE = re.compile(r"\b(2|3|4|5|6|8)[-\s]?bit\b", re.I)

NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")
CONTEXT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*([kK])\b|\b(ctx|context)\s*[:=]?\s*(\d{3,7})\b", re.I)
CONCURRENCY_RE = re.compile(r"\b(\d+)\s*(?:concurrent\s*)?(?:users?|reqs?|requests?|streams?|slots?)\b", re.I)


def detect_engine(text: str) -> EngineName:
    for pattern, engine in ENGINE_PATTERNS:
        if pattern.search(text):
            return engine
    return EngineName.OTHER


def detect_backend(text: str) -> BackendType:
    lower = text.lower()
    if re.search(r"\brocm\b|\bhip\b|\bhipblas\b", lower):
        return BackendType.ROCM_HIP
    if re.search(r"\bvulkan\b|\bradv\b|\bamdvlk\b", lower):
        return BackendType.VULKAN
    if re.search(r"\bnpu\b", lower):
        return BackendType.NPU_HYBRID
    if re.search(r"\bcpu[-_\s]?only\b|\bavx\b", lower):
        return BackendType.CPU
    return BackendType.UNKNOWN


def detect_os(text: str) -> OSType:
    lower = text.lower()
    if re.search(r"\bwin(?:dows)?\s*(?:10|11)?\b", lower):
        return OSType.WINDOWS
    if re.search(r"\blinux\b|\bubuntu\b|\bfedora\b|\barch\b|\bnixos\b|\bcachyos\b|\bbazzite\b", lower):
        return OSType.LINUX
    if re.search(r"\bmac(?:os)?\b|\bmlx\b|\bapple silicon\b", lower):
        return OSType.MACOS
    return OSType.UNKNOWN


def detect_quant(text: str) -> str | None:
    match = QUANT_RE.search(text)
    if match:
        return match.group(1).upper()
    bit_match = BIT_QUANT_RE.search(text)
    if bit_match:
        return f"Q{bit_match.group(1)}"
    return None


def detect_spec_decoding(text: str) -> SpecDecodingMethod:
    lower = text.lower()
    if re.search(r"\bdflash[\s\-_]*2\b", lower):
        return SpecDecodingMethod.DFLASH2
    if re.search(r"\bdflash\b", lower):
        return SpecDecodingMethod.DFLASH
    if re.search(r"\beagle[\s\-_]*3?\b", lower):
        return SpecDecodingMethod.EAGLE3
    if re.search(r"\bmtp\b|multi[-_\s]?token prediction", lower):
        return SpecDecodingMethod.MTP
    if re.search(r"\bngram\b", lower):
        return SpecDecodingMethod.NGRAM
    if re.search(r"\bdraft[-_\s]?model\b|\bspec(?:ulative)?\s+decod", lower):
        return SpecDecodingMethod.DRAFT_MODEL
    if re.search(r"\bvanilla\b|\bno[-_\s]?spec\b|\bwithout[-_\s]?spec\b", lower):
        return SpecDecodingMethod.NONE
    return SpecDecodingMethod.UNKNOWN


def detect_memory_mode(text: str) -> MemoryMode:
    lower = text.lower()
    if re.search(r"\bssd[\s\-_]*stream|\bnvme[\s\-_]*stream|\bstream(?:ed|ing)?\s+(?:from|off)\s+(?:ssd|nvme)|\bsamsung\s*9100\b", lower):
        return MemoryMode.SSD_STREAMING
    if re.search(r"\boffload\b.*\bssd\b|\bpartial\s+offload\b", lower):
        return MemoryMode.RAM_PLUS_SSD_OFFLOAD
    if re.search(r"\bfull\s+ram\b|\bin[-_\s]?memory\b|\bunified\s+ram\b", lower):
        return MemoryMode.FULL_UNIFIED_RAM
    return MemoryMode.UNKNOWN


def detect_node_count(text: str) -> int:
    lower = text.lower()
    if re.search(r"\b2\s*x\s*strix\b|\b2[\s\-_]*nodes?\b|\btwo[\s\-_]*nodes?\b|\busb4\s+pair\b|\bdual\s+strix\b", lower):
        return 2
    return 1


def detect_hardware_match(text: str) -> HardwareMatch:
    lower = text.lower()
    if re.search(r"\bstrix\s*halo\b|\bmax\+?\s*395\b|\bgfx1151\b|\b8060s\b|\b395\b", lower):
        return HardwareMatch.EXACT_STRIX_HALO
    if re.search(r"\bmac\s*studio\b|\bm[1234]\s*(?:max|ultra)\b|\bdgx\s*spark\b", lower):
        return HardwareMatch.SIMILAR_UNIFIED_MEM
    if re.search(r"\brtx\s*(?:3090|4090|5090|6000)\b|\brx\s*(?:7900|9070)\b|\bh100\b|\ba100\b", lower):
        return HardwareMatch.OTHER_GPU
    return HardwareMatch.UNKNOWN


def detect_storage_note(text: str) -> str | None:
    match = re.search(r"(samsung\s*9100(?:\s*pro)?(?:\s*\d+\s*tb)?|[a-z0-9\s-]{0,20}nvme\s*(?:ssd|gen\s*5)?)", text, re.I)
    if match:
        note = match.group(1).strip()
        if len(note) >= 4:
            return note
    return None


def detect_context_len(text: str) -> int | None:
    for match in CONTEXT_RE.finditer(text):
        if match.group(1):
            val = float(match.group(1))
            if 1 <= val <= 1024:
                return int(val * 1024)
        elif match.group(4):
            return int(match.group(4))
    return None


def detect_concurrency(text: str) -> int | None:
    match = CONCURRENCY_RE.search(text)
    if match:
        val = int(match.group(1))
        if 1 <= val <= 512:
            return val
    return None


def parse_first_float(text: str) -> float | None:
    match = NUM_RE.search(text.replace(",", ""))
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None
