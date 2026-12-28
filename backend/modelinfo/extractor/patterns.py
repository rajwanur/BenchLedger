"""Shared parsing helpers for engine, backend, OS, quant, spec decoding, memory mode, and URL context."""

from __future__ import annotations

import re

from modelinfo.models import (
    BackendType,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelRecord,
    OSType,
    SpecDecodingMethod,
)

ENGINE_PATTERNS: list[tuple[re.Pattern[str], EngineName]] = [
    (re.compile(r"\bstrix[-_\s]?halo[-_\s]?engine[-_\s]?lab\b|\bengine[-_\s]?lab\b", re.I), EngineName.STRIX_HALO_ENGINE_LAB),
    (re.compile(r"\bik[-_\s]?llama\.cpp\b|\bik_llama\b", re.I), EngineName.IK_LLAMA_CPP),
    (re.compile(r"\bllama\.cpp\b|\bllama[-_\s]?(?:server|bench)\b", re.I), EngineName.LLAMA_CPP),
    (re.compile(r"\bgufo\b", re.I), EngineName.GUFO),
    (re.compile(r"\bloom\b|\bhrx[-_]?loom\b|\bloom[-_]?serve\b", re.I), EngineName.LOOM),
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

_URL_ENGINE_MAP: tuple[tuple[str, EngineName], ...] = (
    ("crucible-strix-halo", EngineName.CRUCIBLE),
    ("strix-halo-engine-lab", EngineName.STRIX_HALO_ENGINE_LAB),
    ("niko1221/strata", EngineName.STRATA),
    ("/strata/", EngineName.STRATA),
    ("gufo-org/gufo", EngineName.GUFO),
    ("gufo.blog", EngineName.GUFO),
    ("loom-fun.dev", EngineName.LOOM),
    ("huggingface.co/loom-fun", EngineName.LOOM),
    ("rocm/hrx-system", EngineName.LOOM),
    ("peonist-ai/halogen", EngineName.HALOGEN),
    ("peonist.ai/halogen", EngineName.HALOGEN),
    ("ggml-org/llama.cpp", EngineName.LLAMA_CPP),
    ("ik_llama.cpp", EngineName.IK_LLAMA_CPP),
    ("vllm-project/vllm", EngineName.VLLM),
    ("sgl-project/sglang", EngineName.SGLANG),
    ("lemonade-sdk/lemonade", EngineName.LEMONADE),
)

_URL_STRIX_HALO_MARKERS: tuple[str, ...] = (
    "crucible-strix-halo",
    "strix-halo-engine-lab",
    "radeon-arena.com/strix",
    "strixhalo.wiki",
    "strix-halo-toolboxes.com",
    "r/strixhalo",
    "gufo.blog",
    "gufo-org/gufo",
    "loom-fun.dev",
    "huggingface.co/loom-fun",
    "peonist-ai/halogen",
    "peonist.ai/halogen",
)

QUANT_RE = re.compile(
    r"\b(UD-IQ\d_[A-Z0-9]+|UD-Q\d_K(?:_[A-Z0-9]+)?|IQ\d_[A-Z0-9]+|Q\d_K(?:_[A-Z0-9]+)?|Q\d_[01]|Q8_XL|EXL3(?:\s+`?\d+(?:\.\d+)?`?(?:\s*(?:SAGE|bpw))?)?|SQ-\d+|MXFP4|NVFP4|FP8|BF16|FP16|AWQ|GPTQ|EXL2)\b",
    re.I,
)
BIT_QUANT_RE = re.compile(r"\b(2|3|4|5|6|8)[-\s]?bit\b", re.I)

NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")
# A cell whose number carries a time unit ("57.9 s", "410 ms") is a latency, not a rate, whatever its header says.
_LATENCY_CELL_RE = re.compile(r"\d\s*(?:milliseconds?|ms|minutes?|mins?|seconds?|secs?|s)\b", re.I)
_RATE_CELL_RE = re.compile(r"\d\s*(?:tok(?:en)?s?|t)\s*(?:/\s*s|per\s+second)\b", re.I)
CONTEXT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*([kK])\b|\b(ctx|context)\s*[:=]?\s*(\d{3,7})\b", re.I)
CONCURRENCY_RE = re.compile(r"\b(\d+)\s*(?:concurrent\s*)?(?:users?|reqs?|requests?|streams?|slots?)\b", re.I)

_OTHER_GPU_RE = re.compile(
    r"\brtx\s*\d{3,4}(?:\s*ti|\s*pro)?\b|\bgtx\s*\d{3,4}\b|\btesla\s*[pvta]\d+\b"
    r"|\brx\s*[6789]\d{3}(?:\s*xt|\s*xtx)?\b|\br9700\b|\bintel\s*arc\b|\barc\s*pro\b|\bb70\b"
    r"|\b(?:780m|890m|gfx1150|gfx1103|gfx1201)\b"
    r"|\b(?:5060|5070|5080|5090|4060|4070|4080|4090|3090)(?:\s*ti)?\b|\bcuda\b|\bh100\b|\ba100\b|\bgeforce\b",
    re.I,
)
_SIMILAR_UMA_RE = re.compile(
    r"\bmac\s*studio\b|\bapple\s*silicon\b|\bm[1-5]\s*(?:pro|max|ultra)\b|\bdgx\s*spark\b",
    re.I,
)
_STRIX_HALO_RE = re.compile(
    r"\bstrix\s*halo\b|\bmax\+?\s*395\b|\bgfx1151\b|\b8060s\b",
    re.I,
)


def detect_engine(text: str) -> EngineName:
    for pattern, engine in ENGINE_PATTERNS:
        if pattern.search(text):
            return engine
    return EngineName.OTHER


def model_aliases(model: ModelRecord) -> list[str]:
    """Lower-cased display name / aliases of at least three characters used to tie evidence to a model."""
    return [a.lower() for a in (model.aliases or [model.display_name]) if len(a) >= 3]


def document_mentions_model(text: str, model: ModelRecord) -> bool:
    """True when the text names the model anywhere; a document that never names it cannot benchmark it."""
    lower = text.lower()
    return any(alias in lower for alias in model_aliases(model))


def infer_engine_from_url(url: str) -> EngineName | None:
    low = (url or "").lower()
    for needle, engine in _URL_ENGINE_MAP:
        if needle in low:
            return engine
    return None


_GITHUB_URL_RE = re.compile(r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", re.I)


def github_repo_id(url: str | None) -> str | None:
    """`owner/repo` of a github.com URL, or None for any other host."""
    match = _GITHUB_URL_RE.match((url or "").strip())
    return f"{match.group(1)}/{match.group(2)}".lower() if match else None


def row_names_other_project(text: str, source_url: str | None) -> bool:
    """True when a row links to a code repository other than the source's own.

    Such a row reports another implementation's numbers (e.g. the KyaniteLabs and q38rocm rows inside the
    Halogen README), so it must not inherit the source page's engine from the page URL or page header.
    """
    own_repo = github_repo_id(source_url)
    return any(f"{m.group(1)}/{m.group(2)}".lower() != own_repo for m in _GITHUB_URL_RE.finditer(text))


def infer_hardware_from_url(url: str) -> HardwareMatch | None:
    low = (url or "").lower()
    if any(m in low for m in _URL_STRIX_HALO_MARKERS):
        return HardwareMatch.EXACT_STRIX_HALO
    return None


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
    if re.search(
        r"\bwin(?:dows)?\s*(?:10|11)?\b|\bwin1[01]\b|\badrenalin\b|\bdirectml\b|\bwindows-x64\b|\.exe\b|\bpowershell\b|\bvariable graphics memory\b",
        lower,
    ):
        return OSType.WINDOWS
    if re.search(r"\blinux\b|\bubuntu\b|\bfedora\b|\barch\b|\bnixos\b|\bcachyos\b|\bbazzite\b", lower):
        return OSType.LINUX
    if re.search(r"\bmac(?:os)?\b|\bmlx\b|\bapple silicon\b", lower):
        return OSType.MACOS
    return OSType.UNKNOWN


def clean_quant_label(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"[*`\\]", "", raw).strip()
    low = cleaned.lower()
    if not cleaned or "truncated" in low or low in ("unknown", "none", "n/a", "—", "-"):
        return None
    if len(cleaned) > 24 or "," in cleaned:
        first_part = cleaned.split(",", 1)[0].strip()
        match = QUANT_RE.search(first_part)
        if match:
            return re.sub(r"[*`\\]", "", match.group(1).upper()).strip()[:24]
        return first_part[:24] if len(first_part) <= 24 else None
    return cleaned


def detect_quant(text: str) -> str | None:
    normalized = text.replace("\\_", "_")
    match = QUANT_RE.search(normalized)
    if match:
        return clean_quant_label(match.group(1).upper())
    bit_match = BIT_QUANT_RE.search(normalized)
    if bit_match:
        return f"Q{bit_match.group(1)}"
    return None


def detect_spec_decoding(text: str) -> SpecDecodingMethod:
    lower = text.lower()
    if re.search(r"\bdflash[\s\-_]*2\b|\bdspark\b", lower):
        return SpecDecodingMethod.DFLASH2
    if re.search(r"\bdflash\b", lower):
        return SpecDecodingMethod.DFLASH
    if re.search(r"\beagle[\s\-_]*3?\b", lower):
        return SpecDecodingMethod.EAGLE3
    if re.search(r"\bmtp\b|multi[-_\s]?token prediction", lower):
        return SpecDecodingMethod.MTP
    if re.search(r"\bngram\b", lower):
        return SpecDecodingMethod.NGRAM
    if re.search(r"\bdraft[-_\s]?model\b|\bspec(?:ulative)?(?:\s+decod|\b)", lower):
        return SpecDecodingMethod.DRAFT_MODEL
    if re.search(r"\bvanilla\b|\bno[-_\s]?spec\b|\bwithout[-_\s]?spec\b|\bplain\b", lower):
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
    """Detect hardware strictly — discrete GPUs and Apple/Spark override generic text."""
    lower = text.lower()
    if _OTHER_GPU_RE.search(lower):
        return HardwareMatch.OTHER_GPU
    if _SIMILAR_UMA_RE.search(lower):
        return HardwareMatch.SIMILAR_UNIFIED_MEM
    if _STRIX_HALO_RE.search(lower):
        return HardwareMatch.EXACT_STRIX_HALO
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


def parse_speed_cell(cell: str) -> float | None:
    """Parse a benchmark table speed cell safely (handles '662 → 1,204 (+82%)', strips quant/ctx tokens)."""
    if not cell:
        return None
    target = cell
    for arrow in ("→", "->"):
        if arrow in target:
            target = target.rsplit(arrow, 1)[1]
    target = re.sub(r"\([^)]*\)", " ", target)
    if _LATENCY_CELL_RE.search(target) and not _RATE_CELL_RE.search(target):
        return None
    target = re.sub(r"[*`\\]", "", target)
    target = re.sub(
        r"\b(?:EXL[23](?:\s+\d+(?:\.\d+)?(?:\s*(?:SAGE|bpw))?)?|\d+(?:\.\d+)?\s*bpw|BF16|FP16|F16|FP8|Q\d[A-Z0-9_]*|IQ\d[A-Z0-9_]*|\d+[kKmM])\b",
        " ",
        target,
        flags=re.I,
    )
    target = re.sub(r"[+-]?\d+(?:\.\d+)?%", " ", target)
    for match in NUM_RE.finditer(target.replace(",", "")):
        try:
            val = float(match.group(1))
        except ValueError:
            continue
        if 0.5 <= val <= 20000.0:
            return val
    return None
