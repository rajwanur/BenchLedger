"""Recommendation engine, Windows vs Linux dual-boot verdict, and 'Why Numbers Differ' analyzer."""

from __future__ import annotations

from pydantic import BaseModel, Field

from modelinfo.config import HardwareProfile
from modelinfo.models import (
    BenchmarkEntry,
    EngineName,
    HardwareMatch,
    MemoryMode,
    ModelRecord,
    OSType,
    PhysicsFlag,
    RecordKind,
    SpecDecodingMethod,
)

_LINUX_SPECIAL_ENGINES = {
    EngineName.GUFO,
    EngineName.CRUCIBLE,
    EngineName.STRIX_HALO_ENGINE_LAB,
    EngineName.VLLM,
    EngineName.SGLANG,
}


class ModelVerdict(BaseModel):
    best_overall: BenchmarkEntry | None = None
    best_prefill: BenchmarkEntry | None = None
    best_windows: BenchmarkEntry | None = None
    best_linux: BenchmarkEntry | None = None
    recommended_os: OSType = OSType.WINDOWS
    dual_boot_recommended: bool = False
    dual_boot_reason: str = "Insufficient measured data yet; Windows remains your default preference."
    single_node_ram_entries: list[BenchmarkEntry] = Field(default_factory=list)
    ssd_streaming_entries: list[BenchmarkEntry] = Field(default_factory=list)
    multi_node_entries: list[BenchmarkEntry] = Field(default_factory=list)
    reference_other_hw_entries: list[BenchmarkEntry] = Field(default_factory=list)


class DifferenceExplanation(BaseModel):
    category: str
    title: str
    summary: str
    entries_compared: int = 0


def _score_entry(
    entry: BenchmarkEntry,
    profile: HardwareProfile,
    max_decode: float,
    max_prefill: float,
    max_multi: float,
) -> float:
    w = profile.ranking_weights
    decode_norm = (entry.decode_tok_s_single or 0.0) / max_decode if max_decode > 0 else 0.0
    prefill_norm = (entry.prefill_tok_s or 0.0) / max_prefill if max_prefill > 0 else 0.0
    multi_norm = (entry.decode_tok_s_total or 0.0) / max_multi if max_multi > 0 else 0.0
    score = (
        w.single_user_decode * decode_norm
        + w.prefill_speed * prefill_norm
        + w.multi_user_throughput * multi_norm
        + w.reproducibility_confidence * entry.confidence_score
    )
    if entry.decode_tok_s_single is not None:
        score += 0.25  # Strongly prefer entries with real TG over PP-only entries
    if entry.os == profile.os_preferences.primary:
        score += profile.os_preferences.windows_preference_bonus
    return score


def _best_for_os(
    entries: list[BenchmarkEntry],
    target_os: OSType | None,
    profile: HardwareProfile,
) -> BenchmarkEntry | None:
    pool = entries if target_os is None else [e for e in entries if e.os == target_os]
    if not pool:
        return None
    with_tg = [e for e in pool if e.decode_tok_s_single is not None and e.physics_flag != PhysicsFlag.SPEC_DECODING_LIKELY]
    candidates = with_tg or [e for e in pool if e.decode_tok_s_single is not None] or pool
    max_dec = max((e.decode_tok_s_single or 0.0) for e in candidates) or 1.0
    max_pp = max((e.prefill_tok_s or 0.0) for e in candidates) or 1.0
    max_multi = max((e.decode_tok_s_total or 0.0) for e in candidates) or 1.0
    return max(candidates, key=lambda e: _score_entry(e, profile, max_dec, max_pp, max_multi))


def analyze_model(
    model: ModelRecord,
    entries: list[BenchmarkEntry],
    profile: HardwareProfile,
) -> tuple[ModelVerdict, list[DifferenceExplanation]]:
    """Split benchmark modes strictly, rank best Strix Halo setups, and explain speed gaps."""
    del model
    measured = [
        e
        for e in entries
        if e.record_kind == RecordKind.MEASURED
        and (e.prefill_tok_s is not None or e.decode_tok_s_single is not None or e.decode_tok_s_total is not None)
    ]

    single_ram: list[BenchmarkEntry] = []
    ssd_stream: list[BenchmarkEntry] = []
    multi_node: list[BenchmarkEntry] = []
    other_hw: list[BenchmarkEntry] = []

    for entry in measured:
        if entry.node_count > profile.architecture.node_count or entry.physics_flag == PhysicsFlag.MULTI_NODE_USB4:
            multi_node.append(entry)
        elif entry.memory_mode == MemoryMode.SSD_STREAMING or entry.physics_flag == PhysicsFlag.SSD_STREAMING_BOUND:
            ssd_stream.append(entry)
        elif entry.hardware_match in (HardwareMatch.OTHER_GPU, HardwareMatch.SIMILAR_UNIFIED_MEM):
            other_hw.append(entry)
        elif entry.hardware_match == HardwareMatch.EXACT_STRIX_HALO:
            single_ram.append(entry)
        else:
            # Unknown hardware is kept as reference so it never contaminates Strix Halo rankings
            other_hw.append(entry)

    best_overall = _best_for_os(single_ram, None, profile)
    pp_candidates = [e for e in single_ram if e.prefill_tok_s is not None]
    best_prefill = max(pp_candidates, key=lambda e: e.prefill_tok_s or 0.0) if pp_candidates else None
    best_win = _best_for_os(single_ram, OSType.WINDOWS, profile)
    best_lin = _best_for_os(single_ram, OSType.LINUX, profile)

    recommended_os = profile.os_preferences.primary
    dual_boot = False
    reason = "Insufficient measured Strix Halo data yet; Windows remains your default preference."
    threshold_pct = profile.os_preferences.dual_boot_recommend_threshold_pct

    if best_win and best_lin:
        win_tg = best_win.decode_tok_s_single or 0.0
        lin_tg = best_lin.decode_tok_s_single or 0.0
        if win_tg > 0 and lin_tg > 0:
            gain_pct = ((lin_tg - win_tg) / win_tg) * 100.0
            if gain_pct >= threshold_pct:
                recommended_os = OSType.LINUX
                dual_boot = True
                reason = (
                    f"Consider Linux dual-boot: {best_lin.engine.value} ({best_lin.backend.value}) reaches "
                    f"{lin_tg:.1f} tok/s vs Windows {win_tg:.1f} tok/s (+{gain_pct:.0f}%)."
                )
            elif best_lin.spec_decoding_method == SpecDecodingMethod.DFLASH2 and best_win.spec_decoding_method != SpecDecodingMethod.DFLASH2:
                recommended_os = OSType.LINUX
                dual_boot = True
                reason = f"Linux unlocks DFlash 2 ({best_lin.engine.value}) not yet reported on Windows."
            else:
                recommended_os = OSType.WINDOWS
                dual_boot = False
                reason = (
                    f"Stay on Windows: gap vs Linux ({lin_tg:.1f} vs {win_tg:.1f} tok/s, "
                    f"{gain_pct:+.0f}%) is below your {threshold_pct:.0f}% dual-boot threshold."
                )
        elif lin_tg > 0 and win_tg == 0:
            recommended_os = OSType.LINUX
            dual_boot = True
            reason = f"Verified single-user decode ({lin_tg:.1f} tok/s) is currently reported on Linux ({best_lin.engine.value})."
        else:
            recommended_os = OSType.WINDOWS
            reason = "Both Windows and Linux entries exist, but single-user decode numbers are incomplete."
    elif best_lin and not best_win:
        recommended_os = OSType.LINUX
        dual_boot = True
        extra = f" ({best_lin.engine.value} is primarily measured on Linux)" if best_lin.engine in _LINUX_SPECIAL_ENGINES else ""
        reason = f"Only Linux single-node Strix Halo benchmarks were found so far{extra}."
    elif best_win and not best_lin:
        recommended_os = OSType.WINDOWS
        dual_boot = False
        reason = "Stay on Windows: verified Windows Strix Halo setup found with no faster Linux entry."

    verdict = ModelVerdict(
        best_overall=best_overall,
        best_prefill=best_prefill,
        best_windows=best_win,
        best_linux=best_lin,
        recommended_os=recommended_os,
        dual_boot_recommended=dual_boot,
        dual_boot_reason=reason,
        single_node_ram_entries=sorted(
            single_ram,
            key=lambda e: (e.decode_tok_s_single or 0.0, e.prefill_tok_s or 0.0),
            reverse=True,
        ),
        ssd_streaming_entries=sorted(ssd_stream, key=lambda e: (e.decode_tok_s_single or 0.0), reverse=True),
        multi_node_entries=sorted(multi_node, key=lambda e: (e.decode_tok_s_single or 0.0), reverse=True),
        reference_other_hw_entries=sorted(
            other_hw,
            key=lambda e: (e.decode_tok_s_single or 0.0, e.prefill_tok_s or 0.0),
            reverse=True,
        ),
    )

    differences: list[DifferenceExplanation] = []

    spec_entries = [e for e in single_ram if e.spec_decoding_method in {SpecDecodingMethod.DFLASH, SpecDecodingMethod.DFLASH2, SpecDecodingMethod.EAGLE3, SpecDecodingMethod.MTP, SpecDecodingMethod.DRAFT_MODEL}]
    vanilla_entries = [e for e in single_ram if e.spec_decoding_method in {SpecDecodingMethod.NONE, SpecDecodingMethod.UNKNOWN} and e.physics_flag != PhysicsFlag.SPEC_DECODING_LIKELY and e.decode_tok_s_single]
    if spec_entries and vanilla_entries:
        top_spec = max(spec_entries, key=lambda e: e.decode_tok_s_single or 0.0)
        top_van = max(vanilla_entries, key=lambda e: e.decode_tok_s_single or 0.0)
        if top_spec.decode_tok_s_single and top_van.decode_tok_s_single and top_van.decode_tok_s_single > 0:
            mult = top_spec.decode_tok_s_single / top_van.decode_tok_s_single
            differences.append(
                DifferenceExplanation(
                    category="speculative_decoding",
                    title="Speculative decoding vs vanilla baseline",
                    summary=(
                        f"{top_spec.spec_decoding_method.value} ({top_spec.engine.value}) "
                        f"reaches {top_spec.decode_tok_s_single:.1f} tok/s vs {top_van.decode_tok_s_single:.1f} tok/s "
                        f"vanilla (~{mult:.1f}x faster — requires companion draft checkpoint)."
                    ),
                    entries_compared=len(spec_entries) + len(vanilla_entries),
                )
            )

    anomalies = [e for e in single_ram if e.physics_flag == PhysicsFlag.SPEC_DECODING_LIKELY]
    if anomalies:
        peak = max(anomalies, key=lambda e: e.decode_tok_s_single or 0.0)
        differences.append(
            DifferenceExplanation(
                category="physics_anomaly",
                title="Faster-than-bandwidth claims flagged",
                summary=(
                    f"{len(anomalies)} entry(s) (up to {peak.decode_tok_s_single or 0:.1f} tok/s) exceed Strix Halo's "
                    "single-user LPDDR5x bandwidth ceiling without naming speculative decoding."
                ),
                entries_compared=len(anomalies),
            )
        )

    if ssd_stream:
        differences.append(
            DifferenceExplanation(
                category="ssd_streaming",
                title="SSD-streamed runs isolated from RAM benchmarks",
                summary=(
                    f"{len(ssd_stream)} entry(s) stream weights from local NVMe SSD because the model exceeds unified RAM."
                ),
                entries_compared=len(ssd_stream),
            )
        )

    if multi_node:
        differences.append(
            DifferenceExplanation(
                category="multi_node_usb4",
                title="Multi-node USB4 runs excluded from 1-node ranking",
                summary=(
                    f"{len(multi_node)} entry(s) use 2+ Strix Halo nodes linked over USB4 and are shown separately."
                ),
                entries_compared=len(multi_node),
            )
        )

    if best_win and best_lin:
        differences.append(
            DifferenceExplanation(
                category="os_backend",
                title="OS & GPU backend split (Windows vs Linux)",
                summary=(
                    f"Best Windows: {best_win.engine.value} "
                    f"({best_win.decode_tok_s_single or 0:.1f} tg, {best_win.prefill_tok_s or 0:.0f} pp). "
                    f"Best Linux: {best_lin.engine.value} "
                    f"({best_lin.decode_tok_s_single or 0:.1f} tg, {best_lin.prefill_tok_s or 0:.0f} pp)."
                ),
                entries_compared=2,
            )
        )

    return verdict, differences
