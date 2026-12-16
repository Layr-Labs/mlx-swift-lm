#!/usr/bin/env python3
"""Offline combination search and ABBA benchmark plan for CBv2 serving knobs.

The search covers three orthogonal axes on the pinned fork base:

* MTP depth and G1 token-parity MTP switches (adaptive vs fixed depth, width
  learning, early drafts, Gemma 4 columns-as-rows);
* live KV quantization profiles (native, K8/V8, K8/V4, K4/V4 "balanced");
* prompt chunk geometry (prefill chunk, solo stripe, fixed grid).

This is a planning model, not a measurement. Every speed number it prints is a
relative estimate under documented assumptions; GPU/M5 qualification is unrun.
The ABBA plan turns the top candidates into matched A/B/B/A runs with explicit
parity, quality, memory, provenance and rollback gates.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Iterable

BASE_COMMIT = "70a1522f847e706f9e9bb7052df9cfe4f2cb2d48"
GPU_EVIDENCE = "UNRUN"
SCHEMA = "mtp-kv-chunk-search/v1"

# Historical Qwen 3.6 35B-A3B prefill timings (ms) at 8K and 32K prompts from
# benchmarks/qwen36-a3b/OPTIMIZATION_LEDGER.md. A different artifact, build and
# chip qualifier: used only for the shape of the chunk-size curve.
PREFILL_PRIOR_MS = {
    8192: {512: 2986.7, 1024: 2207.0, 2048: 2061.0, 4096: 1734.9, 8192: 1714.8, 16384: 1682.0},
    32768: {512: 14647.6, 1024: 11442.3, 2048: 10089.3, 4096: 9962.8, 8192: 9640.7, 16384: 9752.3},
}

QUALITY_GATE = {
    "status": "proposed_thresholds_pending_owner_ratification",
    "corpus": ">= 32,768 real tokens, >= 4 evaluated positions per profile, identical prompts/tokenizer for parent and candidate",
    "required_measurements": [
        "teacher-forced NLL/perplexity (CBv2TeacherForcedScores) with paired bootstrap CI vs native parent",
        "top-1 agreement rate vs native parent",
        "max and p99 logit error vs native parent at fixed positions",
        "first greedy divergence index and seeded sampled divergence over fixed prompts",
        "task-level chat/tool-call exactness on fixed cases",
    ],
    "proposed_thresholds": {
        "k8v8": {"ppl_delta_upper_95_ci": "<= +0.25%", "top1_agreement": ">= 99.5%", "first_greedy_divergence": ">= 512 tokens", "max_logit_error_p99": "<= 0.05"},
        "k8v4": {"ppl_delta_upper_95_ci": "<= +0.50%", "top1_agreement": ">= 99.0%", "first_greedy_divergence": ">= 256 tokens", "max_logit_error_p99": "<= 0.10"},
        "balanced": {"ppl_delta_upper_95_ci": "<= +1.00%", "top1_agreement": ">= 98.5%", "first_greedy_divergence": ">= 128 tokens", "max_logit_error_p99": "<= 0.20"},
    },
    "note": "Any numeric change (live KV quantization or a changed Qwen4 prompt partition grid) must clear this gate before an enable recommendation; MTP depth and MTP switches are expected to preserve tokens but that is a G1 hypothesis, not a proven property, until the token-parity gate passes. Base rectangular target-authoritative mode does not claim a byte-identical stream to optimized AR; a near-tie divergence requires `.rectangularExact` / `--output-parity byte-exact` or a numeric G2 classification.",
}


@dataclass(frozen=True)
class QuantProfile:
    name: str
    key_bits: int | None
    value_bits: int | None
    group_size: int = 64
    rotation_block_size: int = 128
    recent_token_count: int = 128
    version: int = 2
    live_switch_value: str = "native"
    label: str = ""

    @property
    def is_native(self) -> bool:
        return self.key_bits is None

    def identity(self) -> str | None:
        if self.is_native:
            return None
        return (
            f"affine-v{self.version}-k{self.key_bits}v{self.value_bits}"
            f"-g{self.group_size}-f32-h{self.rotation_block_size}"
            f"-s1-r{self.recent_token_count}"
        )

    def _row_bytes(self, head_dim: int, bits: int) -> int:
        if head_dim <= 0 or head_dim > 512 or head_dim % 8 != 0 or head_dim % self.group_size != 0:
            raise ValueError(f"unsupported packed KV geometry head_dim={head_dim} profile={self.name}")
        if self.rotation_block_size not in (0,) and head_dim % min(
            self.rotation_block_size, head_dim & -head_dim
        ) != 0:
            raise ValueError(f"unsupported rotation for head_dim={head_dim}")
        data = (head_dim // 8) * bits
        scale_bytes = (head_dim // self.group_size) * 4
        return data + 2 * scale_bytes


QUANT_PROFILES: dict[str, QuantProfile] = {
    "native": QuantProfile(
        name="native", key_bits=None, value_bits=None, live_switch_value="native",
        label="unpacked native KV (parent default)",
    ),
    "k8v8": QuantProfile(
        name="k8v8", key_bits=8, value_bits=8, live_switch_value="k8v8",
        label="K8/V8, g64, Hadamard r128, native recent band 128",
    ),
    "k8v4": QuantProfile(
        name="k8v4", key_bits=8, value_bits=4, live_switch_value="k8v4",
        label="K8/V4, g64, Hadamard r128, native recent band 128",
    ),
    "balanced": QuantProfile(
        name="balanced", key_bits=4, value_bits=4, live_switch_value="balanced",
        label="K4/V4, g64, Hadamard r128, native recent band 128",
    ),
}


@dataclass(frozen=True)
class KVLayerGroup:
    count: int
    head_dim: int
    kv_heads: int
    window: int | None = None
    note: str = ""


@dataclass(frozen=True)
class ChunkGeometry:
    name: str
    prefill_chunk: int
    solo_stripe: int | None

    @property
    def solo_effective(self) -> int:
        return self.solo_stripe if self.solo_stripe is not None else self.prefill_chunk

    @property
    def company_effective(self) -> int:
        return self.prefill_chunk

    def label(self) -> str:
        return f"chunk={self.prefill_chunk},stripe={self.solo_stripe if self.solo_stripe is not None else 'off'}"


@dataclass(frozen=True)
class ModelProfile:
    key: str
    model_type: str
    mtp_default_max_drafts: int
    mtp_source: str
    kv_groups: tuple[KVLayerGroup, ...]
    kv_source: str
    chunk_domain: str
    chunks: tuple[ChunkGeometry, ...]
    baseline_chunk: ChunkGeometry
    eligible_quant: tuple[str, ...]
    supports_width_learning: bool
    supports_early_drafts: bool
    supports_columns_as_rows: bool
    base_decode_tps: float
    base_prefill_tps: float
    notes: str


def _fixed_grid_chunks(grids: Iterable[int]) -> tuple[ChunkGeometry, ...]:
    return tuple(ChunkGeometry(f"grid-{g}", g, g) for g in grids)


GEMMA4_CHUNKS = tuple(
    ChunkGeometry(name, chunk, stripe)
    for name, chunk, stripe in [
        ("c512-s0", 512, None),
        ("c1024-s1024", 1024, 1024),
        ("c2048-s2048", 2048, 2048),
        ("c4096-s4096", 4096, 4096),
        ("c8192-s8192", 8192, 8192),
        ("c512-s2048", 512, 2048),
        ("c512-s4096", 512, 4096),
        ("c512-s8192", 512, 8192),
    ]
)

MODEL_PROFILES: dict[str, ModelProfile] = {
    "qwen4-35b-a3b": ModelProfile(
        key="qwen4-35b-a3b",
        model_type="qwen4_moe",
        mtp_default_max_drafts=3,
        mtp_source="Qwen4ExpMTP.qwen4MoEMaximumDraftTokens = 3 (DARKBLOOM_QWEN_MTP_MAX_DRAFT overrides 1...5)",
        kv_groups=(
            KVLayerGroup(
                count=10, head_dim=256, kv_heads=2, window=None,
                note="A3B pattern is 3 linear + 1 full attention with 10 full layers; Qwen4Exp tests use kv_heads=2, head_dim=256",
            ),
        ),
        kv_source="Qwen4A3B tests geometry; PagedKVBackend+Segmented.swift notes ten full A3B layers. Planning estimate; excludes page metadata, padding, GDN/PLE/QSA side state.",
        chunk_domain="fixed_grid",
        chunks=_fixed_grid_chunks((512, 1024, 2048, 4096, 8192)),
        baseline_chunk=ChunkGeometry("grid-2048", 2048, 2048),
        eligible_quant=("native", "k8v8", "k8v4", "balanced"),
        supports_width_learning=True,
        supports_early_drafts=False,
        supports_columns_as_rows=False,
        base_decode_tps=140.0,
        base_prefill_tps=3500.0,
        notes=(
            "DARKBLOOM_QWEN4_COMPANY_INVARIANT_PREFILL defaults on with exact multirow: every text prompt is cut on one fixed grid "
            "(resolved solo stripe or prefillChunkSize) alone or in company. The planning baseline grid 2048 is an assumption from the historical "
            "2,048-token solo stripe note; the SDK default is prefillChunkSize=512 with stripe off and the provider serving profile is outside this repo. "
            "Changing the grid changes the prompt partition, so Qwen4 chunk changes are numeric-class; record the actual provider grid first and use --qwen4-baseline-grid to match it."
        ),
    ),
    "gemma4-26b-a4b": ModelProfile(
        key="gemma4-26b-a4b",
        model_type="gemma4_text",
        mtp_default_max_drafts=2,
        mtp_source="Gemma4MTPAutomaticPolicy moeA4B singleStreamBlockSize=3 -> k=blockSize-1=2; provider CBv2 config must match",
        kv_groups=(
            KVLayerGroup(
                count=5, head_dim=512, kv_heads=2, window=None,
                note="full layers (every sixth layer of 30)",
            ),
            KVLayerGroup(
                count=25, head_dim=256, kv_heads=8, window=1024,
                note="sliding layers, window 1024 (ring retains at most window rows per sequence)",
            ),
        ),
        kv_source="PagedDecodeProfiler.gemma4LayerKinds(): 30 layers, 25 sliding (head_dim 256, 8 KV heads, window 1024) + 5 full (head_dim 512, 2 KV heads), no KV sharing. Planning estimate.",
        chunk_domain="chunk_stripe",
        chunks=GEMMA4_CHUNKS,
        baseline_chunk=ChunkGeometry("c512-s0", 512, None),
        eligible_quant=("native", "k8v8", "k8v4", "balanced"),
        supports_width_learning=True,
        supports_early_drafts=True,
        supports_columns_as_rows=True,
        base_decode_tps=81.0,
        base_prefill_tps=1800.0,
        notes=(
            "Gemma 4 26B A4B (MoE, 30 layers). Solo stripe arms only for a lone text request; mixed/company prompt chunks use prefillChunkSize. "
            "The SW-23 early-drafts and SW-27 columns-as-rows switches are absent on base 70a1522f (unmerged PR #628/#630); they are excluded from the default on-base search/plan and labeled conditional under --include-conditional. "
            "Baseline chunk/stripe is the SDK default because the provider serving profile is outside this repo."
        ),
    ),
    "gemma4-31b": ModelProfile(
        key="gemma4-31b",
        model_type="gemma4_text",
        mtp_default_max_drafts=3,
        mtp_source="Gemma4MTPAutomaticPolicy unknownDense singleStreamBlockSize=4 -> k=blockSize-1=3",
        kv_groups=(),
        kv_source="No KV plan geometry for 31B in this repo; report relative packed/native ratios only.",
        chunk_domain="chunk_stripe",
        chunks=GEMMA4_CHUNKS,
        baseline_chunk=ChunkGeometry("c512-s0", 512, None),
        eligible_quant=("native", "k8v8", "k8v4", "balanced"),
        supports_width_learning=True,
        supports_early_drafts=True,
        supports_columns_as_rows=True,
        base_decode_tps=45.0,
        base_prefill_tps=1100.0,
        notes=(
            "Gemma 4 dense 31B planning profile; no absolute KV memory model in this repo. "
            "SW-23/SW-27 switch options are absent on base 70a1522f (unmerged PR #628/#630) and excluded by default."
        ),
    ),
}


@dataclass(frozen=True)
class MTPConfig:
    mode: str
    depth: int = 0
    max_drafts: int = 0
    width_learning: bool = False
    early_drafts: bool = False
    columns_as_rows: bool = False

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def label(self) -> str:
        if self.mode == "off":
            return "off"
        if self.mode == "fixed":
            parts = [f"fixed-k{self.depth}"]
        else:
            parts = [f"adaptive(max={self.max_drafts})"]
        if self.width_learning:
            parts.append("width-learning")
        if self.early_drafts:
            parts.append("early-drafts")
        if self.columns_as_rows:
            parts.append("columns-as-rows")
        return "+".join(parts)

    def conditional_prs(self) -> list[str]:
        prs: list[str] = []
        if self.width_learning or self.early_drafts:
            prs.append("PR #628 (SW-23)")
        if self.columns_as_rows:
            prs.append("PR #630 (SW-27)")
        return prs

    def env(self, profile: ModelProfile) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.mode == "off":
            env["DARKBLOOM_CBV2_MTP"] = "0"
            return env
        if profile.model_type.startswith("qwen4"):
            env["DARKBLOOM_QWEN_MTP_MAX_DRAFT"] = str(
                self.depth if self.mode == "fixed" else self.max_drafts
            )
        if self.width_learning:
            env["DARKBLOOM_CBV2_MTP_WIDTH_LEARNING"] = "1"
        if self.early_drafts:
            env["DARKBLOOM_CBV2_MTP_EARLY_DRAFTS"] = "1"
        if self.columns_as_rows:
            env["DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS"] = "1"
        return env

    def engine_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {"enabled": self.enabled}
        if self.mode == "off":
            cfg["fixedDraftTokens"] = 0
        elif self.mode == "fixed":
            cfg["maxDraftTokens"] = max(self.depth, 1)
            cfg["fixedDraftTokens"] = self.depth
        else:
            cfg["maxDraftTokens"] = self.max_drafts
            cfg["fixedDraftTokens"] = None
        return cfg


@dataclass(frozen=True)
class Workload:
    name: str
    prompt_tokens: int
    output_tokens: int
    batch: int
    mixed: bool


WORKLOADS = (
    Workload("solo_decode", 2048, 512, 1, False),
    Workload("solo_long_prefill", 32768, 64, 1, False),
    Workload("mixed_batch4", 8192, 256, 4, True),
)


@dataclass(frozen=True)
class Scenario:
    acceptance_p: float
    draft_ratio: float
    verify_marginal_ratio: float
    quant_decode_factor: float
    chaining_penalty: float
    quant_prefill_time_factor: float = 1.0
    early_draft_factor: float = 0.92
    columns_verify_factor: float = 0.65
    mixed_penalty_per_doubling: float = 0.02
    adaptive_tracking: float = 0.98
    width_learning_gain: float = 1.02
    ttft_overhead_ms: float = 100.0


def build_scenarios() -> list[Scenario]:
    scenarios: list[Scenario] = []
    for acceptance, draft_ratio, verify_r, quant_decode, chaining, mixed_penalty in product(
        (0.55, 0.72, 0.88),
        (0.14, 0.24),
        (0.08, 0.18, 0.30),
        (0.95, 1.0, 1.05),
        (0.90, 1.0),
        (0.02, 0.06),
    ):
        scenarios.append(
            Scenario(
                acceptance_p=acceptance,
                draft_ratio=draft_ratio,
                verify_marginal_ratio=verify_r,
                quant_decode_factor=quant_decode,
                chaining_penalty=chaining,
                mixed_penalty_per_doubling=mixed_penalty,
            )
        )
    return scenarios


SCENARIOS = build_scenarios()
BASE_SCENARIO = Scenario(
    acceptance_p=0.72,
    draft_ratio=0.18,
    verify_marginal_ratio=0.18,
    quant_decode_factor=1.0,
    chaining_penalty=0.93,
)


@dataclass(frozen=True)
class Combination:
    profile_key: str
    quant: str
    chunk: ChunkGeometry
    mtp: MTPConfig

    def label(self) -> str:
        return f"{self.quant} | {self.chunk.label()} | {self.mtp.label()}"


def mtp_configs(profile: ModelProfile, include_conditional: bool = False) -> list[MTPConfig]:
    configs = [MTPConfig("off", max_drafts=profile.mtp_default_max_drafts)]
    if not include_conditional:
        configs.append(MTPConfig("adaptive", max_drafts=profile.mtp_default_max_drafts))
        for depth in range(1, profile.mtp_default_max_drafts + 1):
            configs.append(MTPConfig("fixed", depth=depth))
        return configs
    adaptive_options: list[dict[str, bool]] = [{}]
    if profile.supports_width_learning:
        adaptive_options.append({"width_learning": True})
    if profile.supports_early_drafts and profile.supports_columns_as_rows:
        adaptive_options = [
            {
                "width_learning": wl,
                "early_drafts": ed,
                "columns_as_rows": cr,
            }
            for wl, ed, cr in product((False, True), repeat=3)
        ]
    elif profile.supports_early_drafts:
        adaptive_options = [
            {"width_learning": wl, "early_drafts": ed}
            for wl, ed in product((False, True), repeat=2)
        ]
    for opts in adaptive_options:
        configs.append(
            MTPConfig(
                "adaptive", max_drafts=profile.mtp_default_max_drafts, **opts
            )
        )
    for depth in range(1, profile.mtp_default_max_drafts + 1):
        fixed_options: list[dict[str, bool]] = [{}]
        if profile.supports_early_drafts and profile.supports_columns_as_rows:
            fixed_options = [
                {"early_drafts": ed, "columns_as_rows": cr}
                for ed, cr in product((False, True), repeat=2)
            ]
        elif profile.supports_early_drafts:
            fixed_options = [{"early_drafts": ed} for ed in (False, True)]
        for opts in fixed_options:
            configs.append(MTPConfig("fixed", depth=depth, **opts))
    return configs


def combinations_for(profile: ModelProfile, include_conditional: bool = False) -> list[Combination]:
    combos: list[Combination] = []
    for quant_name, chunk, mtp in product(
        profile.eligible_quant, profile.chunks, mtp_configs(profile, include_conditional)
    ):
        combos.append(Combination(profile.key, quant_name, chunk, mtp))
    return combos


def parent_combo(profile: ModelProfile) -> Combination:
    return Combination(
        profile.key,
        "native",
        profile.baseline_chunk,
        MTPConfig("off", max_drafts=profile.mtp_default_max_drafts),
    )


def production_default_combo(profile: ModelProfile) -> Combination:
    return Combination(
        profile.key,
        "native",
        profile.baseline_chunk,
        MTPConfig("adaptive", max_drafts=profile.mtp_default_max_drafts),
    )


def packed_bytes_per_token_per_layer(profile: QuantProfile, head_dim: int, kv_heads: int) -> int:
    if profile.is_native:
        raise ValueError("native profile has no packed row")
    assert profile.key_bits is not None and profile.value_bits is not None
    key_row = profile._row_bytes(head_dim, profile.key_bits)
    value_row = profile._row_bytes(head_dim, profile.value_bits)
    return kv_heads * (key_row + value_row)


def native_bytes_per_token_per_layer(kv_heads: int, head_dim: int, elem_bytes: int = 2) -> int:
    return kv_heads * head_dim * 2 * elem_bytes


def kv_memory_for_sequence(
    profile: ModelProfile, quant: QuantProfile, context_tokens: int, elem_bytes: int = 2
) -> dict[str, float]:
    if not profile.kv_groups:
        return {}
    native_total = 0
    packed_total = 0
    if quant.is_native:
        for group in profile.kv_groups:
            stored = context_tokens if group.window is None else min(context_tokens, group.window)
            native_total += (
                group.count
                * native_bytes_per_token_per_layer(group.kv_heads, group.head_dim, elem_bytes)
                * stored
            )
        return {
            "native_bytes": float(native_total),
            "packed_bytes": float(native_total),
            "effective_bytes": float(native_total),
            "ratio_effective_vs_native": 1.0,
        }
    for group in profile.kv_groups:
        stored = context_tokens if group.window is None else min(context_tokens, group.window)
        native_bpt = native_bytes_per_token_per_layer(group.kv_heads, group.head_dim, elem_bytes)
        packed_bpt = packed_bytes_per_token_per_layer(quant, group.head_dim, group.kv_heads)
        native_total += group.count * native_bpt * stored
        packed_total += group.count * packed_bpt * stored
        # The exact recent band stays native beside the packed mirror of every row.
        recent = min(stored, quant.recent_token_count)
        packed_total += group.count * native_bpt * recent
    return {
        "native_bytes": float(native_total),
        "packed_bytes": float(packed_total),
        "effective_bytes": float(packed_total),
        "ratio_effective_vs_native": packed_total / native_total if native_total else 0.0,
    }


def prefill_prior_ms(chunk: int, prompt_tokens: int) -> float:
    if chunk not in PREFILL_PRIOR_MS[8192]:
        raise ValueError(f"no historical prefill prior for chunk={chunk}")
    lo_ctx, hi_ctx = 8192, 32768
    if prompt_tokens <= lo_ctx:
        return PREFILL_PRIOR_MS[lo_ctx][chunk]
    if prompt_tokens >= hi_ctx:
        return PREFILL_PRIOR_MS[hi_ctx][chunk]
    t = math.log(prompt_tokens / lo_ctx) / math.log(hi_ctx / lo_ctx)
    lo = math.log(PREFILL_PRIOR_MS[lo_ctx][chunk])
    hi = math.log(PREFILL_PRIOR_MS[hi_ctx][chunk])
    return math.exp(lo + t * (hi - lo))


def mtp_round_speedup(depth: int, mtp: MTPConfig, scenario: Scenario) -> float:
    if depth <= 0:
        return 1.0
    p = scenario.acceptance_p
    committed = sum(p**i for i in range(depth + 1))
    verify_r = scenario.verify_marginal_ratio
    if mtp.columns_as_rows:
        verify_r *= scenario.columns_verify_factor
    round_cost = 1.0 + depth * scenario.draft_ratio + depth * verify_r
    if mtp.early_drafts:
        round_cost *= scenario.early_draft_factor
    return committed / round_cost


def mtp_speedup(mtp: MTPConfig, scenario: Scenario) -> float:
    if mtp.mode == "off":
        return 1.0
    if mtp.mode == "fixed":
        return mtp_round_speedup(mtp.depth, mtp, scenario)
    best_depth = 0
    best = 1.0
    for depth in range(1, mtp.max_drafts + 1):
        value = mtp_round_speedup(depth, mtp, scenario)
        if value > best:
            best = value
            best_depth = depth
    if best_depth == 0:
        return 1.0
    value = best * scenario.adaptive_tracking
    if mtp.width_learning:
        value *= scenario.width_learning_gain
    return max(1.0, value)


def decode_relative(
    profile: ModelProfile,
    quant: QuantProfile,
    mtp: MTPConfig,
    chunk: ChunkGeometry,
    workload: Workload,
    scenario: Scenario,
) -> float:
    factor = 1.0
    if not quant.is_native:
        factor *= scenario.quant_decode_factor
        if mtp.enabled:
            # PagedKVBackend.supportsOrdinaryDecodeChaining is false with packed
            # storage; MTP retirement drains and compares against isolated decode.
            factor *= scenario.chaining_penalty
    factor *= mtp_speedup(mtp, scenario)
    if workload.mixed:
        base_eff = profile.baseline_chunk.company_effective
        eff = chunk.company_effective
        if eff > base_eff:
            doublings = math.log2(eff / base_eff)
            factor /= 1.0 + scenario.mixed_penalty_per_doubling * doublings
    return factor


def prefill_relative(
    profile: ModelProfile,
    quant: QuantProfile,
    chunk: ChunkGeometry,
    workload: Workload,
    scenario: Scenario,
) -> float:
    eff = chunk.solo_effective if not workload.mixed else chunk.company_effective
    base_eff = (
        profile.baseline_chunk.solo_effective
        if not workload.mixed
        else profile.baseline_chunk.company_effective
    )
    time_ratio = prefill_prior_ms(eff, workload.prompt_tokens) / prefill_prior_ms(
        base_eff, workload.prompt_tokens
    )
    time_ratio *= scenario.quant_prefill_time_factor
    return 1.0 / time_ratio


def evaluate(
    profile: ModelProfile,
    combo: Combination,
    workload: Workload,
    scenario: Scenario,
) -> dict[str, float]:
    quant = QUANT_PROFILES[combo.quant]
    decode = decode_relative(profile, quant, combo.mtp, combo.chunk, workload, scenario)
    prefill = prefill_relative(profile, quant, combo.chunk, workload, scenario)
    decode_tps = profile.base_decode_tps * decode
    ttft_ms = (
        workload.prompt_tokens / (profile.base_prefill_tps * prefill) * 1000.0
        + scenario.ttft_overhead_ms
    )
    e2e_tps = workload.output_tokens / (
        ttft_ms / 1000.0 + workload.output_tokens / decode_tps
    )
    return {
        "decode_tps": decode_tps,
        "ttft_ms": ttft_ms,
        "e2e_tps": e2e_tps,
        "prefill_tokens_per_s": profile.base_prefill_tps * prefill,
    }


def required_gates(profile: ModelProfile, combo: Combination) -> list[str]:
    gates = ["G0_rollback_all_off"]
    if combo.mtp.enabled:
        gates.append("G1_token_parity_and_mtp_witness")
    if combo.mtp.width_learning or combo.mtp.early_drafts or combo.mtp.columns_as_rows:
        gates.append("G1b_switch_witness_and_rollback")
    if combo.mtp.conditional_prs():
        gates.append("G0b_unmerged_pr_required")
    if combo.quant != "native":
        gates.append("G2_kv_quality_teacher_forced")
    if combo.chunk != profile.baseline_chunk:
        gates.append("G2_chunk_numeric_parity_or_quality")
    return gates


def combo_dict(profile: ModelProfile, combo: Combination, quant: QuantProfile, context: int = 32768) -> dict[str, Any]:
    memory = kv_memory_for_sequence(profile, quant, context)
    out = {
        "profile": profile.key,
        "quant": combo.quant,
        "quant_identity": quant.identity(),
        "chunk": asdict(combo.chunk),
        "chunk_label": combo.chunk.label(),
        "mtp": asdict(combo.mtp),
        "mtp_label": combo.mtp.label(),
        "required_unmerged_prs": combo.mtp.conditional_prs(),
        "availability": (
            "conditional_unmerged" if combo.mtp.conditional_prs() else "on_base_70a1522f"
        ),
        "quality_class": (
            "lossy_kv_and_chunk_numeric"
            if combo.quant != "native" and combo.chunk != profile.baseline_chunk
            else "lossy_kv"
            if combo.quant != "native"
            else "chunk_numeric"
            if combo.chunk != profile.baseline_chunk
            else "token_parity_hypothesis_g1"
        ),
        "gates": required_gates(profile, combo),
        "kv_at_32768": memory,
    }
    return out


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def baseline_grid_sensitivity(profile: ModelProfile, scenarios: list[Scenario]) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    for baseline in profile.chunks:
        p = replace(profile, baseline_chunk=baseline)
        default = production_default_combo(p)
        default_scores = {
            (workload.name, idx): evaluate(p, default, workload, scenario)["e2e_tps"]
            for workload in WORKLOADS
            for idx, scenario in enumerate(scenarios)
        }
        row: dict[str, float] = {}
        for candidate in profile.chunks:
            if candidate == baseline:
                row[str(candidate.prefill_chunk)] = 1.0
                continue
            combo = replace(default, chunk=candidate)
            lifts: list[float] = []
            for idx, scenario in enumerate(scenarios):
                geom: list[float] = []
                for workload in WORKLOADS:
                    score = evaluate(p, combo, workload, scenario)["e2e_tps"]
                    geom.append(score / default_scores[(workload.name, idx)])
                lifts.append(math.exp(statistics.fmean(math.log(v) for v in geom)))
            row[str(candidate.prefill_chunk)] = quantile(lifts, 0.5)
        table[str(baseline.prefill_chunk)] = row
    return table


def search_profile(
    profile: ModelProfile,
    scenarios: list[Scenario] = SCENARIOS,
    include_conditional: bool = False,
    baseline_grid: int | None = None,
) -> dict[str, Any]:
    if baseline_grid is not None:
        if profile.chunk_domain != "fixed_grid":
            raise ValueError("baseline_grid applies only to fixed-grid profiles")
        matches = [c for c in profile.chunks if c.prefill_chunk == baseline_grid]
        if not matches:
            raise ValueError(f"baseline grid {baseline_grid} is not in the candidate grid set")
        profile = replace(profile, baseline_chunk=matches[0])
    combos = combinations_for(profile, include_conditional)
    parent = parent_combo(profile)
    default = production_default_combo(profile)

    parent_scores = {
        (workload.name, idx): evaluate(profile, parent, workload, scenario)
        for workload in WORKLOADS
        for idx, scenario in enumerate(scenarios)
    }
    default_scores = {
        (workload.name, idx): evaluate(profile, default, workload, scenario)
        for workload in WORKLOADS
        for idx, scenario in enumerate(scenarios)
    }

    per_workload: dict[str, list[dict[str, Any]]] = {w.name: [] for w in WORKLOADS}
    combined_lift_vs_parent: dict[str, float] = {}
    combined_lift_vs_default: dict[str, float] = {}
    row_index: dict[str, dict[str, Any]] = {}

    for combo in combos:
        key = combo.label()
        ptr = {
            w.name: {
                "lift_vs_parent": [],
                "lift_vs_default": [],
            }
            for w in WORKLOADS
        }
        combined_parent: list[float] = []
        combined_default: list[float] = []
        for idx, scenario in enumerate(scenarios):
            geom_parent = []
            geom_default = []
            for workload in WORKLOADS:
                score = evaluate(profile, combo, workload, scenario)["e2e_tps"]
                lp = score / parent_scores[(workload.name, idx)]["e2e_tps"]
                ld = score / default_scores[(workload.name, idx)]["e2e_tps"]
                ptr[workload.name]["lift_vs_parent"].append(lp)
                ptr[workload.name]["lift_vs_default"].append(ld)
                geom_parent.append(lp)
                geom_default.append(ld)
            combined_parent.append(math.exp(statistics.fmean(math.log(v) for v in geom_parent)))
            combined_default.append(math.exp(statistics.fmean(math.log(v) for v in geom_default)))
        combined_lift_vs_parent[key] = quantile(combined_parent, 0.5)
        combined_lift_vs_default[key] = quantile(combined_default, 0.5)

        for workload in WORKLOADS:
            lp = ptr[workload.name]["lift_vs_parent"]
            ld = ptr[workload.name]["lift_vs_default"]
            per_workload[workload.name].append(
                {
                    "combo": combo_dict(profile, combo, QUANT_PROFILES[combo.quant]),
                    "median_lift_vs_parent": quantile(lp, 0.5),
                    "p10_lift_vs_parent": quantile(lp, 0.1),
                    "median_lift_vs_default": quantile(ld, 0.5),
                    "p10_lift_vs_default": quantile(ld, 0.1),
                    "win_rate_vs_default": sum(1 for v in ld if v > 1.01) / len(ld),
                }
            )
        row_index[key] = {
            "combo": combo_dict(profile, combo, QUANT_PROFILES[combo.quant]),
            "combined_median_lift_vs_parent": combined_lift_vs_parent[key],
            "combined_p10_lift_vs_parent": quantile(combined_parent, 0.1),
            "combined_median_lift_vs_default": combined_lift_vs_default[key],
            "combined_p10_lift_vs_default": quantile(combined_default, 0.1),
            "combined_win_rate_vs_default": sum(1 for v in combined_default if v > 1.01)
            / len(combined_default),
        }

    for workload in WORKLOADS:
        per_workload[workload.name].sort(
            key=lambda r: (
                -r["median_lift_vs_default"],
                -r["p10_lift_vs_default"],
                r["combo"]["chunk_label"],
            )
        )
        for rank, row in enumerate(per_workload[workload.name], 1):
            row["rank"] = rank

    robust = sorted(
        row_index.values(),
        key=lambda r: (
            -r["combined_median_lift_vs_default"],
            -r["combined_p10_lift_vs_default"],
            -r["combined_win_rate_vs_default"],
        ),
    )
    for rank, row in enumerate(robust, 1):
        row["rank"] = rank

    quant_memory = {}
    for quant_name in profile.eligible_quant:
        quant = QUANT_PROFILES[quant_name]
        if profile.kv_groups:
            quant_memory[quant_name] = {
                "identity": quant.identity(),
                **{
                    str(ctx): kv_memory_for_sequence(profile, quant, ctx)
                    for ctx in (64, 128, 1024, 8192, 32768, 131072)
                },
            }
        else:
            quant_memory[quant_name] = {
                "identity": quant.identity(),
                "ratio_packed_only": (
                    1.0
                    if quant.is_native
                    else packed_bytes_per_token_per_layer(quant, 256, 2)
                    / (native_bytes_per_token_per_layer(2, 256) or 1)
                ),
            }

    assumptions = {
        "base_decode_tps": profile.base_decode_tps,
        "base_prefill_tps": profile.base_prefill_tps,
        "mtp_source": profile.mtp_source,
        "kv_source": profile.kv_source,
        "notes": profile.notes,
        "scenario_count": len(scenarios),
        "gpu_evidence": GPU_EVIDENCE,
        "baseline_chunk": profile.baseline_chunk.label(),
        "default_max_drafts": profile.mtp_default_max_drafts,
        "include_conditional_switches": include_conditional,
        "baseline_assumption": (
            "Qwen4 planning baseline grid " + str(profile.baseline_chunk.prefill_chunk)
            + " is an assumption: SDK default is prefillChunkSize=512, stripe off, and the provider serving profile is outside this repo. "
            "Use --qwen4-baseline-grid to match the recorded provider grid; see baseline_sensitivity."
            if profile.chunk_domain == "fixed_grid"
            else "Gemma 4 planning baseline chunk=512,stripe=off is the SDK default, not a measured provider serving profile."
        ),
    }
    result: dict[str, Any] = {
        "profile": profile.key,
        "assumptions": assumptions,
        "baseline_chunk": asdict(profile.baseline_chunk),
        "combo_count": len(combos),
        "rankings": {
            workload.name: per_workload[workload.name][:12] for workload in WORKLOADS
        },
        "token_parity_rankings": {
            workload.name: [
                row for row in per_workload[workload.name]
                if row["combo"]["quality_class"] == "token_parity_hypothesis_g1"
            ][:8]
            for workload in WORKLOADS
        },
        "robust": robust[:12],
        "quant_memory": quant_memory,
        "one_factor": one_factor(profile, include_conditional),
        "scenario_axes": {
            "acceptance_p": [0.55, 0.72, 0.88],
            "draft_ratio": [0.14, 0.24],
            "verify_marginal_ratio": [0.08, 0.18, 0.30],
            "quant_decode_factor": [0.95, 1.0, 1.05],
            "chaining_penalty": [0.90, 1.0],
            "mixed_penalty_per_doubling": [0.02, 0.06],
            "base_point": asdict(BASE_SCENARIO),
            "base_point_note": "BASE_SCENARIO is a separate reporting point outside the 216-scenario grid (chaining_penalty=0.93 is not a grid value); fixed lists the non-axis constants.",
            "fixed": {
                "quant_prefill_time_factor": BASE_SCENARIO.quant_prefill_time_factor,
                "mixed_penalty_per_doubling": BASE_SCENARIO.mixed_penalty_per_doubling,
                "early_draft_factor": BASE_SCENARIO.early_draft_factor,
                "columns_verify_factor": BASE_SCENARIO.columns_verify_factor,
                "adaptive_tracking": BASE_SCENARIO.adaptive_tracking,
                "width_learning_gain": BASE_SCENARIO.width_learning_gain,
                "ttft_overhead_ms": BASE_SCENARIO.ttft_overhead_ms,
            },
        },
    }
    if profile.chunk_domain == "fixed_grid":
        result["baseline_sensitivity"] = baseline_grid_sensitivity(profile, scenarios)
    return result


def one_factor(profile: ModelProfile, include_conditional: bool = False) -> list[dict[str, Any]]:
    base = production_default_combo(profile)
    rows: list[dict[str, Any]] = []

    def row(family: str, knob: str, combo: Combination) -> dict[str, Any]:
        metrics = {}
        for workload in WORKLOADS:
            val = evaluate(profile, combo, workload, BASE_SCENARIO)["e2e_tps"]
            ref = evaluate(profile, base, workload, BASE_SCENARIO)["e2e_tps"]
            metrics[workload.name] = val / ref
        return {
            "family": family,
            "knob": knob,
            "combo": combo_dict(profile, combo, QUANT_PROFILES[combo.quant]),
            "e2e_lift_vs_default": metrics,
        }

    for quant_name in profile.eligible_quant:
        if quant_name == "native":
            continue
        combo = replace(base, quant=quant_name)
        rows.append(row("kv_quantization", quant_name, combo))
    for chunk in profile.chunks:
        if chunk == profile.baseline_chunk:
            continue
        rows.append(row("chunk_geometry", chunk.label(), replace(base, chunk=chunk)))
    for mtp in mtp_configs(profile, include_conditional):
        if mtp == base.mtp:
            continue
        if mtp.conditional_prs():
            family = "mtp_exact_switch_conditional"
        elif mtp.enabled and (mtp.width_learning or mtp.early_drafts or mtp.columns_as_rows):
            family = "mtp_exact_switch"
        else:
            family = "mtp_depth"
        rows.append(row(family, mtp.label(), replace(base, mtp=mtp)))
    return rows


def chunk_stripe_flags(chunk: ChunkGeometry) -> list[str]:
    flags = ["--prefill-chunk", str(chunk.prefill_chunk)]
    if chunk.solo_stripe is not None:
        flags += ["--solo-stripe", str(chunk.solo_stripe)]
    return flags


def arm_env(profile: ModelProfile, combo: Combination) -> dict[str, str]:
    # M5 serving/default posture is MLX_ENABLE_TF32=1 (see
    # docs/benchmarks/gemma4-row-mapped-nax-2026-10-26/README.md); CI and
    # reference-equation tests may use 0 separately for numerical checks.
    env = {"MLX_ENABLE_TF32": "1"}
    quant = QUANT_PROFILES[combo.quant]
    if quant.is_native:
        env["DARKBLOOM_CBV2_KV_QUANTIZATION"] = "native"
    else:
        env["DARKBLOOM_CBV2_KV_QUANTIZATION"] = quant.live_switch_value
    env.update(combo.mtp.env(profile))
    return env


def arm_cli(combo: Combination) -> list[str]:
    args = chunk_stripe_flags(combo.chunk)
    if combo.mtp.mode == "fixed" and combo.mtp.depth > 0:
        args += ["--mtp-depth", str(combo.mtp.depth)]
    return args


def benchcbv2_example_arguments(combo: Combination) -> list[str] | None:
    """Parse-valid BenchCBv2 campaign argv for native fixed/off arms."""
    if combo.quant != "native" or combo.mtp.mode not in ("off", "fixed"):
        return None
    if combo.mtp.conditional_prs():
        return None
    stock_geometry = combo.chunk.prefill_chunk == 512 and combo.chunk.solo_stripe is None
    if combo.mtp.mode == "off":
        profile = "stock" if stock_geometry else "full"
    else:
        profile = "decode" if stock_geometry else "full"
    args = [
        "--model",
        "/path/to/model",
        "--mode",
        "correctness",
        "--profile",
        profile,
        *chunk_stripe_flags(combo.chunk),
    ]
    if combo.mtp.mode == "fixed" and combo.mtp.depth > 0:
        args += ["--mtp-depth", str(combo.mtp.depth), "--output-parity", "fast"]
    args += [
        "--prompt-file",
        "/path/to/prompt.json",
        "--receipt",
        "/path/to/receipt.json",
        "--steps",
        "1024",
        "--model-revision",
        "0" * 40,
        "--mlx-swift-revision",
        "0" * 40,
        "--gpu-lock-owner",
        "sw59-bench",
    ]
    return args


def build_abba_plan(profile: ModelProfile, search_result: dict[str, Any]) -> dict[str, Any]:
    def combo_from_row(row: dict[str, Any]) -> Combination:
        c = row["combo"]
        return Combination(
            profile_key=profile.key,
            quant=c["quant"],
            chunk=ChunkGeometry(**c["chunk"]),
            mtp=MTPConfig(**c["mtp"]),
        )

    best = combo_from_row(search_result["robust"][0])
    default = production_default_combo(profile)
    parent = parent_combo(profile)
    of_rows = one_factor(profile)

    def best_in_families(families: tuple[str, ...]) -> Combination | None:
        candidates = [r for r in of_rows if r["family"] in families]
        if not candidates:
            return None
        best_row = max(
            candidates,
            key=lambda r: statistics.fmean(r["e2e_lift_vs_default"].values()),
        )
        return combo_from_row(best_row)

    best_mtp = best_in_families(("mtp_depth", "mtp_exact_switch")) or best
    best_chunk = best_in_families(("chunk_geometry",)) or best

    arms: dict[str, Combination] = {
        "prod_default": default,
        "parent_all_off": parent,
        "mtp_best": best_mtp,
        "chunk_best": best_chunk,
    }
    for quant_name in ("k8v8", "k8v4", "balanced"):
        if quant_name in profile.eligible_quant:
            arms[f"quant_{quant_name}"] = replace(default, quant=quant_name)
    arms["mtp_chunk_no_quant"] = replace(best_mtp, chunk=best_chunk.chunk, quant="native")
    arms["robust_best"] = best
    quality_first_quant = "k8v8" if "k8v8" in profile.eligible_quant else profile.eligible_quant[-1]
    arms["robust_best_with_quality_first_quant"] = replace(best, quant=quality_first_quant)

    arm_records = []
    for name, combo in arms.items():
        example_args = benchcbv2_example_arguments(combo)
        if example_args is not None:
            runner = "BenchCBv2+env"
            command = "swift run -c release BenchCBv2 " + " ".join(example_args)
        elif combo.mtp.conditional_prs():
            runner = (
                "provider-serving (requires unmerged "
                + ", ".join(combo.mtp.conditional_prs())
                + "; not present on base 70a1522f)"
            )
            command = None
        else:
            runner = "provider-serving (adaptive depth or KV quantization)"
            command = None
        abba_schedule = []
        for block, order in enumerate((["A", "B", "B", "A"], ["B", "A", "A", "B"]), 1):
            for slot, role in enumerate(order, 1):
                abba_schedule.append(
                    {
                        "block": block,
                        "slot": slot,
                        "role": role,
                        "arm": "prod_default" if role == "A" else name,
                    }
                )
        arm_records.append(
            {
                "arm": name,
                "combo": combo_dict(profile, combo, QUANT_PROFILES[combo.quant]),
                "label": combo.label(),
                "env": arm_env(profile, combo),
                "engine_config": combo.mtp.engine_config(),
                "benchcbv2_args": arm_cli(combo),
                "runner": runner,
                "example_arguments": example_args,
                "example_command": command,
                "requires_unmerged_prs": combo.mtp.conditional_prs(),
                "gates": required_gates(profile, combo),
                "abba_schedule": abba_schedule,
            }
        )

    schedule = {
        "note": "Each candidate arm is run against prod_default in two counterbalanced ABBA blocks; see arm_records[*].abba_schedule.",
        "total_measurements_per_arm": 8,
    }

    return {
        "profile": profile.key,
        "label": "GPU/M5 UNRUN — offline plan only",
        "baseline_chunk": search_result["baseline_chunk"],
        "baseline_assumption": search_result["assumptions"]["baseline_assumption"],
        "serving_posture": {
            "MLX_ENABLE_TF32": "1",
            "source": "M5 serving/default posture (docs/benchmarks/gemma4-row-mapped-nax-2026-10-26/README.md); CI policy is 0 and numerical reference checks follow their own test doc.",
        },
        "gates": {
            "G0_rollback_all_off": [
                "With every candidate env key unset (or 0/off), reproduce parent tokens byte-for-byte and confirm no new branch executes.",
                "Record git SHA 70a1522f-derived build, mlx-swift revision, metallib hash, binary hash, weights hash, chip/OS and host load.",
                "No shared default changed; restore exact parent profile to roll back.",
                "Performance arms run M5 serving posture MLX_ENABLE_TF32=1; any numerical/reference check that uses MLX_ENABLE_TF32=0 (per its test doc) is a separate measurement and both postures must be recorded.",
            ],
            "G1_token_parity_and_mtp_witness": [
                "Plain vs MTP on: greedy and fixed-seed sampled; B=1,2,3,4; delayed arrivals; restored prefixes; chunked continuation; mixed prefill+decode; assistant prompt replay; warm-ups; natural and forced draft rejection; repeated runs.",
                "Assert exact token equality to the all-off parent route for MTP depth/switches (G1 hypothesis: must be proven, not assumed), and assert metrics rounds > 0, acceptedTokens > 0, verify width histogram and switch witness counters.",
                "Base rectangular target-authoritative fast mode does not claim a byte-identical stream to optimized AR (a near-tie divergence is recorded in benchmarks/qwen36-a3b/OPTIMIZATION_LEDGER.md); if G1 sees a mismatch, use .rectangularExact / --output-parity byte-exact for the byte-identical route or classify the change as numeric requiring G2. Any unexplained mismatch rejects the arm.",
            ],
            "G1b_switch_witness_and_rollback": [
                "Each new switch has a witness proving it engaged only in its arm; unset, 0/false/no/off and non-1 values restore parent behavior and the all-off route reproduces parent tokens.",
                "DARKBLOOM_CBV2_MTP_WIDTH_LEARNING / DARKBLOOM_CBV2_MTP_EARLY_DRAFTS require unmerged PR #628 (SW-23); DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS requires unmerged PR #630 (SW-27). They do not exist on base 70a1522f, are excluded from the default on-base plan, and are inert there (G1b witness zero).",
                "MTP depth is an engine-config choice (fixedDraftTokens/maxDraftTokens); set maxAutomaticRectangularTokens to a verified envelope and prove MTP rounds actually occurred before attributing any timing.",
            ],
            "G2_quality": QUALITY_GATE,
            "G4_contention_capacity_memory": [
                "Mixed arrivals: 1 and 3 decoding streams beside 320-token, 2K and 32K arrivals; record worst token gap, decode speed during overlap, new-request TTFT, per-request and aggregate throughput.",
                "Capacity/long context: 32K and 128K if memory allows; peak GPU memory measured during the cell plus bytesInUse (bytesInUse alone is not a peak-memory proof).",
                "Same-KV-grant maximum concurrent sequences for each quantization profile; page reuse after cancellation and delayed arrivals; restored-prefix hits.",
                "Qwen4 512 MiB paged segment eligibility applies only to unquantized eligible M5 A3B pools; packed pools keep the 64 MiB serving segment and must be compared with that recorded.",
            ],
            "G3_abba_performance": {
                "arms": arm_records,
                "blocked_sequence": "Per arm: block 1 A B B A, block 2 B A A B (8 measurements per arm, 4 per role); same host/weights/build across A and B; randomize candidate arm order across blocks; at least 1 warm-up per arm before timing.",
                "cells": [
                    "TTFT/prefill: prompt 2048, 8192, 32768 tokens; output 64; B=1; solo stripe and mixed cells separated.",
                    "Decode: prompt 2048 and 32768; output 512 tokens (>=512 output); B=1,2,4; greedy and seeded sampled; MTP acceptance/depth/width histogram and committed tokens per round.",
                    "Mixed contention: 1 and 3 decoding streams beside 320-token, 2K and 32K arrivals; worst token gap, new-request TTFT, decode speed during overlap, OpenRouter-style e2e tok/s, aggregate output/s.",
                    "Long context/capacity: 32K and 128K if memory allows; peak memory, bytesInUse, maximum concurrent sequences at the same KV grant, delayed arrivals and restored-prefix hits.",
                ],
                "provenance": [
                    "build/model/mlx-swift revisions",
                    "metallib + binary + weights SHA-256",
                    "chip, macOS, host load, thermal state, GPU lock owner",
                    "prompt file SHA-256 and fixed seeds",
                    "env snapshot and engine config for each arm",
                    "raw receipts per run; no overwrites",
                ],
                "metrics": [
                    "TTFT p50/p95",
                    "decode tok/s median and ITL p50/p95",
                    "OpenRouter-style e2e tok/s = output tokens / (last token time - request time)",
                    "prefill tok/s",
                    "peak GPU memory during the cell",
                    "MTP rounds, accepted tokens, committed goodput, verify width histogram",
                    "all-off token parity status",
                ],
                "decision_rule": [
                    "Use paired log-ratios of B/A within each block; report median and bootstrap 95% CI per cell.",
                    "Keep an arm only if parity/quality gates pass, lower CI bound of target-cell speedup > 1.01, no cell regresses beyond the noise floor (use A/A CV and a 2% guard), and peak memory stays inside the cell budget.",
                    "A quantized or changed-grid arm never ships on speed alone: it needs the G2 quality gate and owner/Captain approval; keep default off until then.",
                    "If witness counters are zero or the feature is inactive, invalidate the arm instead of claiming a neutral result.",
                ],
                "stop_rules": [
                    "Any token or rollback mismatch stops the arm before timing.",
                    "Any quality gate failure rejects the quantized/changed-grid arm.",
                    "A/A drift above 2% CV invalidates the block; re-run rather than cherry-pick.",
                    "No arm is enabled by this repo change; serving rollout remains a provider/owner decision.",
                ],
            },
        },
        "dispatch_sites": [
            "prefill: chunk grid, solo stripe, mixed-step budget, company partition, demanded checkpoints",
            "decode: B=1..4, MTP draft/verify L=1..k and B>1 cohorts, delayed arrivals, restored prefixes",
            "mixed prefill+decode and chunked continuation",
            "prefix/checkpoint capture and restore; assistant prompt replay; warm-ups",
            "KV quantization: live packed attention, Qwen4 selected gather, mixed attention, native recent band retirement",
            "quantized ordinary decode chaining disabled during retirement with MTP",
            "Qwen4 paged segment 512 MiB only for eligible unquantized A3B pools; packed pools keep 64 MiB serving segment",
        ],
        "schedule": schedule,
    }


def calibrate_receipts(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(paths):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        pm = data.get("phaseMetrics")
        if not isinstance(pm, dict):
            continue
        generated = pm.get("generatedTokens")
        first = pm.get("firstTokenAt")
        last = pm.get("lastTokenAt")
        submitted = pm.get("submittedAt")
        row: dict[str, Any] = {
            "file": str(path),
            "mtpDepth": data.get("mtpDepth"),
            "prefillChunk": data.get("prefillChunk"),
            "profile": data.get("profile"),
            "promptTokens": pm.get("promptTokens"),
            "generatedTokens": generated,
            "peakMemoryBytes": data.get("peakMemoryBytes"),
        }
        if isinstance(first, (int, float)) and isinstance(submitted, (int, float)):
            row["ttftMs"] = (first - submitted) * 1000.0
        if isinstance(first, (int, float)) and isinstance(last, (int, float)) and isinstance(generated, (int, float)):
            if generated > 1 and last > first:
                row["decodeTokensPerSecond"] = (generated - 1) / (last - first)
            else:
                row["decodeTokensPerSecond"] = 0.0
        rows.append(row)
    return rows


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def brief_availability(combo: dict[str, Any]) -> str:
    prs = combo.get("required_unmerged_prs") or []
    return "base" if not prs else "conditional_unmerged:" + ",".join(prs)


def search_markdown(results: dict[str, dict[str, Any]]) -> str:
    parts = [
        "# MTP × KV quantization × chunk geometry offline search",
        "",
        f"GPU/M5 evidence: **{GPU_EVIDENCE}** (offline planning model; no measured speed claims).",
        f"Base: `{BASE_COMMIT}`.",
        "Default search covers only switches present on the base commit; SW-23/SW-27 switches from unmerged PR #628/#630 are excluded unless `--include-conditional` is passed and are labeled conditional.",
        "",
    ]
    for key, result in results.items():
        parts += [f"## {key}", ""]
        parts.append(
            "Planning assumptions: base decode "
            f"{result['assumptions']['base_decode_tps']} tok/s, base prefill "
            f"{result['assumptions']['base_prefill_tps']} tok/s, "
            f"{result['assumptions']['scenario_count']} scenario points, "
            f"{result['combo_count']} eligible combinations; "
            f"baseline {result['assumptions']['baseline_chunk']}; "
            f"conditional switches {'included' if result['assumptions']['include_conditional_switches'] else 'excluded'}."
        )
        parts.append("")
        parts.append(result["assumptions"]["notes"])
        parts.append("")
        parts.append(f"**Baseline assumption:** {result['assumptions']['baseline_assumption']}")
        parts.append("")
        if "baseline_sensitivity" in result:
            grids = list(next(iter(result["baseline_sensitivity"].values())).keys())
            sens_rows = []
            for baseline, row in result["baseline_sensitivity"].items():
                sens_rows.append(
                    [baseline] + [f"{row[grid]:.3f}" if grid != baseline else "1.000" for grid in grids]
                )
            parts += ["### Baseline-grid sensitivity (median lift of adaptive/native combo vs production default at that baseline, geometric mean over workloads/scenarios)", ""]
            parts.append(format_table(["baseline grid"] + [f"cand {grid}" for grid in grids], sens_rows))
            parts.append("")
        parts += ["### Quantization memory ratio (packed + native recent band vs native)", ""]
        mem_rows = []
        for quant_name, mem in result["quant_memory"].items():
            row = [quant_name, str(mem.get("identity"))]
            if "32768" in mem:
                for ctx in ("64", "128", "1024", "8192", "32768", "131072"):
                    ratio = mem[ctx]["ratio_effective_vs_native"]
                    row.append(f"{ratio * 100:.1f}%")
                row.append(f"{mem['32768']['native_bytes'] / (1 << 20):.1f}")
                row.append(f"{mem['32768']['effective_bytes'] / (1 << 20):.1f}")
            else:
                row += ["-"] * 6 + [f"{mem.get('ratio_packed_only', 1.0) * 100:.1f}% (packed-only)", "-"]
            mem_rows.append(row)
        parts.append(
            format_table(
                ["KV", "identity", "64", "128", "1K", "8K", "32K", "128K", "native MiB@32K", "effective MiB@32K"],
                mem_rows,
            )
        )
        parts.append("")
        for workload_name, rows in result["rankings"].items():
            parts += [f"### Top combos — {workload_name}", ""]
            table_rows = []
            for row in rows[:8]:
                c = row["combo"]
                table_rows.append(
                    [
                        str(row["rank"]),
                        c["quant"],
                        c["chunk_label"],
                        c["mtp_label"],
                        brief_availability(c),
                        f"{row['median_lift_vs_parent']:.3f} / p10 {row['p10_lift_vs_parent']:.3f}",
                        f"{row['median_lift_vs_default']:.3f} / p10 {row['p10_lift_vs_default']:.3f}",
                        f"{row['win_rate_vs_default'] * 100:.1f}%",
                        ", ".join(c["gates"]),
                    ]
                )
            parts.append(
                format_table(
                    ["#", "KV", "chunk", "MTP", "availability", "lift vs parent", "lift vs default", "wins vs default", "gates"],
                    table_rows,
                )
            )
            parts.append("")
        parts += ["### Token-parity hypothesis combos (MTP only, native KV, unchanged chunk; G1 must prove exactness, byte-exact route available)", ""]
        exact_rows = []
        for row in result["token_parity_rankings"]["solo_decode"][:8]:
            c = row["combo"]
            exact_rows.append(
                [
                    c["mtp_label"],
                    brief_availability(c),
                    f"{row['median_lift_vs_default']:.3f}",
                    f"{row['p10_lift_vs_default']:.3f}",
                    f"{row['win_rate_vs_default'] * 100:.1f}%",
                    ", ".join(c["gates"]),
                ]
            )
        parts.append(format_table(["MTP", "availability", "solo decode lift vs default", "p10", "wins", "gates"], exact_rows))
        parts.append("")
        parts += ["### Robust ranking (geometric mean over workloads/scenarios)", ""]
        table_rows = []
        for row in result["robust"][:10]:
            c = row["combo"]
            table_rows.append(
                [
                    str(row["rank"]),
                    c["quant"],
                    c["chunk_label"],
                    c["mtp_label"],
                    brief_availability(c),
                    f"{row['combined_median_lift_vs_parent']:.3f} / p10 {row['combined_p10_lift_vs_parent']:.3f}",
                    f"{row['combined_median_lift_vs_default']:.3f} / p10 {row['combined_p10_lift_vs_default']:.3f}",
                    c["quality_class"],
                ]
            )
        parts.append(
            format_table(
                ["#", "KV", "chunk", "MTP", "availability", "vs parent", "vs default", "quality class"],
                table_rows,
            )
        )
        parts.append("")
        parts += ["### One-factor impact at base scenario (relative to production default)", ""]
        of_rows = []
        for row in result["one_factor"]:
            lifts = row["e2e_lift_vs_default"]
            of_rows.append(
                [
                    row["family"],
                    row["knob"],
                    brief_availability(row["combo"]),
                    f"{lifts['solo_decode']:.3f}",
                    f"{lifts['solo_long_prefill']:.3f}",
                    f"{lifts['mixed_batch4']:.3f}",
                    row["combo"]["quality_class"],
                    ", ".join(row["combo"]["gates"]),
                ]
            )
        parts.append(
            format_table(
                ["family", "knob", "availability", "solo decode", "long prefill", "mixed B4", "quality class", "gates"],
                of_rows,
            )
        )
        parts.append("")
    return "\n".join(parts)


def plan_markdown(results: dict[str, dict[str, Any]], plans: dict[str, dict[str, Any]]) -> str:
    parts = [
        "# ABBA benchmark plan (GPU/M5 UNRUN)",
        "",
        f"Base: `{BASE_COMMIT}`. This plan is generated by `scripts/mtp_kv_chunk_search.py plan`.",
        "No benchmark was executed; every candidate arm is subject to G0-G4 before any enable decision.",
        "Default plan covers only switches present on base 70a1522f; SW-23/SW-27 switches require unmerged PR #628/#630 and are excluded unless `--include-conditional` is passed.",
        "",
    ]
    for key, plan in plans.items():
        parts += [f"## {key}", ""]
        parts.append(f"**Baseline assumption:** {plan['baseline_assumption']}")
        parts.append("")
        parts.append(f"**Serving posture:** MLX_ENABLE_TF32={plan['serving_posture']['MLX_ENABLE_TF32']} ({plan['serving_posture']['source']})")
        parts.append("")
        parts += ["### Arms", ""]
        table_rows = []
        for arm in plan["gates"]["G3_abba_performance"]["arms"]:
            c = arm["combo"]
            env_text = " ".join(f"{k}={v}" for k, v in arm["env"].items())
            table_rows.append(
                [
                    arm["arm"],
                    c["quant"],
                    c["chunk_label"],
                    c["mtp_label"],
                    brief_availability(c),
                    arm["runner"],
                    env_text,
                    ", ".join(arm["gates"]),
                ]
            )
        parts.append(format_table(["arm", "KV", "chunk", "MTP", "availability", "runner", "env", "gates"], table_rows))
        parts.append("")
        for arm in plan["gates"]["G3_abba_performance"]["arms"]:
            if arm.get("example_command"):
                parts.append(f"- `{arm['arm']}` example (BenchCBv2 parser-valid campaign argv): `{arm['example_command']}`")
        parts.append("")
        parts += ["### Gates", ""]
        for gate, steps in plan["gates"].items():
            if gate == "G3_abba_performance":
                continue
            parts += [f"#### {gate}", ""]
            if isinstance(steps, list):
                parts += [f"- {step}" for step in steps]
            else:
                parts += ["```json", json.dumps(steps, indent=2), "```"]
            parts.append("")
        perf = plan["gates"]["G3_abba_performance"]
        parts += ["#### G3_abba_performance", ""]
        parts += [f"**Sequence**: {perf['blocked_sequence']}", ""]
        parts += ["**Cells**:", ""]
        parts += [f"- {cell}" for cell in perf["cells"]]
        parts.append("")
        parts += ["**Decision rule**:", ""]
        parts += [f"- {rule}" for rule in perf["decision_rule"]]
        parts.append("")
        parts += ["**Stop rules**:", ""]
        parts += [f"- {rule}" for rule in perf["stop_rules"]]
        parts.append("")
        parts += ["### Dispatch sites to trace", ""]
        parts += [f"- {site}" for site in plan["dispatch_sites"]]
        parts.append("")
    return "\n".join(parts)


def example_commands_fixture(plans: dict[str, dict[str, Any]]) -> dict[str, Any]:
    arms = []
    for model, plan in plans.items():
        for arm in plan["gates"]["G3_abba_performance"]["arms"]:
            if arm.get("example_arguments") is not None:
                arms.append(
                    {
                        "profile": model,
                        "arm": arm["arm"],
                        "exampleArguments": arm["example_arguments"],
                    }
                )
    return {
        "schema": "mtp-kv-chunk-benchcbv2-examples/v1",
        "base_commit": BASE_COMMIT,
        "note": "Fed to the real Swift BenchOptions.parse by Tests/BenchCBv2Tests/BenchCBv2SearchPlanTests.swift.",
        "arms": arms,
    }


def write_text(path: str | None, text: str) -> None:
    if path:
        Path(path).write_text(text)
        print(f"wrote {path}")
    else:
        print(text)


def run_searches(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    models = args.model or list(MODEL_PROFILES)
    results = {}
    for model in models:
        profile = MODEL_PROFILES[model]
        baseline_grid = (
            args.qwen4_baseline_grid if profile.chunk_domain == "fixed_grid" else None
        )
        results[model] = search_profile(
            profile,
            include_conditional=args.include_conditional,
            baseline_grid=baseline_grid,
        )
    return results


def cmd_search(args: argparse.Namespace) -> int:
    results = run_searches(args)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "base_commit": BASE_COMMIT,
                    "gpu_evidence": GPU_EVIDENCE,
                    "include_conditional_switches": args.include_conditional,
                    "qwen4_baseline_grid": args.qwen4_baseline_grid,
                    "results": results,
                },
                indent=2,
            )
        )
        print(f"wrote {args.json_out}")
    md = search_markdown(results)
    write_text(args.markdown_out, md)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    results = run_searches(args)
    plans = {m: build_abba_plan(MODEL_PROFILES[m], results[m]) for m in results}
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "base_commit": BASE_COMMIT,
                    "gpu_evidence": GPU_EVIDENCE,
                    "include_conditional_switches": args.include_conditional,
                    "qwen4_baseline_grid": args.qwen4_baseline_grid,
                    "quality_gate": QUALITY_GATE,
                    "results": results,
                    "plans": plans,
                },
                indent=2,
            )
        )
        print(f"wrote {args.json_out}")
    if args.fixture_out:
        Path(args.fixture_out).write_text(
            json.dumps(example_commands_fixture(plans), indent=2) + "\n"
        )
        print(f"wrote {args.fixture_out}")
    md = plan_markdown(results, plans)
    write_text(args.markdown_out, md)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    root = Path(args.receipts)
    if not root.exists():
        print(f"receipts path does not exist: {root}", file=sys.stderr)
        return 2
    paths = [root] if root.is_file() else list(root.rglob("*.json"))
    rows = calibrate_receipts(paths)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.json_out}")
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                str(row.get("file")),
                str(row.get("mtpDepth")),
                str(row.get("prefillChunk")),
                f"{row.get('ttftMs', 0):.1f}" if row.get("ttftMs") is not None else "-",
                f"{row.get('decodeTokensPerSecond', 0):.1f}"
                if row.get("decodeTokensPerSecond") is not None
                else "-",
            ]
        )
    print(format_table(["file", "depth", "chunk", "TTFT ms", "decode tok/s"], table_rows))
    return 0


def self_test() -> None:
    assert packed_bytes_per_token_per_layer(QUANT_PROFILES["balanced"], 256, 2) == 2 * (160 + 160)
    assert native_bytes_per_token_per_layer(2, 256) == 2 * 256 * 2 * 2
    for hd in (64, 128, 256, 512):
        native = native_bytes_per_token_per_layer(1, hd)
        balanced = packed_bytes_per_token_per_layer(QUANT_PROFILES["balanced"], hd, 1)
        assert abs(balanced / native - 0.3125) < 1e-12
        k8v4 = packed_bytes_per_token_per_layer(QUANT_PROFILES["k8v4"], hd, 1)
        assert abs(k8v4 / native - 0.4375) < 1e-12
        k8v8 = packed_bytes_per_token_per_layer(QUANT_PROFILES["k8v8"], hd, 1)
        assert abs(k8v8 / native - 0.5625) < 1e-12
    q = MODEL_PROFILES["qwen4-35b-a3b"]
    assert q.mtp_default_max_drafts == 3
    mem = kv_memory_for_sequence(q, QUANT_PROFILES["balanced"], 32768)
    assert 0.31 < mem["ratio_effective_vs_native"] < 0.32
    assert prefill_prior_ms(8192, 8192) < prefill_prior_ms(2048, 8192)
    assert prefill_prior_ms(8192, 32768) < prefill_prior_ms(512, 32768)
    s = BASE_SCENARIO
    assert mtp_round_speedup(0, MTPConfig("off", max_drafts=3), s) == 1.0
    speedups = [mtp_round_speedup(k, MTPConfig("fixed", depth=k), s) for k in range(1, 4)]
    assert 1.0 < min(speedups) < max(speedups) < 2.0
    fixed3 = Combination("qwen4-35b-a3b", "native", q.baseline_chunk, MTPConfig("fixed", depth=2))
    parent = parent_combo(q)
    w = WORKLOADS[0]
    assert evaluate(q, fixed3, w, s)["e2e_tps"] > evaluate(q, parent, w, s)["e2e_tps"]
    res = search_profile(q)
    assert res["robust"][0]["combo"]["gates"]
    assert res["rankings"]["solo_decode"][0]["rank"] == 1
    plan = build_abba_plan(q, res)
    assert plan["gates"]["G3_abba_performance"]["arms"]
    assert QUALITY_GATE["required_measurements"]
    print("self-test ok")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_search_options(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model", action="append", choices=sorted(MODEL_PROFILES))
        parser.add_argument(
            "--include-conditional",
            action="store_true",
            help="include SW-23/SW-27 switches from unmerged PR #628/#630 (off-base; labeled)",
        )
        parser.add_argument(
            "--qwen4-baseline-grid",
            type=int,
            choices=[grid for grid in (512, 1024, 2048, 4096, 8192)],
            default=2048,
            help="assumed Qwen4 provider production grid (SDK default is 512; assumption is labeled)",
        )
        parser.add_argument("--json-out")
        parser.add_argument("--markdown-out")

    search = sub.add_parser("search", help="enumerate and rank combinations offline")
    add_search_options(search)
    search.set_defaults(func=cmd_search)

    plan = sub.add_parser("plan", help="emit the ABBA benchmark plan and arm matrix")
    add_search_options(plan)
    plan.add_argument("--fixture-out", help="write parser-validation argv fixture JSON")
    plan.set_defaults(func=cmd_plan)

    calibrate = sub.add_parser("calibrate", help="extract TTFT/decode rates from receipt JSON files")
    calibrate.add_argument("--receipts", required=True)
    calibrate.add_argument("--json-out")
    calibrate.set_defaults(func=cmd_calibrate)

    st = sub.add_parser("self-test", help="run built-in arithmetic sanity checks")
    st.set_defaults(func=lambda _args: (self_test(), 0)[1])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
