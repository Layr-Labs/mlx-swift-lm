#!/usr/bin/env python3
"""Qwen4 BIG-02 throughput ABBA and parity protocol harness.

Offline planner, receipt validator and paired-statistics evaluator for the
Qwen4 throughput program (BIG-02). It never launches BenchCBv2 or a provider,
never touches a GPU, model, service or network, and never invents hardware
evidence: with no receipts every cell reports UNRUN.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
PROTOCOL_DOC = "docs/qwen4/throughput-abba-protocol.md"
BASE_SDK_PIN = "70a1522f847e706f9e9bb7052df9cfe4f2cb2d48"
BASE_BRANCH = "feat/qwen4-ms-cache-hits"
PROVIDER_BASE_PIN = "5c319f4caa55a3379434b8127447f23496a8d4f5"
CHIP_PREFIXES = ("Apple M5 Max", "Apple M5 Ultra")
HEX_RE = re.compile(r"^[0-9a-f]+$")
UINT_RE = re.compile(r"^[0-9]+$")
MTP_ROUTE_RE = re.compile(
    r"^inline-fixed-k(?P<depth>\d+),verify=(?P<verify>[a-z_]+),"
    r"rounds=(?P<rounds>\d+),proposed=(?P<proposed>\d+),"
    r"accepted=(?P<accepted>\d+),emitted=(?P<emitted>\d+)$"
)
VERIFICATION_ROUTE = {
    "fast": "rectangular-target-authoritative",
    "byte-exact": "rectangular-timewise-byte-exact",
}
VERIFY_MODE = {"fast": "rectangular", "byte-exact": "rectangular_exact"}
ENV_PREFIXES = (
    "DARKBLOOM_",
    "MLX_",
    "GEMMA4_",
    "QWEN4_",
    "MTP_",
    "CBV2_",
)
FORBIDDEN_ENV_PREFIXES = ("DYLD_", "MTL_", "METAL_", "HOME", "PATH")
ENV_SCRUB_PREFIXES = ["DARKBLOOM_", "MLX_", "DYLD_", "MTL_", "METAL_"]
FORBIDDEN_ENV_SUBSTRINGS = ("SECRET", "PASSWORD", "API_KEY", "ACCESS_KEY", "PRIVATE_KEY", "CREDENTIAL")

EXACT_PACKAGE_KEY = "DARKBLOOM_QWEN4_EXACT_PACKAGE"
CONSTITUENT_ROLLBACK = {
    "HC_RPT8": ("DARKBLOOM_QWEN4_HC_RPT8", "0"),
    "MOE_FRONT_PAIRED": ("DARKBLOOM_QWEN4_MOE_FRONT_PAIRED", "0"),
    "GDN_STEP_ROWS": ("DARKBLOOM_QWEN4_GDN_STEP_ROWS", "4"),
    "GDN_DEFER_Y": ("DARKBLOOM_QWEN4_GDN_DEFER_Y", "0"),
    "QSA_STRIDED_KV": ("DARKBLOOM_QWEN4_QSA_STRIDED_KV", "0"),
    "SPARSE_SELECT_WIDE": ("DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE", "0"),
}
OFF_VALUES = {
    EXACT_PACKAGE_KEY: "0",
    **{key: value for key, value in CONSTITUENT_ROLLBACK.values()},
    "DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC": "0",
    "DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING": "0",
    "DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER": "0",
    "DARKBLOOM_QWEN4_ROUTER_PREFILL": "0",
    "DARKBLOOM_CBV2_MTP_WIDTH_LEARNING": "0",
    "DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS": "0",
    "DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE": "0",
    "DARKBLOOM_CBV2_MIXED_STEP_SINGLE_PROMPT_CHUNK": "0",
}

ARM_ENVS = {
    "A": {},
    "B": {EXACT_PACKAGE_KEY: "1"},
    "C": {
        EXACT_PACKAGE_KEY: "1",
        "DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC": "1",
        "DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING": "1",
        "DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER": "1",
        "DARKBLOOM_QWEN4_ROUTER_PREFILL": "1",
    },
    "D": {
        EXACT_PACKAGE_KEY: "1",
        "DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC": "1",
        "DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING": "1",
        "DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER": "1",
        "DARKBLOOM_QWEN4_ROUTER_PREFILL": "1",
        "DARKBLOOM_CBV2_MTP_WIDTH_LEARNING": "1",
        "DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS": "1",
    },
    "E": {
        EXACT_PACKAGE_KEY: "1",
        "DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC": "1",
        "DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING": "1",
        "DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER": "1",
        "DARKBLOOM_QWEN4_ROUTER_PREFILL": "1",
        "DARKBLOOM_CBV2_MTP_WIDTH_LEARNING": "1",
        "DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS": "1",
        "DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE": "1",
        "DARKBLOOM_CBV2_MIXED_STEP_SINGLE_PROMPT_CHUNK": "1",
    },
}

ARM_DESCRIPTIONS = {
    "A": {
        "label": "parent-defaults",
        "campaign_enabled": True,
        "status": "base 70a1522f parent path; all candidate switches unset or off",
        "sources": ["Pinned base"],
    },
    "B": {
        "label": "big-02-exact-package",
        "campaign_enabled": True,
        "status": "BIG-02 local head 9829040e (unpushed, independent review pending); provider forwarding c40ad47e25",
        "sources": ["reports/BIG-02.md", "docs/qwen4/exact-package.md (BIG-02 branch)"],
        "rollback_env": {EXACT_PACKAGE_KEY: "0"},
    },
    "C": {
        "label": "selector-moe-gdn",
        "campaign_enabled": True,
        "status": "Draft PR heads SW-24 #629 0bf28fe6, SW-25 #640 fb125d17, SW-35 #638 e1da9d56 (qualification unrun)",
        "sources": ["reports/SW-24.md", "reports/SW-25.md", "reports/SW-35.md"],
    },
    "D": {
        "label": "mtp-width-carry",
        "campaign_enabled": True,
        "status": "Draft PR heads SW-23 #628 26144aa8, SW-34 #637 c1226f83 (qualification unrun)",
        "sources": ["reports/SW-23.md", "reports/SW-34.md"],
    },
    "E": {
        "label": "mixed-batching",
        "campaign_enabled": False,
        "status": "SW-33 #635 64d61d18 + SW-28 #643 d879cd5e; requires external mixed/concurrent provider driver",
        "sources": ["reports/SW-33.md", "reports/SW-28.md"],
    },
}

ROLLBACK_ALL_ENV = dict(OFF_VALUES)

THROUGHPUT_BUCKETS = {
    "4k": {"min_tokens": 3500, "max_tokens": 5000},
    "16k": {"min_tokens": 14000, "max_tokens": 18000},
    "64k": {"min_tokens": 58000, "max_tokens": 68000},
}
PROVIDER_200K_BUCKET = {"min_tokens": 190000, "max_tokens": 215000}
PARITY_BUCKETS = {
    **THROUGHPUT_BUCKETS,
    "any": {"min_tokens": 1, "max_tokens": 70000},
    "262k": {"min_tokens": 250000, "max_tokens": 275000},
    "524k": {"min_tokens": 500000, "max_tokens": 545000},
}
THERMAL_ALLOWED = ("nominal", "fair")
DRIFT_THRESHOLD = 0.10
MULTIPLICITY_ALPHA = 0.05
MIN_BLOCKS = 3
PLAN_DEFAULT_BLOCKS = 6

CELL_CONFIGS = (
    {
        "suffix": "decode-plain",
        "profile": "stock",
        "mtp_depth": 0,
        "prefill_chunk": 512,
        "solo_stripe": None,
        "output_parity": None,
        "primary_metric": "decode_tps",
        "target_route": "pinned-default",
        "decode_route": "pinned-default",
        "mtp_active": False,
    },
    {
        "suffix": "decode-mtp3",
        "profile": "decode",
        "mtp_depth": 3,
        "prefill_chunk": 512,
        "solo_stripe": None,
        "output_parity": "fast",
        "primary_metric": "decode_tps",
        "target_route": "row-owned-E256-K8+main-direct-expert-reduction",
        "decode_route": "inline-mtp",
        "mtp_active": True,
    },
    {
        "suffix": "prefill",
        "profile": "prefill",
        "mtp_depth": 0,
        "prefill_chunk": 4096,
        "solo_stripe": None,
        "output_parity": None,
        "primary_metric": "prefill_tps",
        "target_route": "pinned-default",
        "decode_route": "pinned-default",
        "mtp_active": False,
    },
    {
        "suffix": "full-mtp3",
        "profile": "full",
        "mtp_depth": 3,
        "prefill_chunk": 4096,
        "solo_stripe": None,
        "output_parity": "fast",
        "primary_metric": "e2e_tps",
        "target_route": "row-owned-E256-K8+main-direct-expert-reduction",
        "decode_route": "inline-mtp",
        "mtp_active": True,
    },
)

GATE_TABLE = {
    ("A", "B"): {
        "decode-plain": (1.02, 1.00),
        "decode-mtp3": (1.02, 1.00),
        "prefill": (1.00, 0.98),
        "full-mtp3": (1.02, 1.00),
    },
    ("B", "C"): {
        "decode-plain": (1.03, 1.00),
        "decode-mtp3": (1.03, 1.00),
        "prefill": (1.02, 1.00),
        "full-mtp3": (1.03, 1.00),
    },
    ("C", "D"): {
        "decode-plain": (1.00, 0.98),
        "decode-mtp3": (1.03, 1.00),
        "prefill": (1.00, 0.98),
        "full-mtp3": (1.03, 1.00),
    },
}


class AbbaError(Exception):
    """Input, plan, receipt or protocol validation failure."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AbbaError(message)


def require_nonplaceholder_hex(value: Any, lengths: range, label: str) -> None:
    require(is_hex(value, lengths), f"{label} invalid")
    require(not is_placeholder_hex(value), f"{label} is a placeholder hash")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_int_list(tokens: list[int]) -> str:
    return sha256_text(canonical_json(tokens))


def plan_sha256(plan: dict[str, Any]) -> str:
    return sha256_text(canonical_json(plan))


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_hex(value: Any, lengths: range) -> bool:
    return (
        isinstance(value, str)
        and len(value) in lengths
        and HEX_RE.fullmatch(value) is not None
    )


def is_placeholder_hex(value: str) -> bool:
    if len(set(value)) <= 2:
        return True
    repeated = "0123456789abcdef" * 4
    return value in repeated or repeated.startswith(value) or value in repeated * 2


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise AbbaError(f"missing file: {path}") from error
    except json.JSONDecodeError as error:
        raise AbbaError(f"invalid JSON in {path}: {error}") from error


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_env_overrides(env: dict[str, str], label: str) -> None:
    require(isinstance(env, dict), f"{label}: env must be an object")
    for key, value in env.items():
        require(isinstance(key, str) and isinstance(value, str), f"{label}: env entries must be strings")
        require(
            any(key.startswith(prefix) for prefix in ENV_PREFIXES),
            f"{label}: env key {key} outside allowed prefixes",
        )
        require(
            not any(key.startswith(prefix) for prefix in FORBIDDEN_ENV_PREFIXES),
            f"{label}: env key {key} is a forbidden override",
        )
        require(
            not any(part in key.upper() for part in FORBIDDEN_ENV_SUBSTRINGS),
            f"{label}: env key {key} looks secret-like",
        )
        require(value != "", f"{label}: empty env value for {key}; unset means absent")


def cell_route_expectations(cell: dict[str, Any]) -> dict[str, Any]:
    mtp = "disabled"
    if cell["mtp_depth"] > 0:
        mtp = f"inline-fixed-k{cell['mtp_depth']},verify={VERIFY_MODE[cell['output_parity']]}"
    prefill = f"chunk={cell['prefill_chunk']},solo-stripe={cell['solo_stripe'] if cell['solo_stripe'] is not None else 'off'}"
    return {
        "engine": "v2-contiguous",
        "target": cell["target_route"],
        "prefill": prefill,
        "decode": cell["decode_route"],
        "mtp_prefix": None if mtp == "disabled" else mtp,
        "mtp_active": cell["mtp_active"],
    }


def build_throughput_cells() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for bucket, bounds in THROUGHPUT_BUCKETS.items():
        for config in CELL_CONFIGS:
            cell = {
                "id": f"q4-{bucket}-{config['suffix']}",
                "driver": "benchcbv2-campaign",
                "prompt_bucket": bucket,
                "prompt_min_tokens": bounds["min_tokens"],
                "prompt_max_tokens": bounds["max_tokens"],
                "profile": config["profile"],
                "mtp_depth": config["mtp_depth"],
                "prefill_chunk": config["prefill_chunk"],
                "solo_stripe": config["solo_stripe"],
                "output_parity": config["output_parity"],
                "steps": 1024,
                "kv_gb": 16,
                "primary_metric": config["primary_metric"],
                "lower_is_better": False,
                "target_route": config["target_route"],
                "decode_route": config["decode_route"],
                "mtp_active": config["mtp_active"],
            }
            cell["route_expect"] = cell_route_expectations(cell)
            cells.append(cell)
    return cells


def build_throughput_comparisons(cells: list[dict[str, Any]], blocks: int) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for (baseline, candidate), gate_map in GATE_TABLE.items():
        for cell in cells:
            suffix = next(config["suffix"] for config in CELL_CONFIGS if cell["id"].endswith(config["suffix"]))
            min_speedup, min_ci_lower = gate_map[suffix]
            comparisons.append(
                {
                    "id": f"{baseline}-to-{candidate}/{cell['id']}",
                    "driver": "benchcbv2-campaign",
                    "baseline": baseline,
                    "candidate": candidate,
                    "cell": cell["id"],
                    "primary_metric": cell["primary_metric"],
                    "blocks": blocks,
                    "warmup_samples": 1,
                    "min_blocks_for_mde": 6,
                    "primary_claim": min_speedup > 1.0,
                    "gates": {
                        "min_speedup": min_speedup,
                        "min_ci_lower": min_ci_lower,
                        "max_peak_memory_ratio": 1.05,
                    },
                }
            )
    return comparisons


def grid_rows(knobs: list[str], rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        require(set(row.keys()) == set(knobs), f"parity grid row keys {sorted(row)} != knobs {sorted(knobs)}")
        out.append(dict(row))
    return out


BASE_KNOBS = [
    "mode",
    "seed",
    "batch_size",
    "mtp_depth",
    "output_parity",
    "prompt_bucket",
    "prefill_chunk",
]


def build_parity_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    base_arms = ["A", "B", "C", "D", "E"]

    def add(
        scenario_id: str,
        dispatch_site: str,
        driver: str,
        knobs: list[str],
        rows: list[dict[str, Any]],
        arms: list[str] | None = None,
        rollback_key: str | None = None,
        min_repeats: int = 2,
        note: str = "",
        required_route_witness: str | None = None,
    ) -> None:
        projected = []
        for row in rows:
            missing = [knob for knob in knobs if knob not in row]
            require(not missing, f"parity scenario {scenario_id} grid row missing {missing}")
            projected.append({knob: row[knob] for knob in knobs})
        scenarios.append(
            {
                "id": scenario_id,
                "dispatch_site": dispatch_site,
                "driver": driver,
                "arms": arms if arms is not None else base_arms,
                "knobs": knobs,
                "grid": grid_rows(knobs, projected),
                "min_repeats": min_repeats,
                "rollback_key": rollback_key,
                "required_route_witness": required_route_witness,
                "note": note,
                "expected": "tokens identical to arm A for every arm, config and repeat",
            }
        )

    def base(mode: str = "greedy", seed: Any = None, batch: int = 1, mtp: int = 0,
             parity: Any = None, bucket: str = "4k", chunk: int = 512, **extra: Any) -> dict[str, Any]:
        row = {
            "mode": mode,
            "seed": seed,
            "batch_size": batch,
            "mtp_depth": mtp,
            "output_parity": parity,
            "prompt_bucket": bucket,
            "prefill_chunk": chunk,
        }
        row.update(extra)
        return row

    add("prefill-greedy", "prefill", "benchcbv2-campaign", BASE_KNOBS, [
        base(bucket=bucket, chunk=4096) for bucket in ("4k", "16k", "64k")
    ])
    add("prefill-sampled", "prefill", "benchcbv2-campaign", BASE_KNOBS, [
        base(mode="sampled", seed=20261216, bucket=bucket, chunk=4096) for bucket in ("4k", "16k", "64k")
    ])
    add("decode-plain-greedy", "decode", "benchcbv2-campaign", BASE_KNOBS, [
        base(bucket=bucket) for bucket in ("4k", "16k", "64k")
    ])
    add("decode-plain-sampled", "decode", "benchcbv2-campaign", BASE_KNOBS, [
        base(mode="sampled", seed=20261216, bucket=bucket) for bucket in ("4k", "16k", "64k")
    ])
    add("decode-mtp-greedy", "decode/MTP verify", "benchcbv2-campaign", BASE_KNOBS, [
        base(bucket=bucket, mtp=depth, parity="fast")
        for bucket in ("4k", "16k", "64k") for depth in (1, 2, 3)
    ])
    add("decode-mtp-sampled", "decode/MTP verify", "benchcbv2-campaign", BASE_KNOBS, [
        base(mode="sampled", seed=20261216, bucket=bucket, mtp=depth, parity="fast")
        for bucket in ("4k", "16k") for depth in (1, 2, 3)
    ])
    add("decode-mtp-byte-exact", "MTP verify byte-exact", "benchcbv2-campaign", BASE_KNOBS, [
        base(bucket="4k", mtp=3, parity="byte-exact")
    ])
    rejection_knobs = BASE_KNOBS + ["draft_rejection"]
    add("decode-mtp-draft-rejection", "MTP draft/verify rejection", "benchcbv2-campaign", rejection_knobs, [
        base(bucket="4k", mtp=3, parity="fast", draft_rejection=kind)
        for kind in ("natural", "forced-full", "forced-partial")
    ])
    add("batch-plain", "batched decode", "sw42-provider-pin-abba", BASE_KNOBS, [
        base(bucket="4k", batch=batch) for batch in (1, 2, 3, 4)
    ])
    add("batch-mtp-cohort", "MTP cohort verify B>1", "sw42-provider-pin-abba", BASE_KNOBS, [
        base(bucket="4k", batch=batch, mtp=3, parity="fast") for batch in (2, 3, 4)
    ])
    arrivals_knobs = [
        "mode",
        "seed",
        "mtp_depth",
        "output_parity",
        "prompt_bucket",
        "prefill_chunk",
        "incumbents",
        "arrival_tokens",
    ]
    add("delayed-arrivals", "mixed prefill+decode delayed arrivals", "sw42-provider-pin-abba", arrivals_knobs, [
        base(bucket="any", mtp=mtp, parity="fast" if mtp > 0 else None,
             incumbents=incumbents, arrival_tokens=arrival)
        for incumbents in (1, 3) for arrival in (320, 2048, 32768) for mtp in (0, 3)
    ])
    add("mixed-prefill-decode", "mixed prefill+decode step", "sw42-provider-pin-abba", BASE_KNOBS, [
        base(bucket="4k", batch=2, mtp=mtp, parity="fast" if mtp > 0 else None, chunk=4096)
        for mtp in (0, 3)
    ])
    add("chunked-continuation", "chunked prefill continuation", "benchcbv2-campaign", BASE_KNOBS, [
        base(bucket="16k", chunk=chunk) for chunk in (512, 2048, 4096, 8192)
    ])
    prefix_knobs = BASE_KNOBS + ["prefix_mode"]
    add("prefix-capture-restore", "prefix capture/restore", "sw42-provider-pin-abba", prefix_knobs, [
        base(bucket=bucket, mtp=mtp, parity="fast" if mtp > 0 else None, prefix_mode=mode)
        for bucket in ("4k", "16k") for mtp in (0, 3) for mode in ("cold", "restored")
    ])
    add("next-step-kv", "next-step KV state", "sw42-provider-pin-abba", BASE_KNOBS, [
        base(bucket="4k", mtp=mtp, parity="fast" if mtp > 0 else None)
        for mtp in (0, 3)
    ], note="Next-step KV state/carry parity across arms.")
    boundary_knobs = BASE_KNOBS + ["boundary"]
    add("page-partition-segment-sliding-ring", "paged KV page/partition/segment/sliding-ring boundaries",
        "sw42-provider-pin-abba", boundary_knobs, [
            base(bucket="4k", boundary=kind)
            for kind in ("page", "partition", "segment", "sliding-ring")
        ])
    restore_knobs = BASE_KNOBS + ["restore_source"]
    add("ssd-vs-ram-restore", "cold vs warm RAM/SSD restore", "sw42-provider-pin-abba", restore_knobs, [
        base(bucket="4k", mtp=mtp, parity="fast" if mtp > 0 else None, restore_source=source)
        for mtp in (0, 3) for source in ("cold", "ram", "ssd")
    ])
    add("long-context-parity", "long-context 262K/524K prefill/decode", "sw42-provider-pin-abba", BASE_KNOBS, [
        base(bucket=bucket, mtp=mtp, parity="fast" if mtp > 0 else None, chunk=4096)
        for bucket in ("262k", "524k") for mtp in (0, 3)
    ], note="Requires memory headroom; 524K is governed by the same exactness gate.")
    replay_knobs = BASE_KNOBS + ["replay_kind"]
    add("assistant-prompt-replay", "assistant prompt replay", "sw42-provider-pin-abba", replay_knobs, [
        base(bucket="any", replay_kind="assistant-tool-history")
    ])
    warmup_knobs = BASE_KNOBS + ["warmup_steps"]
    add("warmup-stability", "warm-ups", "benchcbv2-campaign", warmup_knobs, [
        base(bucket="4k", mtp=3, parity="fast", warmup_steps=8)
    ])
    add("wide-mtp-route-witness", "wide MTP / qmv_wide route witness", "benchcbv2-campaign", BASE_KNOBS, [
        base(bucket="4k", mtp=3, parity="fast")
    ], required_route_witness="qmv_wide")
    add("rollback-all-off", "all-off rollback", "benchcbv2-campaign", BASE_KNOBS, [
        base(bucket="4k", mtp=mtp, parity="fast" if mtp > 0 else None)
        for mtp in (0, 3)
    ], arms=["A", "ALL-OFF"], note="Every candidate switch at its rollback/off value.")
    for key, (_, rollback_value) in CONSTITUENT_ROLLBACK.items():
        add(
            f"rollback-{key}",
            "per-key rollback",
            "benchcbv2-campaign",
            BASE_KNOBS,
            [
                base(bucket="4k", mtp=mtp, parity="fast" if mtp > 0 else None)
                for mtp in (0, 3)
            ],
            arms=["A", "B-rollback"],
            rollback_key=key,
            note=f"{key}={rollback_value} with {EXACT_PACKAGE_KEY}=1.",
        )
    return scenarios


def build_equivalence_groups() -> list[dict[str, Any]]:
    return [
        {
            "id": "plain-vs-mtp-greedy",
            "scenarios": ["decode-plain-greedy", "decode-mtp-greedy", "decode-mtp-byte-exact"],
            "match": ["arm", "mode", "seed", "batch_size", "prompt_bucket", "prefill_chunk", "prompt_sha256"],
            "vary": "mtp_depth+output_parity",
            "note": "plain and every MTP variant (fast and byte-exact) emit identical tokens for the same prompt",
        },
        {
            "id": "plain-vs-mtp-sampled",
            "scenarios": ["decode-plain-sampled", "decode-mtp-sampled"],
            "match": ["arm", "mode", "seed", "batch_size", "prompt_bucket", "prefill_chunk", "prompt_sha256"],
            "vary": "mtp_depth",
            "note": "plain and every MTP depth emit identical fixed-seed sampled tokens",
        },
        {
            "id": "chunk-invariance",
            "scenarios": ["chunked-continuation"],
            "match": ["arm", "mode", "seed", "batch_size", "prompt_bucket", "mtp_depth",
                      "output_parity", "prompt_sha256"],
            "vary": "prefill_chunk",
            "note": "prefill chunk size does not change continuation tokens",
        },
        {
            "id": "prefix-cold-vs-restored",
            "scenarios": ["prefix-capture-restore"],
            "match": ["arm", "mode", "seed", "batch_size", "prompt_bucket", "mtp_depth",
                      "output_parity", "prefill_chunk", "prompt_sha256"],
            "vary": "prefix_mode",
            "note": "restored prefix emits the same tokens as the cold run",
        },
        {
            "id": "restore-source-invariance",
            "scenarios": ["ssd-vs-ram-restore"],
            "match": ["arm", "mode", "seed", "batch_size", "prompt_bucket", "mtp_depth",
                      "output_parity", "prefill_chunk", "prompt_sha256"],
            "vary": "restore_source",
            "note": "cold, RAM restore and SSD restore emit the same tokens",
        },
    ]


def build_plan(blocks: int = PLAN_DEFAULT_BLOCKS) -> dict[str, Any]:
    require(blocks >= MIN_BLOCKS, f"blocks must be >= {MIN_BLOCKS}")
    cells = build_throughput_cells()
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_id": "big-02-qwen4-throughput-abba",
        "protocol": PROTOCOL_DOC,
        "created_for": "BIG-02 (Qwen4 throughput overhaul) .28 qualification",
        "base": {
            "repo": "Layr-Labs/mlx-swift-lm",
            "branch": BASE_BRANCH,
            "sdk_pin": BASE_SDK_PIN,
            "provider_base": PROVIDER_BASE_PIN,
            "note": "Base pins only. A lane plan pins one candidate SDK commit with all arms default-off.",
        },
        "target": {
            "production_baseline_tps": 68,
            "goal_openrouter_e2e_tps": 100,
            "goal_scope": "provider-level OpenRouter-style end-to-end throughput; engine receipts below are inputs, not the top-line number",
            "prompt_buckets": sorted(THROUGHPUT_BUCKETS),
        },
        "hardware_scope": {
            "chip_prefixes": list(CHIP_PREFIXES),
            "refuse_other_chips": True,
            "requires_exclusive_gpu_lease": True,
            "requires_clean_host": "no darkbloom/omlx/provider processes or heavy builds, load per core <= 0.5, AC power, >=20 GiB free disk, exclusive GPU lease, thermal pressure nominal/fair, fresh process per sample",
        },
        "unrun_status": "UNRUN: no M5 Max or M5 Ultra lane is assigned to W2-02; every throughput and parity cell stays UNRUN until a pinned lane run produces receipts.",
        "external_review_prerequisites": [
            "Arm B DARKBLOOM_QWEN4_EXACT_PACKAGE is local BIG-02 9829040e; provider forwarding branch 80110be721.",
            "Arm C/D/E switches are in draft PRs SW-24/25/35/23/34/33/28; exact semantics and rollback precedence require re-verification when those land at a pinned candidate head.",
        ],
        "arms": {
            arm: {
                "label": ARM_DESCRIPTIONS[arm]["label"],
                "env": ARM_ENVS[arm],
                "campaign_enabled": ARM_DESCRIPTIONS[arm]["campaign_enabled"],
                "status": ARM_DESCRIPTIONS[arm]["status"],
                "sources": ARM_DESCRIPTIONS[arm]["sources"],
                **({"rollback_env": ARM_DESCRIPTIONS[arm]["rollback_env"]} if "rollback_env" in ARM_DESCRIPTIONS[arm] else {}),
            }
            for arm in ARM_ENVS
        },
        "external_arms": {
            "F": {
                "label": "engine-stack-plus-cache-routing",
                "env": None,
                "status": "provider-level cache hits, admission and routing (BIG-01/BIG-04); measured only on production-style provider canary, not in engine receipts",
            }
        },
        "rollback": {
            "all_off_env": ROLLBACK_ALL_ENV,
            "constituent_rollback_values": {
                key: {"env_key": env_key, "rollback_value": value}
                for key, (env_key, value) in CONSTITUENT_ROLLBACK.items()
            },
            "foreground": "unset the switch or set its rollback value; parent environment and dispatch are restored byte for byte",
            "installed_service": "persist off words only where LaunchAgent forwards them (HC_RPT8, SPARSE_SELECT_WIDE); for whole-package rollback remove DARKBLOOM_QWEN4_EXACT_PACKAGE and regenerate the plist before restart",
            "checkpoint_identity": "provider hashes DARKBLOOM_QWEN4_* env into complete-checkpoint numerics fingerprint; toggles select a new namespace (safe extra invalidation)",
        },
        "throughput_cells": cells,
        "throughput_comparisons": build_throughput_comparisons(cells, blocks),
        "external_cells": [
            {
                "id": "q4-200k-prefill",
                "driver": "provider-pin-abba",
                "prompt_bucket": "200k",
                "status": "BLOCKED",
                "owner": "SW-42 (d-inference qualify-pin-abba) + BIG-05 provider lane",
                "blocker": "BenchCBv2 CampaignReceipt.validate() caps promptTokenIDs at 80...70,000 (Sources/BenchCBv2Core/BenchCBv2RealModel.swift), so 200K prompts cannot use benchcbv2-campaign. SW-42 code accepts arbitrary prefill lengths but its current example/plan defines only a prefill-4k cell ([4096]); add 4K-300K provider cells at exact pins or a separately reviewed emitter.",
            },
            {
                "id": "q4-200k-decode-mtp3",
                "driver": "provider-pin-abba",
                "prompt_bucket": "200k",
                "status": "BLOCKED",
                "owner": "SW-42 (d-inference qualify-pin-abba) + BIG-05 provider lane",
                "blocker": "Same 70,000-token campaign receipt cap as q4-200k-prefill; 200K decode/MTP needs SW-42 provider runtime cells added above 4K at exact pins.",
            },
            {
                "id": "q4-provider-runtime-b1-b4",
                "driver": "sw42-provider-pin-abba",
                "status": "BLOCKED",
                "owner": "SW-42 (d-inference qualify-pin-abba) + BIG-05 provider lane",
                "blocker": "BenchCBv2 campaign fixes maxConcurrentRequests=1 (campaignSchedulerConfig); B=1-4, delayed arrivals, mixed prefill+decode and restored prefixes need SW-42 provider runtime-concurrency cells at exact pins (SW-42 is local/review pending and has no clean arm builds yet).",
            },
            {
                "id": "q4-provider-shared-contention",
                "driver": "shared-mac-provider-driver",
                "status": "BLOCKED",
                "owner": "BIG-04 + a dedicated busy-host provider lane",
                "blocker": "SW-42's run guard refuses busy hosts/providers (correct for clean ABBA), so the shared-Mac contention grid (320/2K/32K arrivals beside 1 and 3 decoders on a co-loaded Mac) requires a separate busy/shared-Mac provider driver and BIG-04 admission/cache levers.",
            },
            {
                "id": "q4-arm-e-mixed-batching",
                "driver": "sw42-provider-pin-abba",
                "status": "BLOCKED",
                "blocker": "SW-33 and SW-28 gate mixed/concurrent rows; single-request BenchCBv2 campaign cannot engage them, so arm E has no campaign speed gate.",
            },
            {
                "id": "q4-arm-f-cache-routing",
                "driver": "provider-canary",
                "status": "UNRUN",
                "blocker": "BIG-01 cache-hit and BIG-04 admission/routing levers are provider/coordinator level; engine receipts cannot measure them.",
            },
        ],
        "parity_buckets": PARITY_BUCKETS,
        "parity_scenarios": build_parity_scenarios(),
        "parity_equivalence_groups": build_equivalence_groups(),
        "sdk_static_requirements": [
            "Qwen4ExactPackageTests",
            "Qwen4KillSwitchDocTests",
            "Qwen4KernelVariantGuardTests",
            "Qwen4PerformanceDefaultsTests",
            "constituent kernel suites for HC_RPT8, MOE_FRONT_PAIRED, GDN_STEP_ROWS, GDN_DEFER_Y, QSA_STRIDED_KV, SPARSE_SELECT_WIDE",
        ],
        "agents_section7_coverage": {
            "plain_vs_mtp_greedy_sampled": [
                "decode-plain-greedy", "decode-mtp-greedy", "decode-plain-sampled", "decode-mtp-sampled",
                "decode-mtp-byte-exact",
            ],
            "forced_full_and_partial_draft_rejection": ["decode-mtp-draft-rejection"],
            "next_step_kv": ["next-step-kv"],
            "page_partition_segment_sliding_ring": ["page-partition-segment-sliding-ring"],
            "cold_warm_ssd_ram_restore": ["ssd-vs-ram-restore", "prefix-capture-restore"],
            "long_context_262k_524k": ["long-context-parity"],
            "wide_mtp_qmv_wide_route_witness": ["wide-mtp-route-witness"],
            "batch_b1_to_b4": ["batch-plain", "batch-mtp-cohort"],
            "delayed_arrivals": ["delayed-arrivals"],
            "restored_prefixes": ["prefix-capture-restore", "ssd-vs-ram-restore"],
            "assistant_prompt_replay": ["assistant-prompt-replay"],
            "warmups": ["warmup-stability"],
            "rollback_all_off_and_per_key": [
                "rollback-all-off", "rollback-HC_RPT8", "rollback-MOE_FRONT_PAIRED",
                "rollback-GDN_STEP_ROWS", "rollback-GDN_DEFER_Y", "rollback-QSA_STRIDED_KV",
                "rollback-SPARSE_SELECT_WIDE",
            ],
        },
        "statistics": {
            "blocks_default": blocks,
            "min_blocks_for_ci": 3,
            "recommended_blocks_for_mde": 6,
            "primary_claim_min_blocks": 6,
            "warmup_samples": 1,
            "fresh_process_per_sample": True,
            "paired_ratio": "candidate/baseline for higher-is-better metrics",
            "estimate": "geometric mean of block medians ratios",
            "interval": "two-sided 95% Student-t on paired log ratios",
            "sign_test": "two-sided exact sign test; primary claims require p <= 0.05",
            "mde": "approximate 80% power log-scale MDE when blocks >= 6",
            "multiplicity": {
                "policy": "holm-bonferroni",
                "alpha": MULTIPLICITY_ALPHA,
                "family": "all primary claims (comparisons with min_speedup > 1.0) across the plan",
                "guard_cells": "comparisons with min_speedup == 1.0 use the two-sided 95% CI lower bound against min_ci_lower",
            },
            "timing_contract": {
                "noise_band": "95th percentile of within-block same-arm relative half-differences |x1-x2|/mean; primary claims require geomean gain >= noise_band",
                "percentiles": "p50/p95/p99 reported per arm for primary metric and ttft_ms/decode_tps/prefill_tps/e2e_tps",
                "drift_guard": f"block-vs-block arm median drift > {DRIFT_THRESHOLD:.2f} marks the comparison CONFOUNDED and requires rerun",
                "thermal_states_allowed": list(THERMAL_ALLOWED),
                "contaminated_samples": "host.contaminated true excludes the sample with reasons; comparison stays UNRUN until rerun; unflagged guard violations are INVALID",
            },
        },
        "parity_receipt_schema": {
            "schema_version": 1,
            "kind": "qwen4-abba-parity",
            "required_keys": [
                "schema_version", "kind", "scenario", "arm", "rollback_key", "repeat",
                "config", "prompt_sha256", "prompt_tokens", "identity", "env",
                "feature_witnesses", "route_summary", "token_sha256", "mtp_activity",
            ],
            "config_keys": "exact scenario knobs set",
            "identity_required": [
                "sdk_commit", "source_revision", "mlx_swift_commit", "model_revision",
                "weights_sha256", "chip",
            ],
            "tokens": "optional local-only token id list; token_sha256 is mandatory and compared across arms and repeats",
        },
        "pins_schema": {
            "schema_version": 1,
            "required": [
                "sdk_commit", "mlx_swift_commit", "bench_binary", "bench_binary_sha256",
                "metallib_paths", "metallib_sha256", "model_path", "model_revision",
                "weights_sha256", "chip", "gpu_lock_owner", "prompts",
            ],
            "prompt_buckets": sorted(THROUGHPUT_BUCKETS),
        },
        "commands": {
            "plan": "python3 scripts/qwen4_abba.py plan --blocks 3 --out plan.json",
            "manifest": "python3 scripts/qwen4_abba.py manifest --plan plan.json --out samples.jsonl",
            "commands": "python3 scripts/qwen4_abba.py commands --plan plan.json --manifest samples.jsonl --pins pins.json --out commands.jsonl",
            "evaluate": "python3 scripts/qwen4_abba.py evaluate --plan plan.json --run-dir <run-dir> --parity-dir <parity-dir> --out-md summary.md --out-json summary.json",
            "tests": "python3 -m unittest scripts/test_qwen4_abba.py -v",
        },
    }


def validate_plan(plan: dict[str, Any]) -> None:
    require(isinstance(plan, dict), "plan must be an object")
    require(plan.get("schema_version") == SCHEMA_VERSION, "unsupported plan schema_version")
    require(plan.get("plan_id") == "big-02-qwen4-throughput-abba", "unexpected plan_id")
    require(isinstance(plan.get("arms"), dict), "plan arms missing")
    require(set(plan["arms"]) == set(ARM_ENVS), "plan arms mismatch protocol arms")
    for arm, spec in plan["arms"].items():
        require(isinstance(spec, dict), f"arm {arm} must be an object")
        env = spec.get("env")
        validate_env_overrides(env, f"arm {arm}")
        require(env == ARM_ENVS[arm], f"arm {arm} env differs from protocol arms")
    cells = plan.get("throughput_cells")
    require(isinstance(cells, list) and cells, "plan throughput_cells missing")
    cell_ids = [cell["id"] for cell in cells]
    require(len(cell_ids) == len(set(cell_ids)), "duplicate throughput cell id")
    for cell in cells:
        require(cell.get("driver") == "benchcbv2-campaign", f"cell {cell.get('id')} driver must be benchcbv2-campaign")
        require(cell.get("steps") == 1024, f"cell {cell.get('id')} steps must be 1024")
        require(cell.get("profile") in ("stock", "prefill", "decode", "full"), f"cell {cell.get('id')} profile invalid")
        require(is_int(cell.get("mtp_depth")) and 0 <= cell["mtp_depth"] <= 4, f"cell {cell.get('id')} mtp_depth invalid")
        if cell["mtp_depth"] > 0:
            require(cell.get("output_parity") in VERIFICATION_ROUTE, f"cell {cell.get('id')} needs output_parity")
            require(cell.get("profile") in ("decode", "full"), f"cell {cell.get('id')} MTP needs decode/full profile")
        else:
            require(cell.get("output_parity") is None, f"cell {cell.get('id')} non-MTP must not set output_parity")
        if cell["profile"] == "stock":
            require(cell.get("prefill_chunk") == 512 and cell.get("solo_stripe") is None and cell["mtp_depth"] == 0,
                    f"cell {cell.get('id')} violates stock profile constraints")
        if cell["profile"] == "decode":
            require(cell.get("prefill_chunk") == 512 and cell.get("solo_stripe") is None,
                    f"cell {cell.get('id')} violates decode profile constraints")
        if cell["profile"] == "prefill":
            require(cell["mtp_depth"] == 0, f"cell {cell.get('id')} prefill profile cannot enable MTP")
        bucket = THROUGHPUT_BUCKETS.get(cell.get("prompt_bucket"))
        require(bucket is not None, f"cell {cell.get('id')} prompt bucket invalid")
        require(cell.get("prompt_min_tokens") == bucket["min_tokens"]
                and cell.get("prompt_max_tokens") == bucket["max_tokens"],
                f"cell {cell.get('id')} prompt bucket bounds mismatch")
        require(cell.get("primary_metric") in ("decode_tps", "prefill_tps", "e2e_tps"),
                f"cell {cell.get('id')} primary metric invalid")
    comparisons = plan.get("throughput_comparisons")
    require(isinstance(comparisons, list) and comparisons, "plan throughput_comparisons missing")
    cell_map = {cell["id"]: cell for cell in cells}
    seen = set()
    for comparison in comparisons:
        require(comparison.get("id") not in seen, f"duplicate comparison id {comparison.get('id')}")
        seen.add(comparison["id"])
        require(comparison.get("baseline") in plan["arms"] and comparison.get("candidate") in plan["arms"],
                f"comparison {comparison['id']} arm invalid")
        require(plan["arms"][comparison["baseline"]].get("campaign_enabled"),
                f"comparison {comparison['id']} baseline arm not campaign-enabled")
        require(plan["arms"][comparison["candidate"]].get("campaign_enabled"),
                f"comparison {comparison['id']} candidate arm not campaign-enabled")
        require(comparison.get("cell") in cell_map, f"comparison {comparison['id']} cell invalid")
        require(is_int(comparison.get("blocks")) and comparison["blocks"] >= MIN_BLOCKS,
                f"comparison {comparison['id']} blocks must be >= {MIN_BLOCKS}")
        require(is_int(comparison.get("warmup_samples")) and comparison["warmup_samples"] >= 0,
                f"comparison {comparison['id']} warmup_samples invalid")
        gates = comparison.get("gates")
        require(isinstance(gates, dict), f"comparison {comparison['id']} gates missing")
        for key in ("min_speedup", "min_ci_lower", "max_peak_memory_ratio"):
            require(is_number(gates.get(key)) and gates[key] > 0, f"comparison {comparison['id']} gate {key} invalid")
        require(comparison.get("primary_metric") == cell_map[comparison["cell"]]["primary_metric"],
                f"comparison {comparison['id']} primary metric mismatch")
    scenarios = plan.get("parity_scenarios")
    require(isinstance(scenarios, list) and scenarios, "plan parity_scenarios missing")
    scenario_ids = set()
    scenario_ids_all = {scenario.get("id") for scenario in scenarios if isinstance(scenario, dict)}
    for scenario in scenarios:
        require(scenario.get("id") not in scenario_ids, f"duplicate parity scenario {scenario.get('id')}")
        scenario_ids.add(scenario["id"])
        knobs = scenario.get("knobs")
        require(isinstance(knobs, list) and knobs, f"scenario {scenario['id']} knobs invalid")
        rows = scenario.get("grid")
        require(isinstance(rows, list) and rows, f"scenario {scenario['id']} grid empty")
        seen_rows = set()
        for row in rows:
            require(isinstance(row, dict) and set(row.keys()) == set(knobs),
                    f"scenario {scenario['id']} grid row keys mismatch")
            row_key = canonical_json(row)
            require(row_key not in seen_rows, f"scenario {scenario['id']} has duplicate grid row")
            seen_rows.add(row_key)
        require(isinstance(scenario.get("arms"), list) and scenario["arms"],
                f"scenario {scenario['id']} arms invalid")
        for arm in scenario["arms"]:
            require(arm in ("A", "B", "C", "D", "E", "ALL-OFF", "B-rollback"),
                    f"scenario {scenario['id']} arm {arm} invalid")
        require(is_int(scenario.get("min_repeats")) and scenario["min_repeats"] >= 1,
                f"scenario {scenario['id']} min_repeats invalid")
        if "B-rollback" in scenario["arms"]:
            require(scenario.get("rollback_key") in CONSTITUENT_ROLLBACK,
                    f"scenario {scenario['id']} needs valid rollback_key")
        if scenario.get("required_route_witness") is not None:
            require(isinstance(scenario["required_route_witness"], str)
                    and scenario["required_route_witness"].strip() != "",
                    f"scenario {scenario['id']} required_route_witness invalid")
    coverage = plan.get("agents_section7_coverage")
    require(isinstance(coverage, dict) and coverage, "plan agents_section7_coverage missing")
    for item, scenario_ids in coverage.items():
        require(isinstance(scenario_ids, list) and scenario_ids,
                f"agents coverage {item} must list scenarios")
        for scenario_id in scenario_ids:
            require(scenario_id in scenario_ids_all,
                    f"agents coverage {item} references unknown scenario {scenario_id}")
    buckets = plan.get("parity_buckets")
    require(isinstance(buckets, dict), "plan parity_buckets missing")
    for name, bounds in PARITY_BUCKETS.items():
        require(buckets.get(name) == bounds, f"parity bucket {name} mismatch")


def expected_scenario_arm_env(scenario: dict[str, Any], arm: str) -> dict[str, str]:
    if arm == "ALL-OFF":
        return dict(ROLLBACK_ALL_ENV)
    if arm == "B-rollback":
        key = scenario["rollback_key"]
        env_key, rollback_value = CONSTITUENT_ROLLBACK[key]
        return {EXACT_PACKAGE_KEY: "1", env_key: rollback_value}
    require(arm in ARM_ENVS, f"unknown arm {arm}")
    return dict(ARM_ENVS[arm])


def abba_order(baseline: str, candidate: str, blocks: int, warmup_samples: int) -> list[dict[str, Any]]:
    order: list[dict[str, Any]] = []
    for warmup in range(warmup_samples):
        arms = (baseline, candidate) if warmup % 2 == 0 else (candidate, baseline)
        for slot, arm in enumerate(arms):
            order.append({"arm": arm, "block": -(warmup + 1), "slot": slot, "warmup": True})
    for block in range(blocks):
        arms = (baseline, candidate, candidate, baseline) if block % 2 == 0 else (candidate, baseline, baseline, candidate)
        for slot, arm in enumerate(arms):
            order.append({"arm": arm, "block": block, "slot": slot, "warmup": False})
    return order


def expand_manifest_samples(plan: dict[str, Any]) -> list[dict[str, Any]]:
    validate_plan(plan)
    cells = {cell["id"]: cell for cell in plan["throughput_cells"]}
    samples: list[dict[str, Any]] = []
    index = 0
    for comparison in plan["throughput_comparisons"]:
        cell = cells[comparison["cell"]]
        order = abba_order(comparison["baseline"], comparison["candidate"],
                           comparison["blocks"], comparison["warmup_samples"])
        slug = comparison["id"].replace("/", "__")
        for item in order:
            arm = item["arm"]
            block = item["block"]
            slot = item["slot"]
            replay = block == -1
            receipt_name = f"receipts/{slug}/{arm}-b{block}-s{slot}.json"
            label = f"big-02-qwen4-throughput-abba/{comparison['id']}/{arm}/b{block}-s{slot}"
            samples.append(
                {
                    "sample_index": index,
                    "comparison_id": comparison["id"],
                    "cell": comparison["cell"],
                    "arm": arm,
                    "block": block,
                    "slot": slot,
                    "warmup": item["warmup"],
                    "label": label,
                    "env": dict(plan["arms"][arm]["env"]),
                    "receipt_path": receipt_name,
                    "profile": cell["profile"],
                    "mtp_depth": cell["mtp_depth"],
                    "prefill_chunk": cell["prefill_chunk"],
                    "solo_stripe": cell["solo_stripe"],
                    "output_parity": cell["output_parity"],
                    "steps": cell["steps"],
                    "kv_gb": cell["kv_gb"],
                    "prompt_bucket": cell["prompt_bucket"],
                }
            )
            index += 1
    return samples


def validate_pins(pins: dict[str, Any], plan: dict[str, Any] | None = None) -> None:
    require(isinstance(pins, dict), "pins must be an object")
    require(pins.get("schema_version") == SCHEMA_VERSION, "pins schema_version must be 1")
    require_nonplaceholder_hex(pins.get("sdk_commit"), range(40, 65), "pins sdk_commit")
    require_nonplaceholder_hex(pins.get("mlx_swift_commit"), range(40, 65), "pins mlx_swift_commit")
    require(isinstance(pins.get("bench_binary"), str) and pins["bench_binary"].startswith("/"),
            "pins bench_binary must be an absolute path")
    require_nonplaceholder_hex(pins.get("bench_binary_sha256"), range(64, 65), "pins bench_binary_sha256")
    metallib_paths = pins.get("metallib_paths")
    require(isinstance(metallib_paths, list) and metallib_paths
            and all(isinstance(path, str) and path.startswith("/") for path in metallib_paths),
            "pins metallib_paths invalid")
    require_nonplaceholder_hex(pins.get("metallib_sha256"), range(64, 65), "pins metallib_sha256")
    require(isinstance(pins.get("model_path"), str) and pins["model_path"].startswith("/"),
            "pins model_path must be an absolute path")
    require_nonplaceholder_hex(pins.get("model_revision"), range(40, 65), "pins model_revision")
    require_nonplaceholder_hex(pins.get("weights_sha256"), range(64, 65), "pins weights_sha256")
    require(pins.get("chip") in CHIP_PREFIXES, "pins chip outside Apple M5 Max/Ultra scope")
    require(isinstance(pins.get("gpu_lock_owner"), str)
            and pins["gpu_lock_owner"].strip() != "", "pins gpu_lock_owner required")
    prompts = pins.get("prompts")
    require(isinstance(prompts, dict), "pins prompts must be an object")
    for bucket in THROUGHPUT_BUCKETS:
        entry = prompts.get(bucket)
        require(isinstance(entry, dict), f"pins prompt bucket {bucket} missing")
        require(isinstance(entry.get("path"), str) and entry["path"].startswith("/"),
                f"pins prompt {bucket} path must be absolute")
        require_nonplaceholder_hex(entry.get("sha256"), range(64, 65), f"pins prompt {bucket} sha256")
        require(is_int(entry.get("min_tokens")) and is_int(entry.get("max_tokens")),
                f"pins prompt {bucket} token bounds invalid")
        require(entry["min_tokens"] == THROUGHPUT_BUCKETS[bucket]["min_tokens"]
                and entry["max_tokens"] == THROUGHPUT_BUCKETS[bucket]["max_tokens"],
                f"pins prompt {bucket} token bounds mismatch protocol")
    hashes = [
        pins["bench_binary_sha256"],
        pins["metallib_sha256"],
        pins["weights_sha256"],
        *[prompts[bucket]["sha256"] for bucket in THROUGHPUT_BUCKETS],
    ]
    for digest in hashes:
        require(not is_placeholder_hex(digest), "pins contain a placeholder hash")
    require(len(set(hashes)) == len(hashes), "pins repeat the same digest across unrelated artifacts")
    if plan is not None:
        validate_plan(plan)


def build_command(sample: dict[str, Any], pins: dict[str, Any]) -> dict[str, Any]:
    bucket = sample["prompt_bucket"]
    prompt = pins["prompts"][bucket]
    argv = [
        pins["bench_binary"],
        "--model", str(Path(pins["model_path"]).resolve()),
        "--mode", "perf",
        "--prompt-file", str(Path(prompt["path"]).resolve()),
        "--steps", str(sample["steps"]),
        "--kv-gb", str(sample["kv_gb"]),
        "--receipt", sample["receipt_path"],
        "--profile", sample["profile"],
        "--mtp-depth", str(sample["mtp_depth"]),
        "--prefill-chunk", str(sample["prefill_chunk"]),
        "--model-revision", pins["model_revision"],
        "--mlx-swift-revision", pins["mlx_swift_commit"],
        "--gpu-lock-owner", pins["gpu_lock_owner"],
        "--label", sample["label"],
    ]
    if sample["solo_stripe"] is not None:
        argv.extend(["--solo-stripe", str(sample["solo_stripe"])])
    if sample["mtp_depth"] > 0:
        argv.extend(["--output-parity", sample["output_parity"]])
    return {
        "sample_index": sample["sample_index"],
        "comparison_id": sample["comparison_id"],
        "cell": sample["cell"],
        "arm": sample["arm"],
        "block": sample["block"],
        "slot": sample["slot"],
        "warmup": sample["warmup"],
        "receipt_path": sample["receipt_path"],
        "env": sample["env"],
        "env_scrub_prefixes": list(ENV_SCRUB_PREFIXES),
        "fresh_process": True,
        "argv": argv,
    }


def parse_mtp_route(route: str) -> dict[str, int | str] | None:
    match = MTP_ROUTE_RE.fullmatch(route)
    if match is None:
        return None
    return {
        "depth": int(match.group("depth")),
        "verify": match.group("verify"),
        "rounds": int(match.group("rounds")),
        "proposed": int(match.group("proposed")),
        "accepted": int(match.group("accepted")),
        "emitted": int(match.group("emitted")),
    }


def validate_bench_receipt(
    receipt: dict[str, Any],
    cell: dict[str, Any],
    pins: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    require(isinstance(receipt, dict), f"{label}: receipt must be an object")
    required = [
        "schemaVersion", "modelPath", "modelRevision", "sourceRevision", "mlxSwiftRevision",
        "profile", "promptSHA256", "promptTokenIDs", "generatedTokenIDs",
        "requestedGeneratedTokens", "generatedText", "phaseMetrics", "prefillChunk",
        "mtpDepth", "routeSummary", "gpuLockOwner", "peakMemoryBytes",
    ]
    for key in required:
        require(key in receipt, f"{label}: campaign receipt missing {key}")
    require(receipt["schemaVersion"] == 2, f"{label}: campaign receipt schemaVersion must be 2")
    require(str(Path(receipt["modelPath"]).resolve()) == str(Path(pins["model_path"]).resolve()),
            f"{label}: receipt modelPath mismatch")
    require(receipt["modelRevision"] == pins["model_revision"], f"{label}: receipt modelRevision mismatch")
    require(is_hex(receipt["sourceRevision"], range(7, 65)), f"{label}: sourceRevision invalid")
    require(pins["sdk_commit"].startswith(receipt["sourceRevision"]),
            f"{label}: sourceRevision is not a prefix of pinned sdk_commit")
    require(receipt["mlxSwiftRevision"] == pins["mlx_swift_commit"], f"{label}: mlxSwiftRevision mismatch")
    require(receipt["profile"] == cell["profile"], f"{label}: profile mismatch")
    require(is_hex(receipt["promptSHA256"], range(64, 65)), f"{label}: promptSHA256 invalid")
    require(receipt["promptSHA256"] == pins["prompts"][cell["prompt_bucket"]]["sha256"],
            f"{label}: promptSHA256 differs from pinned prompt")
    prompt_ids = receipt["promptTokenIDs"]
    generated_ids = receipt["generatedTokenIDs"]
    require(isinstance(prompt_ids, list) and all(is_int(token) for token in prompt_ids),
            f"{label}: promptTokenIDs invalid")
    require(80 <= len(prompt_ids) <= 70_000, f"{label}: prompt outside BenchCBv2 campaign 80...70000 cap")
    require(cell["prompt_min_tokens"] <= len(prompt_ids) <= cell["prompt_max_tokens"],
            f"{label}: prompt token count outside plan bucket")
    require(isinstance(generated_ids, list) and all(is_int(token) for token in generated_ids),
            f"{label}: generatedTokenIDs invalid")
    require(isinstance(receipt["generatedText"], str), f"{label}: generatedText invalid")
    require(receipt["requestedGeneratedTokens"] == cell["steps"],
            f"{label}: requestedGeneratedTokens mismatch")
    require(len(generated_ids) == cell["steps"], f"{label}: generatedTokenIDs length mismatch")
    phase = receipt["phaseMetrics"]
    require(isinstance(phase, dict), f"{label}: phaseMetrics must be an object")
    for key in ("promptTokens", "submittedAt", "firstTokenAt", "lastTokenAt", "generatedTokens"):
        require(key in phase, f"{label}: phaseMetrics missing {key}")
    require(phase["promptTokens"] == len(prompt_ids), f"{label}: phaseMetrics.promptTokens mismatch")
    require(phase["generatedTokens"] == len(generated_ids), f"{label}: phaseMetrics.generatedTokens mismatch")
    submitted, first, last = phase["submittedAt"], phase["firstTokenAt"], phase["lastTokenAt"]
    require(all(is_number(value) and math.isfinite(value) for value in (submitted, first, last)),
            f"{label}: receipt timestamps invalid")
    require(submitted > 0 and first >= submitted and last > first, f"{label}: receipt timestamp ordering invalid")
    require(receipt["prefillChunk"] == cell["prefill_chunk"], f"{label}: prefillChunk mismatch")
    require(receipt.get("soloStripe") == cell["solo_stripe"], f"{label}: soloStripe mismatch")
    require(receipt["mtpDepth"] == cell["mtp_depth"], f"{label}: mtpDepth mismatch")
    require(receipt["gpuLockOwner"] == pins["gpu_lock_owner"],
            f"{label}: gpuLockOwner does not match pinned gpu_lock_owner")
    require(isinstance(receipt["peakMemoryBytes"], int) and not isinstance(receipt["peakMemoryBytes"], bool)
            and receipt["peakMemoryBytes"] > 0, f"{label}: peakMemoryBytes invalid")
    route = receipt["routeSummary"]
    require(isinstance(route, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in route.items()),
            f"{label}: routeSummary must be string map")
    expect = cell["route_expect"]
    require(route.get("engine") == expect["engine"], f"{label}: route engine mismatch")
    require(route.get("target") == expect["target"], f"{label}: route target mismatch")
    require(route.get("prefill") == expect["prefill"], f"{label}: route prefill mismatch")
    require(route.get("decode") == expect["decode"], f"{label}: route decode mismatch")
    if cell["mtp_depth"] > 0:
        require(receipt.get("outputParity") == cell["output_parity"],
                f"{label}: outputParity mismatch")
        require(receipt.get("verificationRoute") == VERIFICATION_ROUTE[cell["output_parity"]],
                f"{label}: verificationRoute mismatch")
        require(route.get("outputParity") == cell["output_parity"], f"{label}: route outputParity mismatch")
        require(route.get("verificationRoute") == VERIFICATION_ROUTE[cell["output_parity"]],
                f"{label}: route verificationRoute mismatch")
        mtp = parse_mtp_route(route.get("mtp", ""))
        require(mtp is not None, f"{label}: route mtp not parseable")
        require(mtp["depth"] == cell["mtp_depth"], f"{label}: route MTP depth mismatch")
        require(mtp["verify"] == VERIFY_MODE[cell["output_parity"]], f"{label}: route verify mode mismatch")
        require(mtp["rounds"] > 0 and mtp["proposed"] > 0 and mtp["emitted"] > 0,
                f"{label}: MTP activity not observed")
        require(0 <= mtp["accepted"] <= mtp["proposed"], f"{label}: MTP accepted out of range")
        require(mtp["emitted"] > 0, f"{label}: MTP emitted zero")
    else:
        require(receipt.get("outputParity") in (None, ""), f"{label}: non-MTP receipt has outputParity")
        require(receipt.get("verificationRoute") in (None, ""), f"{label}: non-MTP receipt has verificationRoute")
        require(route.get("mtp") == "disabled", f"{label}: non-MTP receipt route mtp must be disabled")
    prefill_s = first - submitted
    decode_s = last - first
    decode_tps = (phase["generatedTokens"] - 1) / decode_s
    prefill_tps = phase["promptTokens"] / prefill_s
    ttft_ms = prefill_s * 1000.0
    e2e_tps = phase["generatedTokens"] / (last - submitted)
    metrics = {
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "ttft_ms": ttft_ms,
        "e2e_tps": e2e_tps,
        "peak_memory_bytes": receipt["peakMemoryBytes"],
    }
    for name, value in metrics.items():
        require(is_number(value) and math.isfinite(value) and value > 0,
                f"{label}: derived metric {name} invalid")
    return {
        "metrics": metrics,
        "prompt_token_sha256": sha256_int_list(prompt_ids),
        "generated_token_sha256": sha256_int_list(generated_ids),
        "prompt_token_count": len(prompt_ids),
        "prompt_sha256": receipt["promptSHA256"],
        "prompt_tokens": prompt_ids,
        "generated_tokens": generated_ids,
    }


def first_divergence(left: list[int], right: list[int]) -> int | None:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def validate_sample_host(host: Any, label: str) -> tuple[bool, list[str]]:
    require(isinstance(host, dict), f"{label}: sample host snapshot missing")
    for key in ("load_per_core", "providers_running", "heavy_build_running", "ac_power",
                "disk_free_gib", "gpu_lease_acquired", "quiet_host", "thermal_pressure",
                "contaminated", "contamination_reasons"):
        require(key in host, f"{label}: sample host missing {key}")
    load = host.get("load_per_core")
    require(is_number(load) and math.isfinite(load) and load >= 0, f"{label}: host load_per_core invalid")
    require(isinstance(host.get("providers_running"), bool), f"{label}: providers_running must be bool")
    require(isinstance(host.get("heavy_build_running"), bool), f"{label}: heavy_build_running must be bool")
    require(isinstance(host.get("ac_power"), bool), f"{label}: ac_power must be bool")
    disk = host.get("disk_free_gib")
    require(is_number(disk) and math.isfinite(disk), f"{label}: disk_free_gib invalid")
    require(isinstance(host.get("gpu_lease_acquired"), bool), f"{label}: gpu_lease_acquired must be bool")
    require(isinstance(host.get("quiet_host"), bool), f"{label}: quiet_host must be bool")
    require(isinstance(host.get("thermal_pressure"), str), f"{label}: thermal_pressure must be string")
    contaminated = host.get("contaminated")
    require(isinstance(contaminated, bool), f"{label}: contaminated must be bool")
    reasons = host.get("contamination_reasons")
    require(isinstance(reasons, list) and all(isinstance(reason, str) and reason.strip() for reason in reasons),
            f"{label}: contamination_reasons must be a list of non-empty strings")
    require(not contaminated or len(reasons) > 0,
            f"{label}: contaminated sample needs contamination_reasons")
    if contaminated:
        return True, list(reasons)
    require(load <= 0.5, f"{label}: host load_per_core outside guard (0..0.5)")
    require(host.get("providers_running") is False, f"{label}: provider process running")
    require(host.get("heavy_build_running") is False, f"{label}: heavy build/test process running")
    require(host.get("ac_power") is True, f"{label}: AC power not confirmed")
    require(disk >= 20, f"{label}: free disk below 20 GiB")
    require(host.get("gpu_lease_acquired") is True, f"{label}: exclusive GPU lease not acquired")
    require(host.get("quiet_host") is True, f"{label}: quiet host not confirmed")
    require(host.get("thermal_pressure") in THERMAL_ALLOWED,
            f"{label}: thermal pressure outside allowed states")
    return False, []


def validate_run_dir(run_dir: Path, plan: dict[str, Any]) -> dict[str, Any]:
    run_meta_path = run_dir / "run.json"
    require(run_meta_path.exists(), f"run.json missing in {run_dir}")
    run_meta = read_json(run_meta_path)
    require(isinstance(run_meta, dict) and run_meta.get("schema_version") == SCHEMA_VERSION,
            "run.json schema_version must be 1")
    require(run_meta.get("plan_sha256") == plan_sha256(plan), "run.json plan_sha256 mismatch")
    pins = run_meta.get("pins")
    validate_pins(pins, plan)
    host = run_meta.get("host")
    require(isinstance(host, dict), "run.json host missing")
    require(host.get("providers_running") is False, "host guard: provider process was running")
    require(host.get("heavy_build_running") is False, "host guard: heavy build/test process was running")
    require(host.get("ac_power") is True, "host guard: AC power not confirmed")
    require(host.get("gpu_lease_acquired") is True, "host guard: exclusive GPU lease not acquired")
    require(host.get("quiet_host") is True, "host guard: quiet host not confirmed")
    disk = host.get("disk_free_gib")
    require(is_number(disk) and math.isfinite(disk) and disk >= 20,
            "host guard: free disk below 20 GiB")
    require(host.get("thermal_pressure") in THERMAL_ALLOWED,
            "host guard: thermal pressure outside allowed states")
    cleared = run_meta.get("env_cleared_prefixes")
    require(isinstance(cleared, list) and set(ENV_SCRUB_PREFIXES).issubset(set(cleared)),
            "run.json env_cleared_prefixes must include all scrub prefixes")
    samples_path = run_dir / "samples.jsonl"
    require(samples_path.exists(), f"samples.jsonl missing in {run_dir}")
    lines = [line for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise AbbaError(f"samples.jsonl line {number}: invalid JSON: {error}") from error
        require(isinstance(record, dict), f"samples.jsonl line {number}: must be an object")
        samples.append(record)
    return {"meta": run_meta, "pins": pins, "samples": samples}


def percentile(values: list[float], p: float) -> float:
    require(len(values) > 0, "percentile needs values")
    require(0 < p <= 100, "percentile must be in (0, 100]")
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(p / 100.0 * len(ordered)) - 1))
    return ordered[rank]


def mean_test_p_value(ratios: list[float], null_ratio: float) -> float | None:
    if len(ratios) < 2:
        return None
    logs = [math.log(ratio) for ratio in ratios]
    mean_log = statistics.fmean(logs)
    sd_log = statistics.stdev(logs)
    null_log = math.log(null_ratio)
    if sd_log == 0:
        if mean_log > null_log + 1e-12:
            return 0.0
        if mean_log < null_log - 1e-12:
            return 1.0
        return 0.5
    t_stat = (mean_log - null_log) / (sd_log / math.sqrt(len(logs)))
    return 1.0 - student_t_cdf(t_stat, len(logs) - 1)


def evaluate_comparison(
    comparison: dict[str, Any],
    plan: dict[str, Any],
    cell: dict[str, Any],
    pinned_samples: dict[tuple[int, int, bool, str], dict[str, Any]],
    pins: dict[str, Any],
) -> dict[str, Any]:
    expected_order = abba_order(comparison["baseline"], comparison["candidate"],
                                comparison["blocks"], comparison["warmup_samples"])
    primary_claim = comparison["gates"]["min_speedup"] > 1.0
    result: dict[str, Any] = {
        "comparison_id": comparison["id"],
        "cell": comparison["cell"],
        "baseline": comparison["baseline"],
        "candidate": comparison["candidate"],
        "primary_metric": comparison["primary_metric"],
        "primary_claim": primary_claim,
        "status": "UNRUN",
        "issues": [],
        "excluded_samples": [],
    }
    measured_blocks: list[dict[str, Any]] = []
    missing_samples = False
    fatal_issues: list[str] = []
    failed_issues: list[str] = []
    all_prompt_digests = set()
    all_token_digests = set()
    all_prompt_sha = set()
    token_reference: list[int] | None = None
    token_reference_label = ""
    arm_loads: dict[str, list[float]] = {comparison["baseline"]: [], comparison["candidate"]: []}

    for item in expected_order:
        key = (item["block"], item["slot"], item["warmup"], item["arm"])
        sample = pinned_samples.get(key)
        if sample is None:
            missing_samples = True
            result["issues"].append(f"missing scheduled sample block={item['block']} slot={item['slot']} arm={item['arm']}")
            continue
        label = f"{comparison['id']}/{item['arm']}/b{item['block']}-s{item['slot']}"
        try:
            require(sample.get("fresh_process") is True, f"{label}: sample was not a fresh process")
            pid = sample.get("process_pid")
            require(is_int(pid) and pid > 0, f"{label}: process_pid invalid")
            contaminated, reasons = validate_sample_host(sample.get("host"), label)
            if contaminated:
                result["excluded_samples"].append(
                    {"block": item["block"], "slot": item["slot"], "arm": item["arm"], "reasons": reasons}
                )
                missing_samples = True
                continue
            receipt_path = Path(sample["receipt_path"])
            require(not receipt_path.is_absolute() and ".." not in receipt_path.parts,
                    f"{label}: receipt_path must stay inside run dir")
            full_path = Path(sample["_run_dir"]) / receipt_path
            receipt = read_json(full_path)
            require(sample.get("cell") == comparison["cell"], f"{label}: sample cell mismatch")
            expected_env = plan["arms"][item["arm"]]["env"]
            require(sample.get("env") == expected_env, f"{label}: sample env mismatch for arm")
            require(sample.get("label") == f"big-02-qwen4-throughput-abba/{comparison['id']}/{item['arm']}/b{item['block']}-s{item['slot']}",
                    f"{label}: sample label mismatch")
            checked = validate_bench_receipt(receipt, cell, pins, label)
        except AbbaError as error:
            fatal_issues.append(str(error))
            continue

        metrics = checked["metrics"]
        all_prompt_digests.add(checked["prompt_token_sha256"])
        all_prompt_sha.add(checked["prompt_sha256"])
        all_token_digests.add(checked["generated_token_sha256"])
        if token_reference is None:
            token_reference = checked["generated_tokens"]
            token_reference_label = label
        else:
            divergence = first_divergence(token_reference, checked["generated_tokens"])
            if divergence is not None:
                failed_issues.append(
                    f"{label}: tokens differ from {token_reference_label} at index {divergence}"
                )
        arm_loads[item["arm"]].append(float(sample["host"]["load_per_core"]))
        if not item["warmup"]:
            measured_blocks.append(
                {
                    "block": item["block"],
                    "arm": item["arm"],
                    "metrics": metrics,
                    "load": float(sample["host"]["load_per_core"]),
                }
            )

    if fatal_issues:
        result["issues"].extend(fatal_issues)
        result["status"] = "INVALID"
        return result
    if failed_issues:
        result["issues"].extend(failed_issues)
        result["status"] = "FAILED"
        return result
    if missing_samples or len(measured_blocks) < len([item for item in expected_order if not item["warmup"]]):
        if result["excluded_samples"]:
            result["issues"].append(f"{len(result['excluded_samples'])} contaminated sample(s) excluded; rerun required")
        result["status"] = "UNRUN"
        return result
    if len(all_prompt_digests) != 1 or len(all_prompt_sha) != 1:
        result["status"] = "FAILED"
        result["issues"].append("prompt identity changed across samples")
        return result
    if len(all_token_digests) != 1:
        result["status"] = "FAILED"
        result["issues"].append("generated token digest changed across arms/blocks/repeats")
        return result

    base_loads = statistics.fmean(arm_loads[comparison["baseline"]])
    cand_loads = statistics.fmean(arm_loads[comparison["candidate"]])
    imbalance = abs(cand_loads - base_loads) / max(base_loads, cand_loads, 0.05)
    if imbalance > 0.20:
        result["status"] = "CONFOUNDED"
        result["issues"].append(f"arm load imbalance {imbalance:.3f} exceeds 0.20")
        return result

    metric = comparison["primary_metric"]
    by_block: dict[int, dict[str, list[float]]] = {}
    memory_by_block: dict[int, dict[str, list[float]]] = {}
    arm_metric_values: dict[str, dict[str, list[float]]] = {
        comparison["baseline"]: {name: [] for name in ("decode_tps", "prefill_tps", "ttft_ms", "e2e_tps", "peak_memory_bytes")},
        comparison["candidate"]: {name: [] for name in ("decode_tps", "prefill_tps", "ttft_ms", "e2e_tps", "peak_memory_bytes")},
    }
    for item in measured_blocks:
        by_block.setdefault(item["block"], {}).setdefault(item["arm"], []).append(item["metrics"][metric])
        memory_by_block.setdefault(item["block"], {}).setdefault(item["arm"], []).append(
            item["metrics"]["peak_memory_bytes"]
        )
        for name, value in item["metrics"].items():
            arm_metric_values[item["arm"]][name].append(value)
    ratios: list[float] = []
    memory_ratios: list[float] = []
    noise_terms: list[float] = []
    block_rows: list[dict[str, Any]] = []
    for block in sorted(by_block):
        base_values = by_block[block].get(comparison["baseline"], [])
        cand_values = by_block[block].get(comparison["candidate"], [])
        if len(base_values) != 2 or len(cand_values) != 2:
            result["status"] = "UNRUN"
            result["issues"].append(f"incomplete block {block}")
            return result
        for values in (base_values, cand_values):
            mean_value = statistics.fmean(values)
            if mean_value > 0:
                noise_terms.append(abs(values[0] - values[1]) / mean_value)
        base_value = statistics.median(base_values)
        cand_value = statistics.median(cand_values)
        ratio = cand_value / base_value
        ratios.append(ratio)
        base_mem = statistics.median(memory_by_block[block][comparison["baseline"]])
        cand_mem = statistics.median(memory_by_block[block][comparison["candidate"]])
        memory_ratios.append(cand_mem / base_mem)
        block_rows.append(
            {
                "block": block,
                "baseline_median": base_value,
                "candidate_median": cand_value,
                "paired_ratio": ratio,
                "peak_memory_ratio": cand_mem / base_mem,
            }
        )
    stats = paired_stats(ratios)
    stats["p_value_vs_gate_one_sided"] = mean_test_p_value(ratios, comparison["gates"]["min_speedup"])
    max_memory_ratio = max(memory_ratios)
    gates = comparison["gates"]
    noise_band = percentile(noise_terms, 95) if noise_terms else 0.0
    percentiles: dict[str, dict[str, dict[str, float]]] = {}
    for arm in (comparison["baseline"], comparison["candidate"]):
        percentiles[arm] = {}
        for name, values in arm_metric_values[arm].items():
            percentiles[arm][name] = {
                "p50": percentile(values, 50),
                "p95": percentile(values, 95),
                "p99": percentile(values, 99),
            }
    drift: dict[str, float] = {}
    for arm in (comparison["baseline"], comparison["candidate"]):
        median_key = "baseline_median" if arm == comparison["baseline"] else "candidate_median"
        medians = [row[median_key] for row in block_rows]
        minimum = min(medians)
        drift[arm] = (max(medians) - minimum) / minimum if minimum > 0 else 0.0
    max_drift = max(drift.values()) if drift else 0.0
    gate_results = {
        "point_estimate": stats["geomean"] >= gates["min_speedup"],
        "ci_lower": stats["ci_lower"] is not None and stats["ci_lower"] >= gates["min_ci_lower"],
        "peak_memory": max_memory_ratio <= gates["max_peak_memory_ratio"],
        "noise_band": (not primary_claim) or ((stats["geomean"] - 1.0) >= noise_band),
        "sign_test": (not primary_claim) or (
            stats["sign_test_p"] is not None and stats["sign_test_p"] <= MULTIPLICITY_ALPHA
        ),
        "min_blocks": len(ratios) >= MIN_BLOCKS,
    }
    if not gate_results["point_estimate"] or not gate_results["peak_memory"]:
        status = "FAILED"
    elif max_drift > DRIFT_THRESHOLD:
        status = "CONFOUNDED"
        result["issues"].append(f"block thermal/drift span {max_drift:.3f} exceeds {DRIFT_THRESHOLD:.2f}; rerun")
    elif not gate_results["min_blocks"]:
        status = "INCONCLUSIVE"
    elif not (gate_results["ci_lower"] and gate_results["noise_band"] and gate_results["sign_test"]):
        status = "INCONCLUSIVE"
    else:
        status = "VALIDATED"
    result.update(
        {
            "status": status,
            "blocks": block_rows,
            "stats": stats,
            "noise_band": noise_band,
            "percentiles": percentiles,
            "block_drift": drift,
            "max_block_drift": max_drift,
            "max_peak_memory_ratio": max_memory_ratio,
            "gate_results": gate_results,
            "gates": gates,
            "arm_load_means": {comparison["baseline"]: base_loads, comparison["candidate"]: cand_loads},
            "load_imbalance": imbalance,
            "token_sha256": next(iter(all_token_digests)),
            "prompt_token_sha256": next(iter(all_prompt_digests)),
        }
    )
    return result


def evaluate_throughput(plan: dict[str, Any], run_dir: Path | None) -> dict[str, Any]:
    validate_plan(plan)
    cells = {cell["id"]: cell for cell in plan["throughput_cells"]}
    if run_dir is None or not run_dir.exists():
        return {
            "status": "UNRUN",
            "reason": "no run directory or receipts supplied; hardware lane not assigned",
            "comparisons": [
                {
                    "comparison_id": comparison["id"],
                    "cell": comparison["cell"],
                    "baseline": comparison["baseline"],
                    "candidate": comparison["candidate"],
                    "primary_metric": comparison["primary_metric"],
                    "primary_claim": comparison["gates"]["min_speedup"] > 1.0,
                    "status": "UNRUN",
                    "issues": ["no hardware receipt"],
                }
                for comparison in plan["throughput_comparisons"]
            ],
        }
    try:
        run = validate_run_dir(run_dir, plan)
    except AbbaError as error:
        return {
            "status": "INVALID_RUN",
            "reason": str(error),
            "comparisons": [],
        }
    pins = run["pins"]
    lookup: dict[tuple[str, int, int, bool, str], dict[str, Any]] = {}
    extras: list[str] = []
    expected_samples = expand_manifest_samples(plan)
    expected_keys = {
        (sample["comparison_id"], sample["block"], sample["slot"], sample["warmup"], sample["arm"])
        for sample in expected_samples
    }
    seen_pids: set[int] = set()
    for sample in run["samples"]:
        fresh = sample.get("fresh_process")
        pid = sample.get("process_pid")
        if fresh is not True:
            extras.append(f"sample {sample.get('sample_index')} missing fresh_process=true")
        if not is_int(pid) or pid <= 0:
            extras.append(f"sample {sample.get('sample_index')} invalid process_pid")
        elif pid in seen_pids:
            extras.append(f"process_pid {pid} reused across samples; every sample needs a fresh process")
        else:
            seen_pids.add(pid)
        key = (
            sample.get("comparison_id"),
            sample.get("block"),
            sample.get("slot"),
            sample.get("warmup"),
            sample.get("arm"),
        )
        if key not in expected_keys:
            extras.append(f"unexpected sample {key}")
            continue
        if key in lookup:
            extras.append(f"duplicate sample {key}")
            continue
        sample["_run_dir"] = str(run_dir)
        lookup[key] = sample
    comparisons: list[dict[str, Any]] = []
    for comparison in plan["throughput_comparisons"]:
        pinned: dict[tuple[int, int, bool, str], dict[str, Any]] = {}
        for key, sample in lookup.items():
            if key[0] == comparison["id"]:
                pinned[(key[1], key[2], key[3], key[4])] = sample
        result = evaluate_comparison(comparison, plan, cells[comparison["cell"]], pinned, pins)
        comparisons.append(result)
    if extras:
        return {
            "status": "INVALID_RUN",
            "reason": "; ".join(extras[:5]),
            "comparisons": comparisons,
        }
    primary_indices = [i for i, comparison in enumerate(comparisons) if comparison.get("primary_claim")]
    family_size = len(primary_indices)
    scored = [
        (i, comparisons[i]["stats"]["p_value_vs_gate_one_sided"])
        for i in primary_indices
        if comparisons[i].get("stats") and comparisons[i]["stats"].get("p_value_vs_gate_one_sided") is not None
    ]
    scored.sort(key=lambda pair: (pair[1], comparisons[pair[0]]["comparison_id"]))
    multiplicity: dict[int, dict[str, Any]] = {}
    stopped = False
    for rank, (index, p_value) in enumerate(scored):
        adjusted_alpha = MULTIPLICITY_ALPHA / (family_size - rank)
        significant = (not stopped) and p_value <= adjusted_alpha
        if not significant:
            stopped = True
        multiplicity[index] = {
            "family_size": family_size,
            "holm_rank": rank,
            "adjusted_alpha": adjusted_alpha,
            "p_value": p_value,
            "significant": significant,
        }
    for index in primary_indices:
        comparison = comparisons[index]
        entry = multiplicity.get(index, {
            "family_size": family_size,
            "holm_rank": None,
            "adjusted_alpha": None,
            "p_value": None,
            "significant": False,
        })
        comparison["multiplicity"] = entry
        comparison.setdefault("gate_results", {})["multiplicity"] = entry["significant"]
        if comparison["status"] == "VALIDATED" and not entry["significant"]:
            comparison["status"] = "INCONCLUSIVE"
            comparison["issues"].append("Holm-Bonferroni multiplicity gate not met")
    statuses = {comparison["status"] for comparison in comparisons}
    if "INVALID" in statuses:
        overall = "INVALID"
    elif "FAILED" in statuses:
        overall = "FAILED"
    elif "CONFOUNDED" in statuses:
        overall = "CONFOUNDED"
    elif statuses == {"VALIDATED"}:
        overall = "VALIDATED"
    elif "INCONCLUSIVE" in statuses:
        overall = "INCONCLUSIVE"
    else:
        overall = "UNRUN"
    return {
        "status": overall,
        "pins": pins,
        "comparisons": comparisons,
        "comparison_count": len(comparisons),
        "status_counts": {status: sum(1 for c in comparisons if c["status"] == status)
                          for status in sorted(statuses)},
    }


def validate_parity_receipt(
    receipt: dict[str, Any],
    scenario: dict[str, Any],
    plan: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    require(isinstance(receipt, dict), f"{label}: parity receipt must be an object")
    for key in ("schema_version", "kind", "scenario", "arm", "rollback_key", "repeat",
                "config", "prompt_sha256", "prompt_tokens", "identity", "env",
                "feature_witnesses", "route_summary", "token_sha256", "mtp_activity"):
        require(key in receipt, f"{label}: parity receipt missing {key}")
    require(receipt.get("schema_version") == SCHEMA_VERSION, f"{label}: schema_version must be 1")
    require(receipt.get("kind") == "qwen4-abba-parity", f"{label}: kind must be qwen4-abba-parity")
    require(receipt.get("scenario") == scenario["id"], f"{label}: scenario mismatch")
    arm = receipt.get("arm")
    require(arm in scenario["arms"], f"{label}: arm {arm} not allowed for scenario {scenario['id']}")
    require(receipt.get("rollback_key") == scenario.get("rollback_key"),
            f"{label}: rollback_key mismatch")
    repeat = receipt.get("repeat")
    require(is_int(repeat) and repeat >= 1, f"{label}: repeat must be a positive integer")
    config = receipt.get("config")
    require(isinstance(config, dict), f"{label}: config must be an object")
    require(set(config.keys()) == set(scenario["knobs"]),
            f"{label}: config keys must equal scenario knobs")
    matching = [row for row in scenario["grid"] if all(config.get(knob) == row[knob] for knob in scenario["knobs"])]
    require(len(matching) == 1, f"{label}: config does not match exactly one scenario grid cell")
    grid_cell = matching[0]
    mode = config.get("mode")
    if "mode" in config:
        require(mode in ("greedy", "sampled"), f"{label}: invalid mode")
        if mode == "sampled":
            require(is_int(config.get("seed")), f"{label}: sampled mode needs integer seed")
        else:
            require(config.get("seed") is None, f"{label}: greedy mode needs null seed")
    if "batch_size" in config:
        require(is_int(config["batch_size"]) and 1 <= config["batch_size"] <= 4, f"{label}: batch_size invalid")
    if "mtp_depth" in config:
        require(is_int(config["mtp_depth"]) and 0 <= config["mtp_depth"] <= 4, f"{label}: mtp_depth invalid")
        if config["mtp_depth"] > 0:
            require(config.get("output_parity") in VERIFICATION_ROUTE,
                    f"{label}: MTP config needs output_parity")
        else:
            require(config.get("output_parity") is None, f"{label}: non-MTP config must have null output_parity")
    prompt_bucket = config.get("prompt_bucket")
    if prompt_bucket is not None:
        require(prompt_bucket in plan["parity_buckets"], f"{label}: prompt_bucket invalid")
    prompt_tokens = receipt.get("prompt_tokens")
    require(is_int(prompt_tokens) and prompt_tokens > 0, f"{label}: prompt_tokens invalid")
    if prompt_bucket in THROUGHPUT_BUCKETS or prompt_bucket in plan["parity_buckets"]:
        bounds = plan["parity_buckets"][prompt_bucket]
        require(bounds["min_tokens"] <= prompt_tokens <= bounds["max_tokens"],
                f"{label}: prompt_tokens outside bucket")
    require_nonplaceholder_hex(receipt.get("prompt_sha256"), range(64, 65), f"{label}: prompt_sha256")
    identity = receipt.get("identity")
    require(isinstance(identity, dict), f"{label}: identity must be an object")
    require_nonplaceholder_hex(identity.get("sdk_commit"), range(40, 65), f"{label}: identity.sdk_commit")
    require(is_hex(identity.get("source_revision"), range(7, 65)), f"{label}: identity.source_revision invalid")
    require(identity["sdk_commit"].startswith(identity["source_revision"]),
            f"{label}: identity.source_revision must prefix sdk_commit")
    require_nonplaceholder_hex(identity.get("mlx_swift_commit"), range(40, 65), f"{label}: identity.mlx_swift_commit")
    require_nonplaceholder_hex(identity.get("model_revision"), range(40, 65), f"{label}: identity.model_revision")
    require_nonplaceholder_hex(identity.get("weights_sha256"), range(64, 65), f"{label}: identity.weights_sha256")
    require(identity.get("chip") in CHIP_PREFIXES, f"{label}: chip outside M5 Max/Ultra scope")
    if "provider_commit" in identity and identity["provider_commit"] is not None:
        require_nonplaceholder_hex(identity["provider_commit"], range(7, 65), f"{label}: provider_commit")

    env = receipt.get("env")
    expected_env = expected_scenario_arm_env(scenario, arm)
    validate_env_overrides(env, f"{label} env")
    require(env == expected_env, f"{label}: env does not match arm plan")
    witnesses = receipt.get("feature_witnesses")
    require(isinstance(witnesses, dict), f"{label}: feature_witnesses must be an object")
    require(set(env.keys()).issubset(set(witnesses.keys())),
            f"{label}: feature_witnesses missing active env keys")
    for key in env:
        require(isinstance(witnesses[key], str) and witnesses[key].strip() != "",
                f"{label}: empty feature witness for {key}")
    for key, value in witnesses.items():
        require(isinstance(value, str) and value.strip() != "", f"{label}: empty feature witness {key}")

    mtp_depth = config.get("mtp_depth", 0)
    mtp_activity = receipt.get("mtp_activity")
    if mtp_depth > 0:
        require(isinstance(mtp_activity, dict), f"{label}: MTP config requires mtp_activity")
        for key in ("rounds", "proposed", "accepted", "emitted"):
            require(is_int(mtp_activity.get(key)) and mtp_activity[key] >= 0,
                    f"{label}: mtp_activity.{key} invalid")
        require(mtp_activity["rounds"] > 0 and mtp_activity["proposed"] > 0 and mtp_activity["emitted"] > 0,
                f"{label}: MTP activity not observed")
        require(mtp_activity["accepted"] <= mtp_activity["proposed"], f"{label}: MTP accepted invalid")
    else:
        require(mtp_activity is None, f"{label}: non-MTP config must have null mtp_activity")
    route = receipt.get("route_summary")
    require(isinstance(route, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in route.items()),
            f"{label}: route_summary must be a string map")
    if mtp_depth > 0:
        require(route.get("decode") == "inline-mtp", f"{label}: MTP route_summary decode must be inline-mtp")
        parsed = parse_mtp_route(route.get("mtp", ""))
        require(parsed is not None, f"{label}: route_summary mtp not parseable")
        require(parsed["depth"] == mtp_depth, f"{label}: route_summary MTP depth mismatch")
        require(parsed["verify"] == VERIFY_MODE[config["output_parity"]],
                f"{label}: route_summary verify mode mismatch")
        require(parsed["rounds"] > 0 and parsed["proposed"] > 0 and parsed["emitted"] > 0,
                f"{label}: route_summary MTP activity not observed")
        require(parsed["accepted"] <= parsed["proposed"], f"{label}: route_summary MTP accepted invalid")
        require(route.get("outputParity") == config["output_parity"],
                f"{label}: route_summary outputParity mismatch")
        require(route.get("verificationRoute") == VERIFICATION_ROUTE[config["output_parity"]],
                f"{label}: route_summary verificationRoute mismatch")
    else:
        require(route.get("decode") == "pinned-default", f"{label}: non-MTP route decode must be pinned-default")
        require(route.get("mtp") == "disabled", f"{label}: non-MTP route mtp must be disabled")
        require(route.get("outputParity") is None, f"{label}: non-MTP route must not set outputParity")
        require(route.get("verificationRoute") is None, f"{label}: non-MTP route must not set verificationRoute")
    required_witness = scenario.get("required_route_witness")
    if required_witness is not None:
        witness_text = " ".join(list(witnesses.values()) + [str(v) for v in route.values()])
        require(required_witness in witness_text,
                f"{label}: required route witness {required_witness} not present")

    token_sha = receipt.get("token_sha256")
    require_nonplaceholder_hex(token_sha, range(64, 65), f"{label}: token_sha256")
    tokens = receipt.get("tokens")
    if tokens is not None:
        require(isinstance(tokens, list) and tokens and all(is_int(token) for token in tokens),
                f"{label}: tokens must be non-empty int list")
        require(sha256_int_list(tokens) == token_sha, f"{label}: tokens do not match token_sha256")
    return {
        "scenario": scenario["id"],
        "arm": arm,
        "repeat": repeat,
        "grid_cell": grid_cell,
        "token_sha256": token_sha,
        "tokens": tokens,
        "prompt_sha256": receipt["prompt_sha256"],
        "identity": identity,
        "label": label,
    }


def evaluate_parity(plan: dict[str, Any], parity_dir: Path | None) -> dict[str, Any]:
    validate_plan(plan)
    scenarios = {scenario["id"]: scenario for scenario in plan["parity_scenarios"]}
    if parity_dir is None or not parity_dir.exists():
        return {
            "status": "UNRUN",
            "reason": "no parity receipt directory supplied; hardware lane not assigned",
            "required_receipts": sum(
                len(scenario["grid"]) * len(scenario["arms"]) * scenario["min_repeats"]
                for scenario in plan["parity_scenarios"]
            ),
            "receipts_present": 0,
            "issues": [],
            "scenario_results": [],
            "equivalence_results": [],
        }
    paths = sorted(parity_dir.glob("*.json"))
    if not paths:
        return {
            "status": "UNRUN",
            "reason": "parity directory has no receipts; hardware lane not assigned",
            "required_receipts": sum(
                len(scenario["grid"]) * len(scenario["arms"]) * scenario["min_repeats"]
                for scenario in plan["parity_scenarios"]
            ),
            "receipts_present": 0,
            "issues": [],
            "scenario_results": [],
            "equivalence_results": [],
        }
    issues: list[str] = []
    validated: list[dict[str, Any]] = []
    invalid_scenarios: set[str] = set()
    for path in paths:
        label = path.name
        receipt_scenario = None
        try:
            receipt = read_json(path)
            scenario_id = receipt.get("scenario") if isinstance(receipt, dict) else None
            if scenario_id in scenarios:
                receipt_scenario = scenario_id
            require(scenario_id in scenarios, f"{label}: unknown scenario {scenario_id}")
            checked = validate_parity_receipt(receipt, scenarios[scenario_id], plan, label)
            validated.append(checked)
        except AbbaError as error:
            issues.append(str(error))
            if receipt_scenario is not None:
                invalid_scenarios.add(receipt_scenario)

    global_identity_mismatch = False
    identity_digests = {canonical_json(item["identity"]) for item in validated}
    if len(identity_digests) > 1:
        issues.append("identity differs across parity receipts (rows/scenarios must share one pinned identity)")
        global_identity_mismatch = True

    # Group receipts by scenario, arm, grid cell, repeat.
    grouped: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for item in validated:
        cell_key = canonical_json(item["grid_cell"])
        key = (item["scenario"], item["arm"], cell_key, item["repeat"])
        if key in grouped:
            issues.append(f"duplicate parity receipt for {item['scenario']}/{item['arm']}/{cell_key}/repeat {item['repeat']}")
            continue
        grouped[key] = item
    by_config: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in validated:
        config_key = (item["scenario"], canonical_json(item["grid_cell"]))
        by_config.setdefault(config_key, []).append(item)

    scenario_results: list[dict[str, Any]] = []
    for scenario_id, scenario in scenarios.items():
        expected_count = len(scenario["grid"]) * len(scenario["arms"]) * scenario["min_repeats"]
        present = [item for item in validated if item["scenario"] == scenario_id]
        scenario_issues = [issue for issue in issues if scenario_id in issue]
        missing: list[str] = []
        for grid_cell in scenario["grid"]:
            cell_key = canonical_json(grid_cell)
            for arm in scenario["arms"]:
                for repeat in range(1, scenario["min_repeats"] + 1):
                    if (scenario_id, arm, cell_key, repeat) not in grouped:
                        missing.append(f"{arm}/{cell_key}/repeat{repeat}")
        # Exactness within each scenario/grid config.
        failed = False
        for grid_cell in scenario["grid"]:
            cell_key = canonical_json(grid_cell)
            entries = by_config.get((scenario_id, cell_key), [])
            if not entries:
                continue
            arms_present = {entry["arm"] for entry in entries}
            if "A" not in arms_present:
                missing.append(f"A missing for {cell_key}")
                continue
            prompt_shas = {entry["prompt_sha256"] for entry in entries}
            if len(prompt_shas) != 1:
                issues.append(f"{scenario_id}/{cell_key}: prompt_sha256 differs across arms")
                failed = True
                continue
            identities = {canonical_json(entry["identity"]) for entry in entries}
            if len(identities) != 1:
                issues.append(f"{scenario_id}/{cell_key}: identity differs across arms")
                failed = True
                continue
            reference_entries = [entry for entry in entries if entry["arm"] == "A"]
            reference = reference_entries[0]
            reference_digests = {entry["token_sha256"] for entry in reference_entries}
            if len(reference_digests) != 1:
                issues.append(f"{scenario_id}/{cell_key}: arm A repeats differ in tokens")
                failed = True
            for entry in entries:
                if entry["token_sha256"] != reference["token_sha256"]:
                    detail = f"{scenario_id}/{cell_key}: arm {entry['arm']} repeat {entry['repeat']} token_sha256 differs from arm A"
                    if entry["tokens"] is not None and reference["tokens"] is not None:
                        divergence = first_divergence(reference["tokens"], entry["tokens"])
                        if divergence is not None:
                            detail += f" at index {divergence}"
                    issues.append(detail)
                    failed = True
                elif entry["tokens"] is not None and reference["tokens"] is not None:
                    divergence = first_divergence(reference["tokens"], entry["tokens"])
                    if divergence is not None:
                        issues.append(f"{scenario_id}/{cell_key}: arm {entry['arm']} token list differs at {divergence}")
                        failed = True
        if failed or scenario_issues or scenario_id in invalid_scenarios or global_identity_mismatch:
            status = "FAILED"
        elif missing:
            status = "UNRUN" if not present else "INCOMPLETE"
        else:
            status = "VALIDATED"
        scenario_results.append(
            {
                "scenario": scenario_id,
                "required_receipts": expected_count,
                "present_receipts": len(present),
                "missing": missing[:20],
                "missing_count": len(missing),
                "status": status,
            }
        )

    equivalence_results: list[dict[str, Any]] = []
    for group in plan.get("parity_equivalence_groups", []):
        buckets: dict[str, list[dict[str, Any]]] = {}
        for item in validated:
            if item["scenario"] not in group["scenarios"]:
                continue
            key_values = []
            for field in group["match"]:
                if field == "prompt_sha256":
                    key_values.append(item["prompt_sha256"])
                else:
                    key_values.append(item["grid_cell"].get(field, item.get(field)))
            buckets.setdefault(canonical_json(key_values), []).append(item)
        group_status = "UNRUN"
        group_issues: list[str] = []
        checks = 0
        for key, entries in buckets.items():
            variants: dict[str, str] = {}
            for entry in entries:
                varied_config = {
                    config_key: config_value
                    for config_key, config_value in entry["grid_cell"].items()
                    if config_key not in group["match"]
                }
                label = f"{entry['scenario']}/{canonical_json(varied_config)}/repeat{entry['repeat']}"
                variants[label] = entry["token_sha256"]
            distinct_variants = {
                (entry["scenario"], canonical_json({
                    k: v for k, v in entry["grid_cell"].items() if k not in group["match"]
                }))
                for entry in entries
            }
            if len(distinct_variants) < 2:
                continue
            checks += 1
            digests = {entry["token_sha256"] for entry in entries}
            if len(digests) != 1:
                group_issues.append(f"{group['id']}: {key} differs across variants: {variants}")
        if group_issues:
            group_status = "FAILED"
            issues.extend(group_issues)
        elif checks > 0:
            group_status = "VALIDATED"
        equivalence_results.append(
            {
                "id": group["id"],
                "status": group_status,
                "checks": checks,
                "issues": group_issues,
            }
        )

    statuses = {result["status"] for result in scenario_results}
    if issues or "FAILED" in statuses:
        overall = "FAILED"
    elif statuses == {"VALIDATED"} and all(
        result["status"] in ("VALIDATED", "UNRUN") for result in equivalence_results
    ):
        overall = "VALIDATED"
    elif not validated:
        overall = "UNRUN"
    else:
        overall = "INCOMPLETE"
    return {
        "status": overall,
        "required_receipts": sum(
            len(scenario["grid"]) * len(scenario["arms"]) * scenario["min_repeats"]
            for scenario in plan["parity_scenarios"]
        ),
        "receipts_present": len(validated),
        "receipt_files": len(paths),
        "issues": issues[:100],
        "issue_count": len(issues),
        "scenario_results": scenario_results,
        "equivalence_results": equivalence_results,
    }


def _betacf(a: float, b: float, x: float) -> float:
    max_iterations = 200
    epsilon = 3.0e-12
    fp_min = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fp_min:
        d = fp_min
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    require(df >= 1, "degrees of freedom must be >= 1")
    x = df / (df + t * t)
    ib = _betai(df / 2.0, 0.5, x)
    if t >= 0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def t_critical_975(df: int) -> float:
    require(df >= 1, "degrees of freedom must be >= 1")
    low, high = 0.0, 100.0
    for _ in range(100):
        mid = (low + high) / 2.0
        if student_t_cdf(mid, df) < 0.975:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def sign_test_p(ratios: list[float]) -> float | None:
    wins = sum(1 for ratio in ratios if ratio > 1.0)
    losses = sum(1 for ratio in ratios if ratio < 1.0)
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_stats(ratios: list[float]) -> dict[str, Any]:
    require(len(ratios) >= 1, "need at least one paired ratio")
    require(all(is_number(ratio) and ratio > 0 and math.isfinite(ratio) for ratio in ratios),
            "ratios must be finite and positive")
    logs = [math.log(ratio) for ratio in ratios]
    n = len(ratios)
    geomean_value = math.exp(statistics.fmean(logs))
    result: dict[str, Any] = {
        "n_blocks": n,
        "geomean": geomean_value,
        "median_ratio": statistics.median(ratios),
        "ratios": list(ratios),
        "sd_log": None,
        "ci_lower": None,
        "ci_upper": None,
        "sign_test_p": sign_test_p(ratios),
        "mde_ratio_80": None,
        "t_critical_95": None,
    }
    if n >= 2:
        sd_log = statistics.stdev(logs)
        t_crit = t_critical_975(n - 1)
        half_width = t_crit * sd_log / math.sqrt(n)
        result["sd_log"] = sd_log
        result["t_critical_95"] = t_crit
        result["ci_lower"] = math.exp(statistics.fmean(logs) - half_width)
        result["ci_upper"] = math.exp(statistics.fmean(logs) + half_width)
        if n >= 6:
            z80 = 0.8416212335729143
            result["mde_ratio_80"] = math.exp((t_crit + z80) * sd_log / math.sqrt(n))
    return result


def render_markdown(summary: dict[str, Any], plan: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Qwen4 BIG-02 ABBA/parity harness summary")
    lines.append("")
    lines.append(f"- Hardware status: **UNRUN** unless a pinned M5 Max/Ultra lane supplies receipts.")
    lines.append(f"- Plan: `{plan['plan_id']}`; protocol `{plan['protocol']}`.")
    lines.append(f"- Overall verdict: **{summary['overall_status']}**.")
    lines.append("")
    lines.append("## Throughput ABBA")
    throughput = summary["throughput"]
    lines.append("")
    lines.append(f"- Status: **{throughput.get('status')}**")
    if throughput.get("reason"):
        lines.append(f"- Reason: {throughput['reason']}")
    if throughput.get("pins"):
        pins = throughput["pins"]
        lines.append(f"- Pins: chip {pins['chip']}, sdk {pins['sdk_commit']}, model {pins['model_revision']}")
    comparisons = throughput.get("comparisons", [])
    if comparisons:
        lines.append("")
        lines.append("| Comparison | Cell | Metric | Status | Geomean | CI lower | Noise band | TTFT p50/p95/p99 ms A -> B | Blocks | Issues |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for comparison in comparisons:
            stats = comparison.get("stats") or {}
            geomean = f"{stats['geomean']:.4f}" if stats.get("geomean") is not None else "n/a"
            ci_lower = f"{stats['ci_lower']:.4f}" if stats.get("ci_lower") is not None else "n/a"
            noise = f"{comparison.get('noise_band', 0.0):.4f}" if comparison.get("noise_band") is not None else "n/a"
            percentiles = comparison.get("percentiles") or {}
            def pct(arm: str) -> str:
                entry = (percentiles.get(arm) or {}).get("ttft_ms")
                if not entry:
                    return "n/a"
                return f"{entry['p50']:.1f}/{entry['p95']:.1f}/{entry['p99']:.1f}"
            ttft = f"{pct(comparison['baseline'])} -> {pct(comparison['candidate'])}"
            lines.append(
                f"| {comparison['comparison_id']} | {comparison['cell']} | {comparison['primary_metric']} | "
                f"{comparison['status']} | {geomean} | {ci_lower} | {noise} | {ttft} | "
                f"{len(comparison.get('blocks', []))} | {'; '.join(comparison.get('issues', [])[:2]) or '-'} |"
            )
    lines.append("")
    lines.append("## Parity matrix")
    parity = summary["parity"]
    lines.append("")
    lines.append(f"- Status: **{parity.get('status')}**")
    if parity.get("reason"):
        lines.append(f"- Reason: {parity['reason']}")
    lines.append(f"- Receipts: {parity.get('receipts_present', 0)} present / {parity.get('required_receipts', 0)} required")
    if parity.get("issues"):
        lines.append("- Issues:")
        for issue in parity["issues"][:10]:
            lines.append(f"  - {issue}")
    if parity.get("scenario_results"):
        lines.append("")
        lines.append("| Scenario | Present | Required | Status |")
        lines.append("| --- | --- | --- | --- |")
        for row in parity["scenario_results"]:
            lines.append(
                f"| {row['scenario']} | {row['present_receipts']} | {row['required_receipts']} | {row['status']} |"
            )
    if parity.get("equivalence_results"):
        lines.append("")
        lines.append("| Equivalence group | Checks | Status |")
        lines.append("| --- | --- | --- |")
        for row in parity["equivalence_results"]:
            lines.append(f"| {row['id']} | {row['checks']} | {row['status']} |")
    lines.append("")
    lines.append("## External cells (UNRUN until provider lane)")
    lines.append("")
    for cell in plan.get("external_cells", []):
        lines.append(f"- `{cell['id']}` ({cell['driver']}): {cell['status']} — {cell['blocker']}")
    lines.append("")
    lines.append("## Limits")
    lines.append("")
    lines.append("- Engine receipts measure BenchCBv2 phase timestamps (submit to last token), not provider queue/TTFB or OpenRouter end-to-end latency.")
    lines.append("- Synthetic fixtures in unit tests are never hardware evidence and are never counted in this summary.")
    lines.append("- `BenchCBv2` campaign receipts cap prompts at 70,000 tokens and fix `maxConcurrentRequests=1`; 200K, B>1, shared-Mac contention and cache/routing cells remain external.")
    lines.append("")
    return "\n".join(lines)


def dump_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(canonical_json(record) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    plan_parser = sub.add_parser("plan", help="emit the BIG-02 Qwen4 ABBA/parity plan")
    plan_parser.add_argument("--blocks", type=int, default=PLAN_DEFAULT_BLOCKS)
    plan_parser.add_argument("--out", type=Path)

    validate_parser = sub.add_parser("validate-plan", help="validate a plan JSON file")
    validate_parser.add_argument("--plan", type=Path, required=True)

    manifest_parser = sub.add_parser("manifest", help="emit the planned throughput sample manifest")
    manifest_parser.add_argument("--plan", type=Path, required=True)
    manifest_parser.add_argument("--out", type=Path, required=True)

    commands_parser = sub.add_parser("commands", help="emit BenchCBv2 command records for a pinned lane")
    commands_parser.add_argument("--plan", type=Path, required=True)
    commands_parser.add_argument("--manifest", type=Path, required=True)
    commands_parser.add_argument("--pins", type=Path, required=True)
    commands_parser.add_argument("--out", type=Path, required=True)

    evaluate_parser = sub.add_parser("evaluate", help="evaluate receipts and emit UNRUN/verdict summaries")
    evaluate_parser.add_argument("--plan", type=Path, required=True)
    evaluate_parser.add_argument("--run-dir", type=Path)
    evaluate_parser.add_argument("--parity-dir", type=Path)
    evaluate_parser.add_argument("--out-json", type=Path)
    evaluate_parser.add_argument("--out-md", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            plan = build_plan(blocks=args.blocks)
            validate_plan(plan)
            if args.out:
                write_json(args.out, plan)
            else:
                print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        if args.command == "validate-plan":
            plan = read_json(args.plan)
            validate_plan(plan)
            print(f"plan OK: {len(plan['throughput_comparisons'])} throughput comparisons, "
                  f"{len(plan['parity_scenarios'])} parity scenarios")
            return 0
        if args.command == "manifest":
            plan = read_json(args.plan)
            validate_plan(plan)
            samples = expand_manifest_samples(plan)
            dump_jsonl(args.out, samples)
            print(f"manifest written: {len(samples)} samples")
            return 0
        if args.command == "commands":
            plan = read_json(args.plan)
            validate_plan(plan)
            pins = read_json(args.pins)
            validate_pins(pins, plan)
            lines = [line for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            samples = []
            for number, line in enumerate(lines, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise AbbaError(f"manifest line {number}: invalid JSON: {error}") from error
                require(isinstance(record, dict), f"manifest line {number}: must be an object")
                samples.append(record)
            expected_map = {
                (sample["sample_index"], sample["comparison_id"], sample["arm"], sample["block"], sample["slot"]): sample
                for sample in expand_manifest_samples(plan)
            }
            keys = []
            checked_samples = []
            for sample in samples:
                key = (sample.get("sample_index"), sample.get("comparison_id"), sample.get("arm"),
                       sample.get("block"), sample.get("slot"))
                require(key in expected_map, f"manifest sample {key} not in plan schedule")
                keys.append(key)
                expected_sample = expected_map[key]
                for field in ("cell", "warmup", "env", "label", "receipt_path", "profile", "mtp_depth",
                              "prefill_chunk", "solo_stripe", "output_parity", "steps", "kv_gb", "prompt_bucket"):
                    require(sample.get(field) == expected_sample[field],
                            f"manifest sample {key} field {field} differs from plan")
                checked_samples.append(sample)
            require(len(keys) == len(set(keys)), "manifest contains duplicate sample keys")
            missing_keys = set(expected_map) - set(keys)
            require(not missing_keys,
                    f"manifest is incomplete: {len(missing_keys)} planned sample(s) missing")
            require(len(keys) == len(expected_map),
                    f"manifest sample count {len(keys)} != planned {len(expected_map)}")
            dump_jsonl(args.out, [build_command(sample, pins) for sample in checked_samples])
            print(f"commands written: {len(samples)} (not executed; hardware lane only)")
            return 0
        if args.command == "evaluate":
            plan = read_json(args.plan)
            validate_plan(plan)
            throughput = evaluate_throughput(plan, args.run_dir)
            parity = evaluate_parity(plan, args.parity_dir)
            t_status = throughput.get("status")
            p_status = parity.get("status")
            if any(status in ("INVALID", "INVALID_RUN") for status in (t_status, p_status)):
                overall = "INVALID"
            elif "FAILED" in (t_status, p_status):
                overall = "FAILED"
            elif "CONFOUNDED" in (t_status, p_status):
                overall = "CONFOUNDED"
            elif t_status == "VALIDATED" and p_status == "VALIDATED":
                overall = "VALIDATED"
            elif t_status == "UNRUN" and p_status == "UNRUN":
                overall = "UNRUN"
            else:
                overall = "INCOMPLETE"
            summary = {
                "schema_version": SCHEMA_VERSION,
                "plan_id": plan["plan_id"],
                "plan_sha256": plan_sha256(plan),
                "overall_status": overall,
                "throughput": throughput,
                "parity": parity,
            }
            if args.out_json:
                write_json(args.out_json, summary)
            markdown = render_markdown(summary, plan)
            if args.out_md:
                args.out_md.parent.mkdir(parents=True, exist_ok=True)
                args.out_md.write_text(markdown, encoding="utf-8")
            print(markdown)
            return 0 if overall == "VALIDATED" else 1
        raise AbbaError(f"unknown command {args.command}")
    except AbbaError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
