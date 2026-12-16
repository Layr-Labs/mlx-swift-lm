"""Qualification plan schema, validation and ABBA scheduling."""
from __future__ import annotations

import re
from pathlib import Path

from .common import (
    COMMIT,
    SECRET_KEY,
    QualifyError,
    is_finite_number,
    is_int,
    require,
    require_clean_string,
    require_commit,
    require_sha256,
)

BETS = ("qwen4-throughput", "gemma-cache-hit", "contention-ttft")
KINDS = ("throughput", "parity", "cache-hit", "contention")
DRIVERS = ("benchcbv2-campaign", "command")
PROFILES = ("stock", "prefill", "decode", "full")
PARITIES = ("fast", "byte-exact")
ENV_KEY = re.compile(r"^(DARKBLOOM|MLX|GEMMA4|QWEN4|MTP|CBV2)_[A-Z0-9_]+$")
FORBIDDEN_ENV_PREFIXES = ("DYLD_", "MTL_", "METAL_", "HOME", "PATH", "PYTHONPATH", "SSH_")

METRIC_DIRECTION = {
    "decode_tps": "higher",
    "prefill_tps": "higher",
    "ttft_ms": "lower",
    "hit_ratio": "higher",
    "cold_over_hit_ttft": "higher",
    "hit_tokens": "higher",
    "aggregate_tps": "higher",
    "new_ttft_ms": "lower",
    "worst_token_gap_ms": "lower",
    "overlap_decode_tps": "higher",
    "e2e_tps": "higher",
}
KIND_METRICS = {
    "throughput": ("decode_tps", "prefill_tps", "ttft_ms"),
    "parity": ("decode_tps", "prefill_tps", "ttft_ms"),
    "cache-hit": ("hit_ratio", "cold_over_hit_ttft", "hit_tokens"),
    "contention": ("aggregate_tps", "new_ttft_ms", "worst_token_gap_ms", "overlap_decode_tps", "e2e_tps"),
}
GATE_KEYS = {
    "exact_tokens",
    "min_speedup",
    "ci_lower_min",
    "min_hit_ratio",
    "min_cache_speedup",
    "max_worst_token_gap_ms",
    "min_overlap_ratio",
    "min_solo_regression",
    "max_peak_memory_ratio",
}
REQUIRED_KIND_GATES = {
    "throughput": ("min_speedup",),
    "parity": ("min_speedup",),
    "cache-hit": ("min_speedup", "min_hit_ratio", "min_cache_speedup"),
    "contention": ("min_speedup", "max_worst_token_gap_ms", "min_overlap_ratio", "min_solo_regression"),
}
MIN_BLOCKS = 3
ALLOWED_CHIP_PREFIXES = ("Apple M5 Max", "Apple M5 Ultra")

TOP_KEYS = {"schema_version", "plan_id", "description", "machine", "sdk", "model", "prompt", "cells"}
SDK_KEYS = {
    "repo",
    "commit",
    "mlx_swift_commit",
    "bench_binary",
    "bench_binary_sha256",
    "metallib_paths",
    "metallib_sha256",
    "build_configuration",
}
MODEL_KEYS = {"path", "revision", "weights_sha256"}
PROMPT_KEYS = {"path", "sha256", "min_tokens", "max_tokens"}
CELL_KEYS = {
    "id",
    "bet",
    "kind",
    "driver",
    "description",
    "blocks",
    "warmup_samples",
    "resource",
    "timeout_seconds",
    "primary_metric",
    "gates",
    "arms",
    "steps",
    "kv_gb",
    "require_arrivals",
    "status",
    "blocker",
}
CAMPAIGN_ARM_KEYS = {
    "label",
    "profile",
    "mtp_depth",
    "prefill_chunk",
    "solo_stripe",
    "output_parity",
    "env",
    "expect_route_contains",
}
COMMAND_ARM_KEYS = {"label", "command", "env", "expect_route_contains", "incumbents"}


def _check_keys(raw, allowed, name):
    require(isinstance(raw, dict), f"{name} must be an object")
    extra = sorted(set(raw) - allowed)
    require(not extra, f"{name} has unknown keys: {', '.join(extra)}")


def _absolute_path(value, name):
    require_clean_string(value, name)
    require(isinstance(value, str) and Path(value).is_absolute(), f"{name} must be an absolute path")
    return value


def _validate_env(raw, name):
    require(isinstance(raw, dict), f"{name} env must be an object")
    clean = {}
    for key, value in raw.items():
        require(isinstance(key, str) and ENV_KEY.fullmatch(key), f"{name} env key not allowlisted")
        require(not SECRET_KEY.search(key), f"{name} env key looks secret-like")
        require(not key.startswith(FORBIDDEN_ENV_PREFIXES), f"{name} env key is reserved")
        require(isinstance(value, str), f"{name} env value must be a string")
        require("\x00" not in value and "\n" not in value, f"{name} env value must be single-line")
        require(len(value) <= 512, f"{name} env value too long")
        clean[key] = value
    return clean


def _validate_expect(raw, name):
    require(isinstance(raw, list), f"{name} expect_route_contains must be a list")
    for item in raw:
        require_clean_string(item, f"{name} expect_route_contains entry")
        require(len(item) <= 256, f"{name} expect_route_contains entry too long")
    return list(raw)


def _validate_campaign_arm(raw, name):
    _check_keys(raw, CAMPAIGN_ARM_KEYS, name)
    profile = raw.get("profile", "stock")
    require(profile in PROFILES, f"{name} profile must be one of {','.join(PROFILES)}")
    mtp_depth = raw.get("mtp_depth", 0)
    require(is_int(mtp_depth) and 0 <= mtp_depth <= 4, f"{name} mtp_depth must be 0...4")
    prefill_chunk = raw.get("prefill_chunk", 512)
    require(is_int(prefill_chunk) and 2 <= prefill_chunk <= 65536, f"{name} prefill_chunk out of range")
    solo_stripe = raw.get("solo_stripe")
    require(solo_stripe is None or (is_int(solo_stripe) and 2 <= solo_stripe <= 65536),
            f"{name} solo_stripe must be null or 2...65536")
    output_parity = raw.get("output_parity")
    require(output_parity is None or output_parity in PARITIES,
            f"{name} output_parity must be null, fast or byte-exact")
    if output_parity is not None:
        require(profile in ("decode", "full") and mtp_depth > 0,
                f"{name} output_parity requires profile decode/full and mtp_depth > 0")
    if mtp_depth > 0:
        require(profile in ("decode", "full"), f"{name} mtp_depth > 0 requires profile decode or full")
        require(output_parity in PARITIES,
                f"{name} mtp_depth > 0 requires explicit output_parity fast or byte-exact")
    else:
        require(output_parity is None, f"{name} non-MTP arm cannot set output_parity")
    if profile == "stock":
        require(prefill_chunk == 512 and solo_stripe is None and mtp_depth == 0,
                f"{name} stock profile requires prefill_chunk=512, solo_stripe=null, mtp_depth=0")
    elif profile == "prefill":
        require(mtp_depth == 0, f"{name} prefill profile requires mtp_depth=0")
    elif profile == "decode":
        require(prefill_chunk == 512 and solo_stripe is None,
                f"{name} decode profile requires prefill_chunk=512 and solo_stripe=null")
    return {
        "label": require_clean_string(raw.get("label", name), f"{name} label"),
        "profile": profile,
        "mtp_depth": mtp_depth,
        "prefill_chunk": prefill_chunk,
        "solo_stripe": solo_stripe,
        "output_parity": output_parity,
        "env": _validate_env(raw.get("env", {}), name),
        "expect_route_contains": _validate_expect(raw.get("expect_route_contains", []), name),
    }


def _validate_command_arm(raw, name, kind):
    _check_keys(raw, COMMAND_ARM_KEYS, name)
    command = raw.get("command")
    require(isinstance(command, list) and command, f"{name} command must be a nonempty list")
    for item in command:
        require(isinstance(item, str), f"{name} command entries must be strings")
    joined = "\x00".join(command)
    require("{context}" in joined, f"{name} command must reference {{context}}")
    require("{out}" in joined, f"{name} command must reference {{out}}")
    incumbents = raw.get("incumbents", 1)
    if kind == "contention":
        require(is_int(incumbents) and incumbents in (1, 3), f"{name} incumbents must be 1 or 3")
    else:
        require(incumbents in (1, 3), f"{name} incumbents must be 1 or 3")
    return {
        "label": require_clean_string(raw.get("label", name), f"{name} label"),
        "command": list(command),
        "env": _validate_env(raw.get("env", {}), name),
        "expect_route_contains": _validate_expect(raw.get("expect_route_contains", []), name),
        "incumbents": incumbents,
    }


def _validate_gates(raw, name, kind):
    _check_keys(raw, GATE_KEYS, name)
    gates = {}
    exact = raw.get("exact_tokens", True)
    require(isinstance(exact, bool), f"{name} exact_tokens must be boolean")
    require(exact is True, f"{name} exact_tokens must stay true for qualification cells")
    gates["exact_tokens"] = True
    require(isinstance(raw, dict) and raw, f"{name} gates must declare numeric gates")
    for key in ("min_speedup", "ci_lower_min", "min_cache_speedup"):
        if key in raw:
            value = raw[key]
            require(is_finite_number(value) and value > 0, f"{name} {key} must be a finite positive number")
            if key in ("min_speedup", "min_cache_speedup"):
                require(value >= 1.0, f"{name} {key} must be >= 1.0")
            gates[key] = float(value)
    require("ci_lower_min" not in raw or "min_speedup" in raw, f"{name} ci_lower_min requires min_speedup")
    if "min_hit_ratio" in raw:
        value = raw["min_hit_ratio"]
        require(is_finite_number(value) and 0 < value <= 1, f"{name} min_hit_ratio must be in (0, 1]")
        gates["min_hit_ratio"] = float(value)
    if "max_worst_token_gap_ms" in raw:
        value = raw["max_worst_token_gap_ms"]
        require(is_finite_number(value) and value > 0, f"{name} max_worst_token_gap_ms must be positive")
        gates["max_worst_token_gap_ms"] = float(value)
    if "min_overlap_ratio" in raw:
        value = raw["min_overlap_ratio"]
        require(is_finite_number(value) and 0 < value <= 1, f"{name} min_overlap_ratio must be in (0, 1]")
        gates["min_overlap_ratio"] = float(value)
    if "min_solo_regression" in raw:
        value = raw["min_solo_regression"]
        require(is_finite_number(value) and 0 < value <= 1,
                f"{name} min_solo_regression must be in (0, 1]")
        gates["min_solo_regression"] = float(value)
    if "max_peak_memory_ratio" in raw:
        value = raw["max_peak_memory_ratio"]
        require(is_finite_number(value) and value >= 1.0, f"{name} max_peak_memory_ratio must be >= 1.0")
        gates["max_peak_memory_ratio"] = float(value)
    for key in REQUIRED_KIND_GATES[kind]:
        require(key in gates, f"{name} requires gate {key} for kind {kind}")
    if "min_speedup" in gates and gates["min_speedup"] < 1.0:
        raise QualifyError(f"{name} min_speedup must be >= 1.0")
    return gates


def validate_cell(raw, index):
    name = f"cell[{index}]"
    _check_keys(raw, CELL_KEYS, name)
    cell_id = require_clean_string(raw.get("id"), f"{name} id")
    require(re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", cell_id) is not None, f"{name} id has invalid characters")
    name = f"cell {cell_id}"
    bet = raw.get("bet")
    require(bet in BETS, f"{name} bet must be one of {','.join(BETS)}")
    kind = raw.get("kind")
    require(kind in KINDS, f"{name} kind must be one of {','.join(KINDS)}")
    driver = raw.get("driver")
    require(driver in DRIVERS, f"{name} driver must be one of {','.join(DRIVERS)}")
    require(not (driver == "benchcbv2-campaign" and kind not in ("throughput", "parity")),
            f"{name} benchcbv2-campaign supports throughput/parity cells only")
    blocks = raw.get("blocks", MIN_BLOCKS)
    require(is_int(blocks) and MIN_BLOCKS <= blocks <= 10, f"{name} blocks must be {MIN_BLOCKS}...10")
    warmup = raw.get("warmup_samples", 0)
    require(is_int(warmup) and 0 <= warmup <= 2, f"{name} warmup_samples must be 0...2")
    resource = raw.get("resource", "gpu")
    require(resource in ("gpu", "cpu-light"), f"{name} resource must be gpu or cpu-light")
    require(not (driver == "benchcbv2-campaign" and resource != "gpu"),
            f"{name} benchcbv2-campaign cells must use resource gpu")
    timeout = raw.get("timeout_seconds", 1800)
    require(is_int(timeout) and 30 <= timeout <= 7200, f"{name} timeout_seconds must be 30...7200")
    primary = raw.get("primary_metric")
    if primary is None:
        primary = "decode_tps" if kind in ("throughput", "parity") else (
            "cold_over_hit_ttft" if kind == "cache-hit" else "aggregate_tps")
    require(primary in KIND_METRICS[kind], f"{name} primary_metric invalid for {kind}")
    gates = _validate_gates(raw.get("gates", {}), name, kind)
    status = raw.get("status", "ready")
    require(status in ("ready", "blocked"), f"{name} status must be ready or blocked")
    blocker = raw.get("blocker")
    if status == "blocked":
        require_clean_string(blocker, f"{name} blocker")
    else:
        require(blocker is None, f"{name} blocker only allowed when blocked")
    steps = raw.get("steps", 1024)
    require(is_int(steps), f"{name} steps must be an integer")
    kv_gb = raw.get("kv_gb", 16)
    require(is_int(kv_gb) and 1 <= kv_gb <= 512, f"{name} kv_gb must be 1...512")
    if driver == "benchcbv2-campaign":
        require(steps == 1024, f"{name} benchcbv2 receipt requires steps=1024")
    arms = raw.get("arms")
    _check_keys(arms, {"A", "B"}, f"{name} arms")
    require(set(arms) == {"A", "B"}, f"{name} arms must have exactly A and B")
    if driver == "benchcbv2-campaign":
        clean_arms = {key: _validate_campaign_arm(value, f"{name} arm {key}") for key, value in arms.items()}
    else:
        clean_arms = {key: _validate_command_arm(value, f"{name} arm {key}", kind) for key, value in arms.items()}
        if kind == "contention":
            require(clean_arms["A"]["incumbents"] == clean_arms["B"]["incumbents"],
                    f"{name} arms must use the same incumbents count; use separate cells for 1 and 3 streams")
    for arm_key in ("A", "B"):
        require(clean_arms[arm_key]["expect_route_contains"],
                f"{name} arm {arm_key} requires nonempty expect_route_contains")
    arrival_prompts = raw.get("require_arrivals", [320, 2048, 32768])
    require(isinstance(arrival_prompts, list) and arrival_prompts
            and all(is_int(value) and value > 0 for value in arrival_prompts)
            and len(set(arrival_prompts)) == len(arrival_prompts),
            f"{name} require_arrivals must be unique positive integers")
    cell = {
        "id": cell_id,
        "bet": bet,
        "kind": kind,
        "driver": driver,
        "description": raw.get("description", ""),
        "blocks": blocks,
        "warmup_samples": warmup,
        "resource": resource,
        "timeout_seconds": timeout,
        "primary_metric": primary,
        "gates": gates,
        "arms": clean_arms,
        "steps": steps,
        "kv_gb": kv_gb,
        "require_arrivals": sorted(arrival_prompts),
        "status": status,
    }
    if blocker is not None:
        cell["blocker"] = blocker
    return cell


def validate_plan(raw):
    _check_keys(raw, TOP_KEYS, "plan")
    require(raw.get("schema_version") == 1, "plan schema_version must be 1")
    plan_id = require_clean_string(raw.get("plan_id"), "plan_id")
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", plan_id) is not None, "plan_id has invalid characters")
    description = raw.get("description", "")
    require(isinstance(description, str), "plan description must be a string")
    machine = raw.get("machine")
    _check_keys(machine, {"chip_prefix"}, "machine")
    chip_prefix = require_clean_string(machine.get("chip_prefix"), "machine.chip_prefix")
    require(chip_prefix in ALLOWED_CHIP_PREFIXES,
            "machine.chip_prefix must be Apple M5 Max or Apple M5 Ultra")
    sdk = raw.get("sdk")
    _check_keys(sdk, SDK_KEYS, "sdk")
    require(sdk.get("repo") == "Layr-Labs/mlx-swift-lm", "sdk repo must be Layr-Labs/mlx-swift-lm")
    require_commit(sdk.get("commit"), "sdk.commit")
    require_commit(sdk.get("mlx_swift_commit"), "sdk.mlx_swift_commit")
    _absolute_path(sdk.get("bench_binary"), "sdk.bench_binary")
    require_sha256(sdk.get("bench_binary_sha256"), "sdk.bench_binary_sha256")
    paths = sdk.get("metallib_paths")
    require(isinstance(paths, list) and paths, "sdk.metallib_paths must be nonempty")
    for index, item in enumerate(paths):
        _absolute_path(item, f"sdk.metallib_paths[{index}]")
    require_sha256(sdk.get("metallib_sha256"), "sdk.metallib_sha256")
    require(sdk.get("build_configuration") == "release", "sdk.build_configuration must be release")
    model = raw.get("model")
    _check_keys(model, MODEL_KEYS, "model")
    _absolute_path(model.get("path"), "model.path")
    require_commit(model.get("revision"), "model.revision")
    require_sha256(model.get("weights_sha256"), "model.weights_sha256")
    prompt = raw.get("prompt")
    _check_keys(prompt, PROMPT_KEYS, "prompt")
    _absolute_path(prompt.get("path"), "prompt.path")
    require_sha256(prompt.get("sha256"), "prompt.sha256")
    min_tokens = prompt.get("min_tokens")
    max_tokens = prompt.get("max_tokens")
    require(is_int(min_tokens) and 80 <= min_tokens <= 70_000,
            "prompt.min_tokens must be an integer in 80...70000")
    require(is_int(max_tokens) and min_tokens <= max_tokens <= 70_000,
            "prompt.max_tokens must be an integer in min_tokens...70000")
    cells_raw = raw.get("cells")
    require(isinstance(cells_raw, list) and cells_raw, "plan cells must be a nonempty list")
    cells = [validate_cell(item, index) for index, item in enumerate(cells_raw)]
    ids = [cell["id"] for cell in cells]
    require(len(ids) == len(set(ids)), "cell ids must be unique")
    return {
        "schema_version": 1,
        "plan_id": plan_id,
        "description": description,
        "machine": {"chip_prefix": chip_prefix},
        "sdk": dict(sdk),
        "model": dict(model),
        "prompt": {
            "path": prompt["path"],
            "sha256": prompt["sha256"],
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
        },
        "cells": cells,
    }


def load_plan(path):
    from .common import read_json

    return validate_plan(read_json(path))


def abba_schedule(blocks, warmup_samples=0):
    schedule = []
    index = 0
    for _ in range(warmup_samples):
        for arm in ("A", "B"):
            schedule.append({"index": index, "warmup": True, "block": None, "position": None, "arm": arm})
            index += 1
    for block in range(blocks):
        order = ("A", "B", "B", "A") if block % 2 == 0 else ("B", "A", "A", "B")
        for position, arm in enumerate(order):
            schedule.append({"index": index, "warmup": False, "block": block, "position": position, "arm": arm})
            index += 1
    return schedule


def metric_improves(metric):
    return METRIC_DIRECTION[metric] == "higher"
