#!/usr/bin/env python3
"""Report generator and receipt validator for the Gemma 4 certified LM-head v2 ABBA bench.

Reads a JSONL file where each line is a `GEMMA4_CERTIFIED_HEAD_RECEIPT` JSON object
(see benchmarks/gemma4-certified-lm-head-v2.sh and docs/engine-v2/gemma4-certified-head.md)
`config`, `cell`, `order`, `repetition`, `label`, and `schema_version` (>= 2).
Writes a markdown report and exits 1 if any eligibility/order/token-equality check fails.

Run the unit self-test with:
  python3 test_gemma4_report_v2.py
"""

import argparse
import json
import math
import statistics
import sys

CONFIG_SPECS = {
    "greedy-r1": dict(rows=1, bench_temperature=False, multi_row=False, treatment="certified"),
    "greedy-r2": dict(rows=2, bench_temperature=False, multi_row=True, treatment="certified"),
    "greedy-r3": dict(rows=3, bench_temperature=False, multi_row=True, treatment="certified"),
    "temp-r3": dict(rows=3, bench_temperature=True, multi_row=True, treatment="certified"),
    "greedy-r4": dict(rows=4, bench_temperature=False, multi_row=True, treatment="certified"),
    "greedy-r8": dict(rows=8, bench_temperature=False, multi_row=True, treatment="certified"),
    "temp-r1": dict(rows=1, bench_temperature=True, multi_row=False, treatment="certified"),
    "temp-r4": dict(rows=4, bench_temperature=True, multi_row=True, treatment="certified"),
    "fallback-r1": dict(rows=1, bench_temperature=False, multi_row=False, treatment="fallback"),
}

BOOL_FIELDS = (
    "bench_temperature", "multi_row", "gate_enabled", "force_fallback",
    "certified_support", "multi_row_enabled", "temperature_enabled",
    "embedding_quantized", "head_geometry_supported",
)
INT_FIELDS = (
    "rows", "seed", "prompt_tokens", "steps", "sampled_steps",
    "greedy_certified_steps", "greedy_certified_rows",
    "sampled_certified_steps", "sampled_certified_rows",
    "greedy_offers", "greedy_certified", "greedy_fallbacks",
    "sampled_offers", "sampled_certified", "sampled_fallbacks",
    "certified_steps", "certified_rows", "offers", "certified", "fallbacks",
    "head_builds", "mlx_peak_memory_bytes", "greedy_token_count",
    "sampled_token_count", "candidate_rows_last", "candidate_rows_sum",
    "embedding_bits", "embedding_group_size",
)
TIMING_FIELDS = (
    "greedy_decode_tps", "sampled_decode_tps",
    "greedy_per_row_decode_tps", "sampled_per_row_decode_tps",
    "greedy_decode_steps_per_second", "sampled_decode_steps_per_second",
)

REQUIRED_FIELDS = [
    "config", "cell", "mode", "order", "repetition",
    "embedding_quantized", "embedding_bits", "embedding_group_size",
    "head_geometry_supported", "seed", "rows", "bench_temperature", "multi_row",
    "gate_enabled", "force_fallback", "certified_support", "multi_row_enabled",
    "temperature_enabled", "prompt_tokens", "steps", "sampled_steps",
    "greedy_token_count", "sampled_token_count",
    "greedy_decode_tps", "sampled_decode_tps",
    "greedy_per_row_decode_tps", "sampled_per_row_decode_tps",
    "greedy_decode_steps_per_second", "sampled_decode_steps_per_second",
    "greedy_certified_steps", "greedy_certified_rows",
    "sampled_certified_steps", "sampled_certified_rows",
    "greedy_offers", "greedy_certified", "greedy_fallbacks",
    "sampled_offers", "sampled_certified", "sampled_fallbacks",
    "certified_steps", "certified_rows", "offers", "certified", "fallbacks",
    "head_builds", "mlx_peak_memory_bytes",
    "candidate_rows_last", "candidate_rows_sum",
]


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def token_rows(row, kind):
    """Return the per-row token lists for `greedy` or `sampled`.

    v2 receipts carry `{kind}_rows_tokens: [[int], ...]`. A legacy single-row
    receipt with `{kind}_tokens: [int]` is accepted only when rows == 1.
    """
    key = f"{kind}_rows_tokens"
    rows = row.get("rows")
    if key in row:
        value = row[key]
        if not isinstance(value, list):
            return None, f"{key} is not a list"
        if len(value) != rows:
            return None, f"{key} has {len(value)} rows, expected {rows}"
        out = []
        for i, tokens in enumerate(value):
            if not isinstance(tokens, list) or not tokens or not all(_is_int(t) for t in tokens):
                return None, f"{key}[{i}] is not a non-empty list of ints"
            out.append(list(tokens))
        return out, None
    legacy = row.get(f"{kind}_tokens")
    if rows == 1 and isinstance(legacy, list) and legacy and all(_is_int(t) for t in legacy):
        return [list(legacy)], None
    return None, f"missing {key}"


EXPECT_INELIGIBLE_ZERO_KEYS = (
    "certified_steps", "certified_rows", "offers", "certified", "fallbacks",
    "greedy_offers", "greedy_certified", "greedy_fallbacks",
    "sampled_offers", "sampled_certified", "sampled_fallbacks",
    "greedy_certified_steps", "greedy_certified_rows",
    "sampled_certified_steps", "sampled_certified_rows", "head_builds",
)


def validate_cell(r, configs):
    """Validate one cell (a script-augmented receipt). Returns a list of error strings."""
    errors = []
    cfg = r.get("config")
    if not isinstance(cfg, str) or not cfg:
        errors.append("missing config")
        return errors
    spec = CONFIG_SPECS.get(cfg)
    if spec is None:
        errors.append(f"unknown config {cfg!r}")
        return errors
    sv = r.get("schema_version", 0)
    if not _is_int(sv) or sv < 2:
        errors.append("schema_version must be >= 2")
    for field in REQUIRED_FIELDS:
        if field not in r:
            errors.append(f"missing required field {field}")
    if errors:
        return errors

    type_errors = []
    if not all(_is_int(r[f]) for f in INT_FIELDS):
        type_errors.append("integer fields must be JSON ints")
    if not all(isinstance(r[f], bool) for f in BOOL_FIELDS):
        type_errors.append("flag fields must be JSON booleans")
    if not isinstance(r["mode"], str) or not r["mode"]:
        type_errors.append("mode must be a non-empty string")
    if not isinstance(r["cell"], str) or r["cell"] not in ("baseline", "certified", "fallback"):
        type_errors.append("cell must be baseline, certified or fallback")
    if not _is_int(r["order"]) or r["order"] not in (1, 2, 3, 4):
        type_errors.append("order must be a JSON int in 1..4")
    if not _is_int(r["repetition"]) or r["repetition"] < 1:
        type_errors.append("repetition must be a positive JSON int")
    if not all(
        isinstance(r[f], (int, float)) and not isinstance(r[f], bool)
        and math.isfinite(r[f]) and r[f] >= 0
        for f in TIMING_FIELDS
    ):
        type_errors.append("timing fields must be finite non-negative numbers")
    if type_errors:
        return errors + type_errors

    if r["rows"] != spec["rows"]:
        errors.append(f"config {cfg} requires rows={spec['rows']}, got {r['rows']}")
    if r["bench_temperature"] != spec["bench_temperature"]:
        errors.append(f"config {cfg} bench_temperature mismatch")
    if r["multi_row"] != spec["multi_row"]:
        errors.append(f"config {cfg} multi_row mismatch")
    if r["mode"] != r["cell"]:
        errors.append(f"mode {r['mode']!r} != cell {r['cell']!r}")
    if r["cell"] not in ("baseline", spec["treatment"]):
        errors.append(f"config {cfg} does not allow cell {r['cell']!r}")
    if r["prompt_tokens"] <= 0 or r["steps"] <= 0 or r["seed"] < 0:
        errors.append("prompt_tokens/steps must be positive and seed non-negative")
    if r["sampled_steps"] != min(r["steps"], 64):
        errors.append(
            f"sampled_steps {r['sampled_steps']} != min(steps, 64) = {min(r['steps'], 64)}")
    if any(r[f] < 0 for f in INT_FIELDS):
        errors.append("integer counter fields must be non-negative")
    if r["embedding_quantized"]:
        if r["embedding_bits"] not in (4, 8) or r["embedding_group_size"] != 64:
            errors.append("quantized embedding must be affine 4-bit or 8-bit group-64")
    elif r["embedding_bits"] != 0 or r["embedding_group_size"] != 0:
        errors.append("unquantized embedding must report bits=0 group=0")
    geometry_supported = (
        r["embedding_quantized"] and r["embedding_bits"] == 8
        and r["embedding_group_size"] == 64
    )
    if r["head_geometry_supported"] != geometry_supported:
        errors.append("head_geometry_supported does not match embedding bits/group")
    if r["certified_support"] and not geometry_supported:
        errors.append("certified_support requires affine 8-bit group-64 embedding")
    if geometry_supported and r["cell"] != "baseline" and not r["certified_support"]:
        errors.append("gate-on 8-bit geometry must report certified_support true")

    if r["bench_temperature"] != r["temperature_enabled"] and r["cell"] == "certified":
        errors.append("temperature_enabled does not match bench_temperature")
    if r["multi_row"] != r["multi_row_enabled"] and r["cell"] == "certified":
        errors.append("multi_row_enabled does not match multi_row")
    if r["multi_row"] and r["rows"] == 1:
        errors.append("multi_row config must use rows > 1")
    if r["bench_temperature"] and r["rows"] > 1 and not r["multi_row"]:
        errors.append("temperature rows > 1 require multi_row")

    expected = dict(
        rows=r["rows"], bench_temperature=r["bench_temperature"],
        multi_row=r["multi_row"],
    )
    if cfg in configs and configs[cfg] != expected:
        errors.append(f"config {cfg} metadata changed mid-run: {configs[cfg]} -> {expected}")
    configs.setdefault(cfg, expected)

    parsed = {}
    for kind in ("greedy", "sampled"):
        rows, err = token_rows(r, kind)
        if err:
            errors.append(err)
        else:
            parsed[kind] = rows
    if errors:
        return errors

    greedy_rows = parsed["greedy"]
    sampled_rows = parsed["sampled"]
    if any(len(tokens) > r["steps"] for tokens in greedy_rows):
        errors.append("greedy row token length exceeds steps")
    if any(len(tokens) > r["sampled_steps"] for tokens in sampled_rows):
        errors.append("sampled row token length exceeds sampled_steps")
    if r["greedy_token_count"] != sum(len(t) for t in greedy_rows):
        errors.append("greedy_token_count does not match row lengths")
    if r["sampled_token_count"] != sum(len(t) for t in sampled_rows):
        errors.append("sampled_token_count does not match row lengths")

    cell = r["cell"]
    if cell == "baseline":
        if r["gate_enabled"] or r["force_fallback"] or r["certified_support"]:
            errors.append("baseline cell must have gate/force-fallback/certified support off")
        if r["certified_steps"] != 0 or r["offers"] != 0 or r["certified"] != 0:
            errors.append("baseline cell took certified offers/steps")
        for key in (
            "certified_steps", "certified_rows", "offers", "certified", "fallbacks",
            "greedy_offers", "greedy_certified", "greedy_fallbacks",
            "sampled_offers", "sampled_certified", "sampled_fallbacks",
            "greedy_certified_steps", "greedy_certified_rows",
            "sampled_certified_steps", "sampled_certified_rows",
        ):
            if r[key] != 0:
                errors.append(f"baseline cell {key} must be 0")
        if r["head_builds"] != 0:
            errors.append("baseline cell built a certified head")
        if r["multi_row_enabled"] or r["temperature_enabled"]:
            errors.append("baseline cell must keep new sub-switches off")
    elif cell == "fallback":
        if not (r["gate_enabled"] and r["force_fallback"]):
            errors.append("fallback cell must have gate on and force-fallback on")
        if r["head_builds"] != 0:
            errors.append("fallback cell built a certified head")
        if not r["certified_support"]:
            for key in EXPECT_INELIGIBLE_ZERO_KEYS:
                if r[key] != 0:
                    errors.append(f"expected-ineligible fallback cell {key} must be 0")
        else:
            if r["certified_steps"] != 0 or r["certified_rows"] != 0 or r["certified"] != 0:
                errors.append("fallback cell certified a step or row")
            for key in (
                "greedy_certified_steps", "greedy_certified_rows",
                "sampled_certified_steps", "sampled_certified_rows",
            ):
                if r[key] != 0:
                    errors.append(f"fallback cell {key} must be 0")
            if r["offers"] <= 0 or r["offers"] != r["fallbacks"]:
                errors.append("fallback cell must count offers == fallbacks > 0")
            if r["greedy_offers"] != r["greedy_fallbacks"] or r["greedy_certified"] != 0:
                errors.append("fallback greedy offers must all fall back")
            if r["sampled_offers"] != r["sampled_fallbacks"] or r["sampled_certified"] != 0:
                errors.append("fallback sampled offers must all fall back")
            if r["greedy_offers"] + r["sampled_offers"] != r["offers"]:
                errors.append("fallback offers != greedy + sampled")
            if r["greedy_fallbacks"] + r["sampled_fallbacks"] != r["fallbacks"]:
                errors.append("fallback fallbacks != greedy + sampled")
        if r["multi_row_enabled"] or r["temperature_enabled"]:
            errors.append("force-fallback cell must keep new sub-switches off")
    elif cell == "certified":
        if spec["rows"] == 3 and not r["certified_support"]:
            errors.append("B3 qualification requires certified support")
        if spec["multi_row"] and r["certified_support"]:
            for kind in (["greedy", "sampled"] if spec["bench_temperature"] else ["greedy"]):
                steps = r[f"{kind}_certified_steps"]
                if (steps <= 0 or r[f"{kind}_fallbacks"] != 0
                        or steps != r[f"{kind}_offers"] or steps != r[f"{kind}_certified"]
                        or r[f"{kind}_certified_rows"] != spec["rows"] * steps):
                    errors.append(f"{kind} requires full-batch certification without fallback")
        if not (r["gate_enabled"] and not r["force_fallback"]):
            errors.append("certified cell must have gate on and force-fallback off")
        if not r["certified_support"]:
            for key in EXPECT_INELIGIBLE_ZERO_KEYS:
                if r[key] != 0:
                    errors.append(f"expected-ineligible certified cell {key} must be 0")
            if r["multi_row"] != r["multi_row_enabled"]:
                errors.append("multi_row_enabled does not match multi_row")
            if r["bench_temperature"] != r["temperature_enabled"]:
                errors.append("temperature_enabled does not match bench_temperature")
        else:
            if r["head_builds"] != 1:
                errors.append("certified cell must build the certified head once")
            for key in ("offers", "certified", "fallbacks"):
                if r[f"greedy_{key}"] + r[f"sampled_{key}"] != r[key]:
                    errors.append(f"total {key} != greedy {key} + sampled {key}")
            for key in ("certified_steps", "certified_rows"):
                if r[f"greedy_{key}"] + r[f"sampled_{key}"] != r[key]:
                    errors.append(f"total {key} != greedy + sampled")
            if r["certified"] == 0 or r["certified_steps"] == 0 or r["certified_rows"] == 0:
                errors.append("certified cell certified nothing")
            if r["greedy_certified_steps"] <= 0 or r["greedy_certified"] <= 0:
                errors.append("greedy path did not certify in a certified cell")
            if r["greedy_certified_rows"] <= 0:
                errors.append("greedy path certified zero rows")
            if r["greedy_offers"] != r["greedy_certified"] + r["greedy_fallbacks"]:
                errors.append("greedy_offers != greedy_certified + greedy_fallbacks")
            if r["sampled_offers"] != r["sampled_certified"] + r["sampled_fallbacks"]:
                errors.append("sampled_offers != sampled_certified + sampled_fallbacks")
            if r["bench_temperature"]:
                if r["sampled_certified_steps"] <= 0 or r["sampled_certified"] <= 0:
                    errors.append("temperature-only path did not certify with TEMPERATURE=1")
                if r["sampled_certified_rows"] <= 0:
                    errors.append("temperature-only path certified zero rows")
            else:
                if r["sampled_certified_steps"] != 0 or r["sampled_certified"] != 0:
                    errors.append("temperature-only path certified while TEMPERATURE=0")
                if r["sampled_offers"] > 0 and r["sampled_fallbacks"] != r["sampled_offers"]:
                    errors.append("temperature-only rows must all fall back when TEMPERATURE=0")
            if r["rows"] > 1 and not r["multi_row_enabled"]:
                errors.append("rows > 1 certified cell requires MULTI_ROW=1")
            if r["rows"] == 1 and r["multi_row_enabled"]:
                errors.append("rows == 1 must not set MULTI_ROW=1")
            if r["rows"] > 1:
                if r["greedy_certified_rows"] <= r["greedy_certified_steps"]:
                    errors.append("multi-row greedy cell certified no multi-row steps")
                if r["bench_temperature"] and (
                    r["sampled_certified_rows"] <= r["sampled_certified_steps"]
                ):
                    errors.append("multi-row sampled cell certified no multi-row steps")
    else:
        errors.append(f"unknown cell {cell!r}")
    return errors


def validate_order(rows, meta):
    """Require the complete mirrored ABBA matrix from meta configs/repeats."""
    errors = []
    expected_configs = meta.get("configs") if isinstance(meta, dict) else None
    if isinstance(expected_configs, str):
        expected_configs = [c for c in expected_configs.split(",") if c]
    if not isinstance(expected_configs, list) or not expected_configs:
        errors.append("meta configs must list the expected configs")
        expected_configs = []
    else:
        seen_cfgs = set()
        for cfg in expected_configs:
            if not isinstance(cfg, str) or cfg not in CONFIG_SPECS:
                errors.append(f"meta configs contains unknown config {cfg!r}")
            elif cfg in seen_cfgs:
                errors.append(f"meta configs contains duplicate config {cfg!r}")
            else:
                seen_cfgs.add(cfg)
    raw_repeats = meta.get("repeats") if isinstance(meta, dict) else None
    repeats = None
    if _is_int(raw_repeats):
        repeats = raw_repeats
    elif isinstance(raw_repeats, str) and raw_repeats.isdigit():
        repeats = int(raw_repeats)
    if repeats is None or repeats < 1:
        errors.append("meta repeats must be a positive integer")
        repeats = 0
    groups = {}
    for index, r in enumerate(rows):
        if not isinstance(r, dict):
            errors.append(f"row {index}: receipt is not a JSON object")
            continue
        cfg = r.get("config")
        rep = r.get("repetition")
        order = r.get("order")
        cell = r.get("cell")
        if (
            not isinstance(cfg, str) or not isinstance(cell, str)
            or not _is_int(rep) or rep < 1 or not _is_int(order)
            or order not in (1, 2, 3, 4)
        ):
            errors.append(f"row {index}: missing/invalid config/cell/order/repetition")
            continue
        groups.setdefault((cfg, rep), []).append(r)
    expected_keys = set()
    for cfg in expected_configs:
        if cfg not in CONFIG_SPECS:
            continue
        for rep in range(1, repeats + 1):
            expected_keys.add((cfg, rep))
            cells = groups.get((cfg, rep), [])
            if not cells:
                errors.append(f"config {cfg} rep {rep}: missing complete ABBA group")
                continue
            if len(cells) != 4:
                errors.append(f"config {cfg} rep {rep}: expected 4 cells, got {len(cells)}")
                continue
            cells = sorted(cells, key=lambda x: x["order"])
            orders = [c["order"] for c in cells]
            if orders != [1, 2, 3, 4]:
                errors.append(f"config {cfg} rep {rep}: orders {orders} != [1,2,3,4]")
                continue
            kinds = [c["cell"] for c in cells]
            treatment = CONFIG_SPECS[cfg]["treatment"]
            expected = ["baseline", treatment, treatment, "baseline"]
            if kinds != expected:
                errors.append(f"config {cfg} rep {rep}: cell order {kinds} != mirrored {expected}")
    for (cfg, rep) in sorted(groups):
        if (cfg, rep) not in expected_keys:
            errors.append(f"config {cfg} rep {rep}: unexpected config/repetition group")
    return errors


def equality_check(rows):
    """Compare every cell's row tokens against its config+repetition baseline."""
    mismatches = []
    references = {}
    for r in rows:
        if not isinstance(r, dict) or r.get("cell") != "baseline":
            continue
        cfg = r.get("config")
        rep = r.get("repetition")
        if isinstance(cfg, str) and _is_int(rep) and rep >= 1:
            references.setdefault((cfg, rep), r)
    for r in rows:
        if not isinstance(r, dict):
            continue
        cfg = r.get("config")
        rep = r.get("repetition")
        order = r.get("order")
        cell = r.get("cell")
        ref = references.get((cfg, rep))
        if ref is None:
            mismatches.append((cfg, rep, order, cell, "missing-baseline", 0, 0))
            continue
        for kind in ("greedy", "sampled"):
            ref_rows, _ = token_rows(ref, kind)
            got_rows, _ = token_rows(r, kind)
            if ref_rows is None or got_rows is None:
                mismatches.append((cfg, rep, order, cell, f"{kind}-invalid", 0, 0))
                continue
            if len(ref_rows) != len(got_rows):
                mismatches.append((cfg, rep, order, cell, f"{kind}-rowcount", len(ref_rows), len(got_rows)))
                continue
            for row_index, (a, b) in enumerate(zip(ref_rows, got_rows)):
                if a != b:
                    mismatches.append((cfg, rep, order, cell, f"{kind}-row{row_index}", len(a), len(b)))
    return mismatches


def build_report(rows, meta):
    configs = {}
    errors = []
    for r in rows:
        for e in validate_cell(r, configs):
            errors.append(f"config={r.get('config')} rep={r.get('repetition')} "
                          f"order={r.get('order')} cell={r.get('cell')}: {e}")
    order_errors = validate_order(rows, meta)
    errors.extend(order_errors)
    mismatches = equality_check(rows)
    dry_run = bool(meta.get("dry_run"))

    lines = []
    lines.append("# Gemma 4 certified LM-head v2 ABBA benchmark")
    lines.append("")
    if dry_run:
        lines.append("> **DRY RUN / SELF-TEST — SIMULATED RECEIPTS, NOT A MEASUREMENT.**")
        lines.append("")
    lines.append("| | |")
    lines.append("|---|---|")
    lines.append(f"| Date (UTC) | {meta.get('timestamp', 'unknown')} |")
    lines.append(f"| Chip | {meta.get('chip', 'unknown')} |")
    lines.append(f"| GPU cores | {meta.get('gpu_cores', 'unknown')} |")
    lines.append(f"| RAM (GB) | {meta.get('ram_gb', 'unknown')} |")
    lines.append(f"| macOS | {meta.get('os_version', 'unknown')} |")
    lines.append(f"| Swift | {meta.get('swift_version', 'unknown')} |")
    lines.append(f"| Commit | `{meta.get('git_rev', 'unknown')}` ({meta.get('git_dirty', 'unknown')} dirty file(s)) |")
    lines.append(f"| Branch | {meta.get('git_branch', 'unknown')} |")
    lines.append(f"| Load | {meta.get('load', 'unknown')} |")
    lines.append(f"| Model path | `{meta.get('model_dir', 'unknown')}` |")
    lines.append(f"| Weights manifest SHA-256 | `{meta.get('weights_hash', 'unknown')}` "
                 f"({meta.get('weights_files', 'unknown')} files) |")
    lines.append(f"| Metallib SHA-256 | `{meta.get('metallib_sha', 'unknown')}` |")
    lines.append(f"| Pins | {meta.get('pins', 'unknown')} |")
    lines.append(f"| Decode steps / prompt tokens | {meta.get('steps', 'unknown')} / "
                 f"{meta.get('prompt_tokens', 'unknown')} |")
    lines.append(f"| Repeats (mirrored ABBA per config) | {meta.get('repeats', 'unknown')} |")
    lines.append(f"| Configs | {', '.join(sorted(configs)) if configs else 'none'} |")
    lines.append(f"| Filter | `{meta.get('filter', 'unknown')}` |")
    lines.append("")
    chip = str(meta.get("chip", "unknown"))
    if "M5" not in chip:
        lines.append(f"> **Not an M5 measurement.** Host chip is `{chip}`. Label these numbers "
                     "with this chip; M5 numbers must be measured on M5 Ultra hardware.")
        lines.append("")
    if meta.get("busy_provider"):
        lines.append(f"> Provider/resident warning: `{meta.get('busy_provider')}`. "
                     "Treat these numbers as contended lab measurements.")
        lines.append("")

    lines.append("## Validity and equality")
    lines.append("")
    if errors:
        lines.append("**FAIL — harness/receipt validity errors:**")
        for e in errors:
            lines.append(f"- {e}")
    else:
        lines.append(f"**PASS** — {len(rows)} cells satisfy the v2 receipt contract, "
                     "cell eligibility expectations and mirrored ABBA order.")
    lines.append("")
    if mismatches:
        lines.append("**FAIL — token mismatch between cells and their config baseline:**")
        for m in mismatches:
            lines.append(f"- config {m[0]} rep {m[1]} order {m[2]} cell {m[3]}: "
                         f"{m[4]} differs (reference {m[5]} tokens, got {m[6]})")
    else:
        lines.append("**PASS** — greedy and fixed-seed sampled per-row outputs are "
                     "token-identical to each config's baseline across all "
                     f"{len(rows)} cells.")
    lines.append("")

    if errors:
        lines.append("## Results")
        lines.append("")
        lines.append("Results omitted because receipt/matrix validity errors were found.")
        return "\n".join(lines) + "\n", errors, mismatches
    lines.append("## Results")
    lines.append("")
    lines.append("| config | rep | ord | cell | rows | T-mode | greedy agg TPS | greedy per-row TPS | "
                 "greedy steps/s | sampled agg TPS | peak GiB | cert steps/rows | "
                 "offers/cert/fallback | sampled cert | cand rows last/sum |")
    lines.append("|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    for r in sorted(rows, key=lambda x: (x["config"], x["repetition"], x["order"])):
        lines.append(
            f"| {r['config']} | {r['repetition']} | {r['order']} | {r['cell']} | {r['rows']} | "
            f"{'temp-only' if r['bench_temperature'] else 'greedy'} | "
            f"{r['greedy_decode_tps']:.2f} | {r['greedy_per_row_decode_tps']:.2f} | "
            f"{r['greedy_decode_steps_per_second']:.2f} | {r['sampled_decode_tps']:.2f} | "
            f"{r['mlx_peak_memory_bytes'] / (1 << 30):.2f} | "
            f"{r['certified_steps']}/{r['certified_rows']} | "
            f"{r['offers']}/{r['certified']}/{r['fallbacks']} | "
            f"{r['sampled_certified']} | "
            f"{r.get('candidate_rows_last', 0)}/{r.get('candidate_rows_sum', 0)} |")
    lines.append("")
    lines.append("`greedy agg TPS` counts generated tokens across all rows per second of decode wall "
                 "span; `greedy per-row TPS` is the median per-row rate; `greedy steps/s` is decode "
                 "steps per second. `sampled agg TPS` is the fixed-seed T=0.7 sampled run. "
                 "For rows=1 all three rates coincide.")
    lines.append("")

    lines.append("## Medians by config and cell")
    lines.append("")
    lines.append("| config | rows | T-mode | cell | median greedy agg TPS | median greedy per-row TPS | "
                 "median sampled agg TPS | median peak GiB | certified steps |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|")
    grouped = {}
    for r in rows:
        grouped.setdefault((r["config"], r["cell"]), []).append(r)
    medians = {}
    for (cfg, cell), cells in sorted(grouped.items()):
        g = statistics.median(x["greedy_decode_tps"] for x in cells)
        p = statistics.median(x["greedy_per_row_decode_tps"] for x in cells)
        s = statistics.median(x["sampled_decode_tps"] for x in cells)
        mem = statistics.median(x["mlx_peak_memory_bytes"] for x in cells) / (1 << 30)
        steps = min(x["certified_steps"] for x in cells)
        medians[(cfg, cell)] = (g, p, s, mem)
        lines.append(f"| {cfg} | {cells[0]['rows']} | "
                     f"{'temp-only' if cells[0]['bench_temperature'] else 'greedy'} | {cell} | "
                     f"{g:.2f} | {p:.2f} | {s:.2f} | {mem:.2f} | {steps} |")
    lines.append("")

    lines.append("## Paired delta vs baseline (median of ratios over cells)")
    lines.append("")
    lines.append("| config | treatment | greedy agg TPS ratio | greedy per-row TPS ratio | "
                 "sampled agg TPS ratio | mean peak delta GiB |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for cfg in sorted(configs):
        base = grouped.get((cfg, "baseline"), [])
        if not base:
            continue
        for cell in ("certified", "fallback"):
            treat = grouped.get((cfg, cell), [])
            if not treat:
                continue
            def ratio(a, b, key):
                pairs = [(t[key] / b[key]) for t, b in zip(treat, base) if b[key] > 0]
                return statistics.median(pairs) if pairs else float("nan")
            g_r = ratio(treat, base, "greedy_decode_tps")
            p_r = ratio(treat, base, "greedy_per_row_decode_tps")
            s_r = ratio(treat, base, "sampled_decode_tps")
            mem_d = statistics.mean(
                (t["mlx_peak_memory_bytes"] - b["mlx_peak_memory_bytes"]) / (1 << 30)
                for t, b in zip(treat, base))
            lines.append(f"| {cfg} | {cell} | {g_r:.3f} | {p_r:.3f} | {s_r:.3f} | {mem_d:+.2f} |")
    lines.append("")
    lines.append("A ratio > 1 means the treatment was faster than the baseline for the same "
                 "host/build/weights/prompt geometry. Ratios are paired within repetition; "
                 "treat single-repetition numbers as provisional.")
    lines.append("")
    return "\n".join(lines) + "\n", errors, mismatches


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: receipt is not a JSON object")
            rows.append(obj)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--meta", required=True)
    args = p.parse_args(argv)
    with open(args.meta, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    rows = load_rows(args.results)
    if not rows:
        print("error: no receipt rows", file=sys.stderr)
        return 2
    report, errors, mismatches = build_report(rows, meta)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)
    if errors or mismatches:
        print(f"FAIL: {len(errors)} validity error(s), {len(mismatches)} token mismatch(es)",
              file=sys.stderr)
        return 1
    print("PASS: validity, mirrored ABBA order and token equality", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
