#!/usr/bin/env bash
# Paired ABBA benchmark driver for Gemma 4 row-mapped NAX on M5 hardware
# (target: M5 Max / M5 Ultra; the route requires a NAX device and the default
# GPU stream, and is never taken on M3 or other non-NAX chips).
#
# Compares, on the same host, model/weights and eval harness:
#   group64: stock (DARKBLOOM_GEMMA4_NAX_ROW_MAP=0) vs candidate
#            (DARKBLOOM_GEMMA4_NAX_ROW_MAP=1, DARKBLOOM_GEMMA4_NAX_GROUP32 unset)
#   group32: stock (DARKBLOOM_GEMMA4_NAX_ROW_MAP=0, ...GROUP32=0) vs candidate
#            (DARKBLOOM_GEMMA4_NAX_ROW_MAP=1, ...GROUP32=1)
# plus a group32 rollback leg (ROW_MAP=1, GROUP32=0) that must match stock
# outputs and take no row-map route.
#
# An external eval hook runs one fresh process per leg and writes the measured
# JSON (see --dry-run for the contract). The hook may wrap a synthetic
# weight/model harness or an LLM/HTTP eval harness. This driver never invents
# or fills in measurements: missing hook output or a failed hook aborts the run.
#
# Validation without weights/GPU:
#   scripts/benchmark-gemma4-row-mapped-nax-group32.sh --dry-run
#   scripts/benchmark-gemma4-row-mapped-nax-group32.sh --self-test
#
# Real M5 run:
#   scripts/benchmark-gemma4-row-mapped-nax-group32.sh \
#       --eval-cmd 'path/to/eval-hook.sh' \
#       --out-dir "$HOME/.capy/work/gemma4-nax-group32-bench/2026-12-16"
#
# See docs/benchmarks/gemma4-row-mapped-nax-group32-2026-12-16/README.md.

set -euo pipefail

PREFILL_CONTEXTS="4096 8192 16384 32768"
DECODE_PROMPT_TOKENS=8192
DECODE_MAX_TOKENS=256
WORKLOAD_KEYS="prefill_4096 prefill_8192 prefill_16384 prefill_32768 decode_8192_256"
ABBA_LEGS="A1:stock B2:rowmap B3:rowmap A4:stock"

MAX_DRIFT_PCT="1.0"
MAX_DECODE_REGRESSION_PCT="1.0"
MAX_PREFILL_REGRESSION_PCT="1.0"
MIN_PREFILL_GAIN_PCT="0.0"
SKIP_ROUTE_CHECK=0
SKIP_HOST_CHECK=0
KEEP_SELF_TEST=0
DRY_RUN=0
SELF_TEST=0
SELF_TEST_MODE=0
FAMILIES="both"
EVAL_CMD=""
OUT_DIR=""
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SELF_TEST_TMP=""

usage() {
    cat <<'USAGE'
Usage:
  benchmark-gemma4-row-mapped-nax-group32.sh --dry-run
  benchmark-gemma4-row-mapped-nax-group32.sh --self-test [--keep-self-test]
  benchmark-gemma4-row-mapped-nax-group32.sh --eval-cmd <command> [options]

Modes:
  --dry-run                 Print the arm matrix, ABBA schedule, hook contract,
                            acceptance rules and commands. Runs no GPU/model.
  --self-test               Exercise scheduling, env propagation, analysis and
                            negative rejection with a synthetic fixture hook.
                            Does not touch the GPU, weights or network, and
                            produces no hardware measurements.
  --eval-cmd <command>      Real M5 run. Invoked fresh for every leg via
                            `bash -c`, with gate environment variables exported.
                            Must write one JSON object to $BENCH_JSON_OUT.

Options:
  --out-dir <dir>           Output directory (default:
                            ${TMPDIR:-/tmp}/gemma4-nax-group32-bench-<UTC>)
  --family both|group32|group64
                            Families to run (default: both)
  --max-drift-pct <pct>     Max same-arm decode tok/s drift (default: 1.0)
  --max-decode-regression-pct <pct>
                            Max allowed median paired decode tok/s regression
                            (default: 1.0)
  --max-prefill-regression-pct <pct>
                            Max allowed median paired prefill TTFT regression
                            per context (default: 1.0)
  --min-prefill-gain-pct <pct>
                            Required median paired prefill TTFT gain at least
                            one context (default: 0.0; ratio must exceed 1.0)
  --skip-route-event-check  Do not require hook-reported route_events evidence
                            (not recommended for qualification)
  --skip-host-check         Skip the M5 chip and competing-process checks
  --keep-self-test          Keep the --self-test temporary directory
  -h, --help                Show this help
USAGE
}

die() {
    echo "error: $*" >&2
    exit 1
}

validate_pct() {
    local name="$1" value="$2"
    if [[ ! "$value" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        die "$name must be a non-negative number, got '$value'"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --self-test) SELF_TEST=1; shift ;;
        --keep-self-test) KEEP_SELF_TEST=1; shift ;;
        --eval-cmd)
            [[ $# -ge 2 ]] || die "--eval-cmd needs a value"
            EVAL_CMD="$2"; shift 2 ;;
        --out-dir)
            [[ $# -ge 2 ]] || die "--out-dir needs a value"
            OUT_DIR="$2"; shift 2 ;;
        --family)
            [[ $# -ge 2 ]] || die "--family needs a value"
            FAMILIES="$2"; shift 2 ;;
        --max-drift-pct)
            [[ $# -ge 2 ]] || die "--max-drift-pct needs a value"
            MAX_DRIFT_PCT="$2"; shift 2 ;;
        --max-decode-regression-pct)
            [[ $# -ge 2 ]] || die "--max-decode-regression-pct needs a value"
            MAX_DECODE_REGRESSION_PCT="$2"; shift 2 ;;
        --max-prefill-regression-pct)
            [[ $# -ge 2 ]] || die "--max-prefill-regression-pct needs a value"
            MAX_PREFILL_REGRESSION_PCT="$2"; shift 2 ;;
        --min-prefill-gain-pct)
            [[ $# -ge 2 ]] || die "--min-prefill-gain-pct needs a value"
            MIN_PREFILL_GAIN_PCT="$2"; shift 2 ;;
        --skip-route-event-check) SKIP_ROUTE_CHECK=1; shift ;;
        --skip-host-check) SKIP_HOST_CHECK=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

if [[ "$DRY_RUN" -eq 1 && "$SELF_TEST" -eq 1 ]]; then
    die "--dry-run and --self-test are mutually exclusive"
fi
validate_pct --max-drift-pct "$MAX_DRIFT_PCT"
validate_pct --max-decode-regression-pct "$MAX_DECODE_REGRESSION_PCT"
validate_pct --max-prefill-regression-pct "$MAX_PREFILL_REGRESSION_PCT"
validate_pct --min-prefill-gain-pct "$MIN_PREFILL_GAIN_PCT"
case "$FAMILIES" in
    both|group32|group64) ;;
    *) die "--family must be both, group32 or group64; got '$FAMILIES'" ;;
esac

check_host() {
    local chip
    chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    case "$chip" in
        *"Apple M5"*) ;;
        *)
            die "target hardware is M5 (M5 Max / M5 Ultra); this host reports '${chip:-unknown}'. The row-mapped NAX route is unavailable on non-NAX chips such as M3. Use --dry-run or --self-test for non-M5 validation."
            ;;
    esac
    case "$chip" in
        *"M5 Max"*|*"M5 Ultra"*) ;;
        *) echo "warning: host reports '$chip'; qualification target is M5 Max / M5 Ultra" >&2 ;;
    esac
    local competing
    competing="$(pgrep -fl 'darkbloom|omlx|mlx-server' 2>/dev/null || true)"
    if [[ -n "$competing" ]]; then
        echo "$competing" >&2
        die "competing provider/server process running; run on a quiet M5 host (or pass --skip-host-check only if you accept the risk)"
    fi
}

run_leg() {
    local family="$1" arm="$2" leg="$3"
    local leg_dir="$OUT_DIR/$family/${leg}-${arm}"
    mkdir -p "$leg_dir"
    local json="$leg_dir/result.json"
    local log="$leg_dir/hook.log"
    rm -f "$json"

    local -a env_cmd
    env_cmd=(env -u DARKBLOOM_GEMMA4_NAX_ROW_MAP -u DARKBLOOM_GEMMA4_NAX_GROUP32
        "BENCH_FAMILY=$family"
        "BENCH_ARM=$arm"
        "BENCH_LEG=$leg"
        "BENCH_WORKLOADS=$WORKLOAD_KEYS"
        "BENCH_PREFILL_CONTEXTS=$PREFILL_CONTEXTS"
        "BENCH_DECODE_PROMPT_TOKENS=$DECODE_PROMPT_TOKENS"
        "BENCH_DECODE_MAX_TOKENS=$DECODE_MAX_TOKENS"
        "BENCH_JSON_OUT=$json"
        "BENCH_HARNESS=gemma4-row-mapped-nax-abba")

    if [[ "$arm" == "rollback" ]]; then
        env_cmd+=("BENCH_ROLLBACK_LEG=1")
    else
        env_cmd+=("BENCH_ROLLBACK_LEG=0")
    fi

    case "$family/$arm" in
        group32/stock)
            env_cmd+=("DARKBLOOM_GEMMA4_NAX_ROW_MAP=0" "DARKBLOOM_GEMMA4_NAX_GROUP32=0") ;;
        group32/rowmap)
            env_cmd+=("DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=1") ;;
        group32/rollback)
            env_cmd+=("DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=0") ;;
        group64/stock)
            env_cmd+=("DARKBLOOM_GEMMA4_NAX_ROW_MAP=0" "DARKBLOOM_GEMMA4_NAX_GROUP32=0") ;;
        group64/rowmap)
            # GROUP32 intentionally unset: parent group-64 behavior.
            env_cmd+=("DARKBLOOM_GEMMA4_NAX_ROW_MAP=1") ;;
        *)
            die "unknown family/arm: $family/$arm" ;;
    esac

    {
        echo "family=$family arm=$arm leg=$leg"
        printf '%s\n' "${env_cmd[*]}"
    } >"$leg_dir/leg.txt"

    echo "  leg $family/$leg/$arm"
    local status=0
    "${env_cmd[@]}" bash -c "$EVAL_CMD" >"$log" 2>&1 || status=$?
    if [[ "$status" -ne 0 ]]; then
        echo "error: eval hook failed for $family/$leg/$arm (exit $status)" >&2
        tail -n 40 "$log" >&2 || true
        return 1
    fi
    if [[ ! -s "$json" ]]; then
        echo "error: eval hook wrote no JSON to $json for $family/$leg/$arm" >&2
        tail -n 40 "$log" >&2 || true
        return 1
    fi
    return 0
}

analyze_suite() {
    python3 - "$@" <<'PY'
import datetime
import json
import math
import os
import re
import statistics
import sys

(
    out_dir,
    families_arg,
    max_drift_s,
    max_dec_reg_s,
    max_pref_reg_s,
    min_gain_s,
    skip_route_s,
    self_test_s,
) = sys.argv[1:9]
max_drift = float(max_drift_s)
max_dec_reg = float(max_dec_reg_s)
max_pref_reg = float(max_pref_reg_s)
min_gain = float(min_gain_s)
skip_route = skip_route_s == "1"
self_test = self_test_s == "1"
family_names = (
    ["group32", "group64"]
    if families_arg == "both"
    else [name for name in families_arg.split(",") if name]
)

PREFILL = ["prefill_4096", "prefill_8192", "prefill_16384", "prefill_32768"]
DECODE = "decode_8192_256"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def load_result(family, leg, arm):
    path = os.path.join(out_dir, family, f"{leg}-{arm}", "result.json")
    if not os.path.exists(path):
        raise SystemExit(f"error: missing result for {family}/{leg}/{arm}: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        raise SystemExit(f"error: invalid JSON for {family}/{leg}/{arm}: {exc}")


def validate_result(result, family, leg, arm, errors):
    label = f"{family}/{leg}/{arm}"
    if not isinstance(result, dict):
        errors.append(f"{label}: result is not a JSON object")
        return False
    ok = True
    if not is_int(result.get("route_events")) or result.get("route_events", -1) < 0:
        errors.append(f"{label}: route_events must be a non-negative integer")
        ok = False
    workloads = result.get("workloads")
    if not isinstance(workloads, dict):
        errors.append(f"{label}: workloads must be an object")
        return False
    for name in PREFILL:
        item = workloads.get(name)
        context = int(name.split("_")[1])
        if not isinstance(item, dict):
            errors.append(f"{label}: missing workload {name}")
            ok = False
            continue
        if not is_num(item.get("ttft_ms")) or item["ttft_ms"] <= 0:
            errors.append(f"{label}/{name}: ttft_ms must be a positive number")
            ok = False
        if not is_int(item.get("prompt_tokens")) or item["prompt_tokens"] < context:
            errors.append(f"{label}/{name}: prompt_tokens must be an integer >= {context}")
            ok = False
        if item.get("cached_tokens") != 0:
            errors.append(f"{label}/{name}: cold prefill requires cached_tokens == 0")
            ok = False
        digest = item.get("output_sha256")
        if not isinstance(digest, str) or not HEX64.match(digest):
            errors.append(f"{label}/{name}: output_sha256 must be 64 lowercase hex characters")
            ok = False
    item = workloads.get(DECODE)
    if not isinstance(item, dict):
        errors.append(f"{label}: missing workload {DECODE}")
        ok = False
    else:
        if not is_num(item.get("ttft_ms")) or item["ttft_ms"] <= 0:
            errors.append(f"{label}/{DECODE}: ttft_ms must be a positive number")
            ok = False
        if not is_int(item.get("prompt_tokens")) or item["prompt_tokens"] < 8192:
            errors.append(f"{label}/{DECODE}: prompt_tokens must be an integer >= 8192")
            ok = False
        if not is_int(item.get("cached_tokens")) or item["cached_tokens"] <= 0:
            errors.append(f"{label}/{DECODE}: warm decode requires cached_tokens > 0")
            ok = False
        elif is_int(item.get("prompt_tokens")) and item["cached_tokens"] > item["prompt_tokens"]:
            errors.append(f"{label}/{DECODE}: cached_tokens exceeds prompt_tokens")
            ok = False
        if not is_int(item.get("completion_tokens")) or item["completion_tokens"] <= 1:
            errors.append(f"{label}/{DECODE}: completion_tokens must be an integer > 1")
            ok = False
        if not is_num(item.get("decode_tok_s")) or item["decode_tok_s"] <= 0:
            errors.append(f"{label}/{DECODE}: decode_tok_s must be a positive number")
            ok = False
        digest = item.get("output_sha256")
        if not isinstance(digest, str) or not HEX64.match(digest):
            errors.append(f"{label}/{DECODE}: output_sha256 must be 64 lowercase hex characters")
            ok = False
    return ok


def add_check(checks, name, passed, detail, skipped=False):
    entry = {"passed": bool(passed), "detail": detail}
    if skipped:
        entry["skipped"] = True
    checks[name] = entry


summary = {
    "harness": "scripts/benchmark-gemma4-row-mapped-nax-group32.sh",
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "self_test": self_test,
    "measurement_status": (
        "SELF-TEST FIXTURE - NOT A HARDWARE MEASUREMENT"
        if self_test
        else "Hook-reported measurements; driver schedules, validates and aggregates only"
    ),
    "note": (
        "Dry-run and self-test do not load weights or run a GPU. Real values come "
        "only from the external eval hook's JSON; this driver never fills in or "
        "invents timings or digests."
    ),
    "parameters": {
        "max_drift_pct": max_drift,
        "max_decode_regression_pct": max_dec_reg,
        "max_prefill_regression_pct": max_pref_reg,
        "min_prefill_gain_pct": min_gain,
        "skip_route_event_check": skip_route,
        "prefill_contexts": [4096, 8192, 16384, 32768],
        "decode_prompt_tokens": 8192,
        "decode_max_tokens": 256,
    },
    "families": {},
}

all_qualified = True
for family in family_names:
    arm_for_leg = [("A1", "stock"), ("B2", "rowmap"), ("B3", "rowmap"), ("A4", "stock")]
    result_by_leg = {}
    errors = []
    for leg, arm in arm_for_leg:
        result_by_leg[leg] = load_result(family, leg, arm)
    rollback_result = None
    if family == "group32":
        rollback_result = load_result(family, "R1", "rollback")

    schema_ok = True
    for leg, arm in arm_for_leg:
        schema_ok = validate_result(result_by_leg[leg], family, leg, arm, errors) and schema_ok
    if rollback_result is not None:
        schema_ok = validate_result(rollback_result, family, "R1", "rollback", errors) and schema_ok

    checks = {}
    family_summary = {
        "gate_env": {
            "stock": {
                "DARKBLOOM_GEMMA4_NAX_ROW_MAP": "0",
                "DARKBLOOM_GEMMA4_NAX_GROUP32": "0",
            },
            "rowmap": (
                {"DARKBLOOM_GEMMA4_NAX_ROW_MAP": "1", "DARKBLOOM_GEMMA4_NAX_GROUP32": "1"}
                if family == "group32"
                else {"DARKBLOOM_GEMMA4_NAX_ROW_MAP": "1", "DARKBLOOM_GEMMA4_NAX_GROUP32": None}
            ),
            **(
                {
                    "rollback": {
                        "DARKBLOOM_GEMMA4_NAX_ROW_MAP": "1",
                        "DARKBLOOM_GEMMA4_NAX_GROUP32": "0",
                    }
                }
                if family == "group32"
                else {}
            ),
        },
        "legs": {leg: result_by_leg[leg] for leg, _ in arm_for_leg},
        "schema_errors": errors,
        "workloads": {},
        "prefill": {},
        "decode": {},
        "same_arm_drift_pct": {},
        "rollback": {},
        "checks": checks,
        "qualified": False,
    }
    if not schema_ok:
        add_check(checks, "schema", False, "; ".join(errors))
        all_qualified = False
        summary["families"][family] = family_summary
        print(f"== {family}: FAIL (schema) ==")
        for err in errors:
            print(f"  - {err}")
        continue

    stock_legs = ["A1", "A4"]
    cand_legs = ["B2", "B3"]
    exact_problems = []
    for name in PREFILL + [DECODE]:
        items = {leg: result_by_leg[leg]["workloads"][name] for leg in stock_legs + cand_legs}
        digests = {leg: items[leg]["output_sha256"] for leg in items}
        prompts = {leg: items[leg]["prompt_tokens"] for leg in items}
        completions = {
            leg: items[leg].get("completion_tokens") for leg in items
            if "completion_tokens" in items[leg]
        }
        digest_equal = len(set(digests.values())) == 1
        prompt_equal = len(set(prompts.values())) == 1
        completion_equal = len(set(completions.values())) <= 1
        family_summary["workloads"][name] = {
            "output_sha256": digests["A1"],
            "output_digests": digests,
            "prompt_tokens": items["A1"]["prompt_tokens"],
            "completion_tokens": items["A1"].get("completion_tokens"),
            "exact_outputs": digest_equal,
            "same_prompt_tokens": prompt_equal,
            "same_completion_tokens": completion_equal,
        }
        if not digest_equal:
            exact_problems.append(f"{name}: output mismatched {sorted(set(digests.values()))}")
        if not prompt_equal:
            exact_problems.append(f"{name}: prompt token counts differ {prompts}")
        if not completion_equal:
            exact_problems.append(f"{name}: completion token counts differ {completions}")

    add_check(
        checks,
        "exact_outputs",
        not exact_problems,
        "all four ABBA legs matched output_sha256 and token counts"
        if not exact_problems
        else "; ".join(exact_problems),
    )

    cold_ok = all(
        result_by_leg[leg]["workloads"][name]["cached_tokens"] == 0
        for name in PREFILL
        for leg, _ in arm_for_leg
    )
    add_check(
        checks,
        "cold_prefill_uncached",
        cold_ok,
        "all prefill workloads reported cached_tokens == 0"
        if cold_ok
        else "a prefill workload reported cached_tokens != 0",
    )

    warm_ok = all(
        result_by_leg[leg]["workloads"][DECODE]["cached_tokens"] > 0
        for leg, _ in arm_for_leg
    )
    add_check(
        checks,
        "decode_warm_cached",
        warm_ok,
        "decode workload reported cached prompt tokens on every leg"
        if warm_ok
        else "decode workload did not report cached prompt tokens on every leg",
    )

    route_events = {leg: result_by_leg[leg]["route_events"] for leg, _ in arm_for_leg}
    route_ok = all(route_events[leg] == 0 for leg in stock_legs) and all(
        route_events[leg] > 0 for leg in cand_legs
    )
    route_detail = (
        f"stock={[route_events[l] for l in stock_legs]}, "
        f"candidate={[route_events[l] for l in cand_legs]}"
    )
    if skip_route:
        add_check(checks, "route_events", True, route_detail + " (check skipped)", skipped=True)
    else:
        add_check(
            checks,
            "route_events",
            route_ok,
            route_detail
            if route_ok
            else route_detail + "; expected stock route_events == 0 and candidate route_events > 0",
        )

    prefill_no_regression = True
    prefill_gain_contexts = []
    for name in PREFILL:
        a1 = result_by_leg["A1"]["workloads"][name]["ttft_ms"]
        b2 = result_by_leg["B2"]["workloads"][name]["ttft_ms"]
        b3 = result_by_leg["B3"]["workloads"][name]["ttft_ms"]
        a4 = result_by_leg["A4"]["workloads"][name]["ttft_ms"]
        forward = a1 / b2
        reverse = a4 / b3
        median = statistics.median([forward, reverse])
        drift_a = abs(a4 / a1 - 1.0) * 100.0
        drift_b = abs(b3 / b2 - 1.0) * 100.0
        threshold = 1.0 - max_pref_reg / 100.0
        passes = median >= threshold
        if not passes:
            prefill_no_regression = False
        if median > 1.0 + min_gain / 100.0:
            prefill_gain_contexts.append(name)
        family_summary["prefill"][name] = {
            "stock_ttft_ms": [a1, a4],
            "candidate_ttft_ms": [b2, b3],
            "forward_ratio_stock_over_candidate": forward,
            "reverse_ratio_stock_over_candidate": reverse,
            "median_paired_ratio": median,
            "gain_pct": (median - 1.0) * 100.0,
            "same_arm_drift_pct": {"stock": drift_a, "candidate": drift_b},
            "no_regression": passes,
        }
        family_summary["same_arm_drift_pct"][f"{name}:ttft"] = {
            "stock": drift_a,
            "candidate": drift_b,
        }

    add_check(
        checks,
        "prefill_ttft_no_regression",
        prefill_no_regression,
        f"median paired stock/candidate TTFT ratio >= {1.0 - max_pref_reg / 100.0:.4f} at every context"
        if prefill_no_regression
        else f"median paired TTFT ratio fell below {1.0 - max_pref_reg / 100.0:.4f} at one or more contexts",
    )
    add_check(
        checks,
        "prefill_ttft_gain",
        bool(prefill_gain_contexts),
        f"median ratio > {1.0 + min_gain / 100.0:.4f} at: {', '.join(prefill_gain_contexts)}"
        if prefill_gain_contexts
        else f"no context reached median ratio > {1.0 + min_gain / 100.0:.4f}",
    )

    decode = {}
    a1 = result_by_leg["A1"]["workloads"][DECODE]
    b2 = result_by_leg["B2"]["workloads"][DECODE]
    b3 = result_by_leg["B3"]["workloads"][DECODE]
    a4 = result_by_leg["A4"]["workloads"][DECODE]
    forward = b2["decode_tok_s"] / a1["decode_tok_s"]
    reverse = b3["decode_tok_s"] / a4["decode_tok_s"]
    median = statistics.median([forward, reverse])
    drift_a = abs(a4["decode_tok_s"] / a1["decode_tok_s"] - 1.0) * 100.0
    drift_b = abs(b3["decode_tok_s"] / b2["decode_tok_s"] - 1.0) * 100.0
    decode_threshold = 1.0 - max_dec_reg / 100.0
    decode_ok = median >= decode_threshold
    drift_ok = max(drift_a, drift_b) <= max_drift
    decode = {
        "stock_tok_s": [a1["decode_tok_s"], a4["decode_tok_s"]],
        "candidate_tok_s": [b2["decode_tok_s"], b3["decode_tok_s"]],
        "forward_ratio_candidate_over_stock": forward,
        "reverse_ratio_candidate_over_stock": reverse,
        "median_paired_ratio": median,
        "gain_pct": (median - 1.0) * 100.0,
        "same_arm_drift_pct": {"stock": drift_a, "candidate": drift_b},
        "no_regression": decode_ok,
    }
    family_summary["decode"] = decode
    family_summary["same_arm_drift_pct"][f"{DECODE}:tok_s"] = {"stock": drift_a, "candidate": drift_b}
    add_check(
        checks,
        "same_arm_decode_drift",
        drift_ok,
        f"stock drift {drift_a:.4f}%, candidate drift {drift_b:.4f}% (max {max_drift:.4f}%)",
    )
    add_check(
        checks,
        "decode_regression",
        decode_ok,
        f"median paired candidate/stock tok/s ratio {median:.6f} (min {decode_threshold:.4f})",
    )

    if rollback_result is not None:
        rollback_problems = []
        for name in PREFILL + [DECODE]:
            item = rollback_result["workloads"][name]
            ref = result_by_leg["A1"]["workloads"][name]
            if item["output_sha256"] != ref["output_sha256"]:
                rollback_problems.append(f"{name}: output digest differs from stock")
            if item["prompt_tokens"] != ref["prompt_tokens"]:
                rollback_problems.append(f"{name}: prompt_tokens differs from stock")
            if name == DECODE and item.get("completion_tokens") != ref.get("completion_tokens"):
                rollback_problems.append(f"{name}: completion_tokens differs from stock")
        rollback_exact = not rollback_problems
        rollback_route_ok = rollback_result["route_events"] == 0
        family_summary["rollback"] = {
            "route_events": rollback_result["route_events"],
            "exact_outputs": rollback_exact,
            "problems": rollback_problems,
            "gate_env": {
                "DARKBLOOM_GEMMA4_NAX_ROW_MAP": "1",
                "DARKBLOOM_GEMMA4_NAX_GROUP32": "0",
            },
        }
        add_check(
            checks,
            "rollback_exact_outputs",
            rollback_exact,
            "group32 rollback leg matched stock output digests and token counts"
            if rollback_exact
            else "; ".join(rollback_problems),
        )
        if skip_route:
            add_check(
                checks,
                "rollback_route_not_taken",
                True,
                f"rollback route_events={rollback_result['route_events']} (check skipped)",
                skipped=True,
            )
        else:
            add_check(
                checks,
                "rollback_route_not_taken",
                rollback_route_ok,
                f"rollback route_events={rollback_result['route_events']}",
            )

    qualified = all(
        check["passed"] for check in checks.values() if not check.get("skipped")
    )
    family_summary["qualified"] = qualified
    all_qualified = all_qualified and qualified
    summary["families"][family] = family_summary

    print(f"== {family}: {'PASS' if qualified else 'FAIL'} ==")
    print("  prefill TTFT (stock/candidate median paired ratio, >1 = candidate faster):")
    for name in PREFILL:
        row = family_summary["prefill"][name]
        print(
            f"    {name:14s} ratio={row['median_paired_ratio']:.4f} "
            f"gain={row['gain_pct']:+.2f}% "
            f"forward={row['forward_ratio_stock_over_candidate']:.4f} "
            f"reverse={row['reverse_ratio_stock_over_candidate']:.4f}"
        )
    print(
        f"  decode {DECODE}: median ratio={decode['median_paired_ratio']:.4f} "
        f"({decode['gain_pct']:+.2f}%), stock drift={drift_a:.4f}%, candidate drift={drift_b:.4f}%"
    )
    for name, check in checks.items():
        status = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
        print(f"  [{status}] {name}: {check['detail']}")

summary["qualified"] = all_qualified
summary_path = os.path.join(out_dir, "summary.json")
with open(summary_path, "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(f"summary: {summary_path}")
print(f"RESULT: {'PASS' if all_qualified else 'FAIL'}")
sys.exit(0 if all_qualified else 1)
PY
}

run_suite() {
    local out_dir="$1"
    local families_arg="$2"
    OUT_DIR="$out_dir"
    mkdir -p "$OUT_DIR"
    if [[ -e "$OUT_DIR/summary.json" ]]; then
        die "refusing to overwrite existing $OUT_DIR/summary.json"
    fi
    if [[ "$SELF_TEST_MODE" -ne 1 && "$SKIP_HOST_CHECK" -ne 1 ]]; then
        check_host
    fi
    local family_specs
    case "$families_arg" in
        both) family_specs="group32 group64" ;;
        group32|group64) family_specs="$families_arg" ;;
        *) die "invalid family: $families_arg" ;;
    esac

    echo "Gemma4 row-mapped NAX ABBA bench: out=$OUT_DIR families=$family_specs"
    if [[ "$SELF_TEST_MODE" -eq 1 ]]; then
        echo "SELF-TEST MODE: synthetic fixture hook; NOT a hardware measurement"
    fi

    local family leg arm
    for family in $family_specs; do
        for spec in $ABBA_LEGS; do
            leg="${spec%%:*}"
            arm="${spec##*:}"
            run_leg "$family" "$arm" "$leg" || return 1
        done
        if [[ "$family" == "group32" ]]; then
            run_leg "$family" "rollback" "R1" || return 1
        fi
    done

    local families_csv
    families_csv="$(echo "$family_specs" | tr ' ' ',')"
    analyze_suite "$OUT_DIR" "$families_csv" "$MAX_DRIFT_PCT" "$MAX_DECODE_REGRESSION_PCT" \
        "$MAX_PREFILL_REGRESSION_PCT" "$MIN_PREFILL_GAIN_PCT" "$SKIP_ROUTE_CHECK" "$SELF_TEST_MODE"
}

dry_run() {
    cat <<EOF
Gemma4 row-mapped NAX ABBA benchmark plan
DRY RUN - no GPU/model/network calls, no measurements taken.

Target hardware: Apple M5 Max or M5 Ultra (NAX required).
Assumptions:
  - Same quiet host for every leg, same model weights, same built binary/metallib,
    same macOS/Metal library and same request corpus for stock and candidate.
  - The row-mapped NAX route requires H2816/F704/E128 expert banks, affine 4-bit,
    topK 8, 64-2048 tokens and the default GPU stream; non-NAX chips (including
    M3) fall back to the stock path and cannot measure this route.
  - Each leg is a fresh process; the hook receives the gate variables below and
    must not override them.

Arms:
  group32 stock:    DARKBLOOM_GEMMA4_NAX_ROW_MAP=0 DARKBLOOM_GEMMA4_NAX_GROUP32=0
  group32 rowmap:   DARKBLOOM_GEMMA4_NAX_ROW_MAP=1 DARKBLOOM_GEMMA4_NAX_GROUP32=1
  group32 rollback: DARKBLOOM_GEMMA4_NAX_ROW_MAP=1 DARKBLOOM_GEMMA4_NAX_GROUP32=0
  group64 stock:    DARKBLOOM_GEMMA4_NAX_ROW_MAP=0 DARKBLOOM_GEMMA4_NAX_GROUP32=0
  group64 rowmap:   DARKBLOOM_GEMMA4_NAX_ROW_MAP=1 (DARKBLOOM_GEMMA4_NAX_GROUP32 unset)

ABBA schedule per family (fresh process per leg):
  A1 stock -> B2 rowmap -> B3 rowmap -> A4 stock
  group32 also runs rollback leg R1 after the four ABBA legs (parity/route check,
  not included in speed ratios).

Requested families: $FAMILIES

Workloads per leg (all keys required in the hook JSON):
  Prefill, uncached cold TTFT: prefill_4096 prefill_8192 prefill_16384 prefill_32768
  Warm decode regression:      decode_8192_256 (prompt 8192+ tokens, 256 completion tokens)
  Contexts: $PREFILL_CONTEXTS ; decode prompt: $DECODE_PROMPT_TOKENS ; decode max tokens: $DECODE_MAX_TOKENS

Hook contract:
  Invoked as: bash -c <eval-cmd> with env gate variables above plus:
    BENCH_FAMILY=group32|group64
    BENCH_ARM=stock|rowmap|rollback
    BENCH_LEG=A1|B2|B3|A4|R1
    BENCH_WORKLOADS="$WORKLOAD_KEYS"
    BENCH_PREFILL_CONTEXTS="$PREFILL_CONTEXTS"
    BENCH_DECODE_PROMPT_TOKENS=$DECODE_PROMPT_TOKENS
    BENCH_DECODE_MAX_TOKENS=$DECODE_MAX_TOKENS
    BENCH_JSON_OUT=<path>
    BENCH_ROLLBACK_LEG=0|1
  The hook must write one JSON object to \$BENCH_JSON_OUT:
    {
      "route_events": <non-negative integer>,
      "workloads": {
        "prefill_4096":  {"ttft_ms": <number>, "prompt_tokens": <int >= 4096>, "cached_tokens": 0, "output_sha256": "<64 lowercase hex>"},
        "prefill_8192":  { ... },
        "prefill_16384": { ... },
        "prefill_32768": { ... },
        "decode_8192_256": {"ttft_ms": <number>, "prompt_tokens": <int >= 8192>, "cached_tokens": <int > 0>, "completion_tokens": <int > 1>, "decode_tok_s": <number>, "output_sha256": "<64 lowercase hex>"}
      }
    }
  output_sha256 must digest the complete emitted token sequence/output for the
  workload (same method in every arm and leg). route_events must count the
  row-mapped route evidence actually observed in that leg (for example constructed
  v2.gemma4.nax.row_map pairs or equivalent dispatches); stock must report 0 and
  rowmap candidates must report > 0.

Acceptance thresholds (current): decode same-arm drift <= ${MAX_DRIFT_PCT}%,
median paired decode tok/s regression <= ${MAX_DECODE_REGRESSION_PCT}%,
median paired prefill TTFT regression <= ${MAX_PREFILL_REGRESSION_PCT}% per context,
and at least one prefill context median ratio > 1 + ${MIN_PREFILL_GAIN_PCT}%
(median ratio is stock TTFT / candidate TTFT; > 1 means the candidate is faster).
Outputs must be bit-exact
(output_sha256 and token counts equal across all legs), prefill cached_tokens
must be 0, and rollback outputs must match stock with no row-map route.

Commands:
  Validate script syntax:  bash -n scripts/benchmark-gemma4-row-mapped-nax-group32.sh
  Self-test (no weights):  scripts/benchmark-gemma4-row-mapped-nax-group32.sh --self-test
  Dry run (no weights):    scripts/benchmark-gemma4-row-mapped-nax-group32.sh --dry-run
  M5 run:
    scripts/benchmark-gemma4-row-mapped-nax-group32.sh \\
      --eval-cmd 'path/to/eval-hook.sh' \\
      --out-dir "\$HOME/.capy/work/gemma4-nax-group32-bench/2026-12-16"
EOF
}

self_test() {
    SELF_TEST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/gemma4-nax-group32-selftest.XXXXXX")" \
        || die "mktemp failed"
    local tmp="$SELF_TEST_TMP"
    if [[ "$KEEP_SELF_TEST" -ne 1 ]]; then
        trap 'rm -rf "$SELF_TEST_TMP"' EXIT
    fi
    echo "self-test scratch: $tmp"

    cat >"$tmp/mock_hook.py" <<'PY'
import hashlib
import json
import os

mode = os.environ.get("MOCK_MODE", "pass")
family = os.environ["BENCH_FAMILY"]
arm = os.environ["BENCH_ARM"]
leg = os.environ["BENCH_LEG"]
out = os.environ["BENCH_JSON_OUT"]

def env_or_unset(name):
    return os.environ.get(name, "UNSET")

row_map = env_or_unset("DARKBLOOM_GEMMA4_NAX_ROW_MAP")
group32 = env_or_unset("DARKBLOOM_GEMMA4_NAX_GROUP32")

prefill_bases = {
    "prefill_4096": 1000.0,
    "prefill_8192": 1900.0,
    "prefill_16384": 3700.0,
    "prefill_32768": 7300.0,
}
if arm in ("stock", "rollback"):
    ttft_mult = 1.002 if leg == "A4" else 1.0
    decode = 100.05 if leg == "A4" else 100.0
else:
    ttft_mult = 0.901 if leg == "B3" else 0.90
    decode = 100.7 if leg == "B3" else 101.0
if mode == "decode_regression" and arm == "rowmap":
    decode = 94.0

workloads = {}
for name, base_ttft in prefill_bases.items():
    tokens = int(name.split("_")[1])
    digest = hashlib.sha256(f"{family}:{name}:exact".encode()).hexdigest()
    if mode == "digest" and arm == "rowmap" and leg == "B2" and name == "prefill_4096":
        digest = hashlib.sha256(b"deliberate-mismatch").hexdigest()
    workloads[name] = {
        "ttft_ms": round(base_ttft * ttft_mult, 4),
        "prompt_tokens": tokens,
        "cached_tokens": 0,
        "output_sha256": digest,
    }
decode_digest = hashlib.sha256(f"{family}:decode_8192_256:exact".encode()).hexdigest()
if mode == "digest" and arm == "rowmap" and leg == "B2":
    decode_digest = hashlib.sha256(b"deliberate-mismatch-decode").hexdigest()
workloads["decode_8192_256"] = {
    "ttft_ms": round(2000.0 * ttft_mult, 4),
    "prompt_tokens": 8204,
    "cached_tokens": 8192,
    "completion_tokens": 256,
    "decode_tok_s": decode,
    "output_sha256": decode_digest,
}

route_events = 0 if arm in ("stock", "rollback") else 12
if mode == "route_missing" and arm == "rowmap":
    route_events = 0

result = {
    "route_events": route_events,
    "workloads": workloads,
    "observed_env": {
        "family": family,
        "arm": arm,
        "leg": leg,
        "row_map": row_map,
        "group32": group32,
    },
    "fixture": True,
}
with open(out, "w", encoding="utf-8") as handle:
    json.dump(result, handle, indent=2, sort_keys=True)
PY

    local saved_eval_cmd="$EVAL_CMD"
    local status=0
    EVAL_CMD="MOCK_MODE=pass python3 '$tmp/mock_hook.py'"
    (
        SELF_TEST_MODE=1
        run_suite "$tmp/run-pass" "both"
    ) >"$tmp/pass.log" 2>&1 || status=$?
    EVAL_CMD="$saved_eval_cmd"
    if [[ "$status" -ne 0 ]]; then
        cat "$tmp/pass.log" >&2
        die "self-test positive scenario failed (expected PASS)"
    fi

    python3 - "$tmp/run-pass" <<'PY'
import json
import os
import sys

root = sys.argv[1]
e = "UNSET"

def observed(family, leg, arm):
    with open(os.path.join(root, family, f"{leg}-{arm}", "result.json"), encoding="utf-8") as h:
        return json.load(h)["observed_env"]

expectations = [
    ("group64", "A1", "stock", "0", "0"),
    ("group64", "B2", "rowmap", "1", e),
    ("group64", "A4", "stock", "0", "0"),
    ("group32", "A1", "stock", "0", "0"),
    ("group32", "B2", "rowmap", "1", "1"),
    ("group32", "B3", "rowmap", "1", "1"),
    ("group32", "R1", "rollback", "1", "0"),
]
for family, leg, arm, row_map, group32 in expectations:
    got = observed(family, leg, arm)
    if got["row_map"] != row_map or got["group32"] != group32:
        raise SystemExit(
            f"env mismatch for {family}/{leg}/{arm}: got {got}, expected row_map={row_map} group32={group32}"
        )
    if got["family"] != family or got["arm"] != arm or got["leg"] != leg:
        raise SystemExit(f"leg identity mismatch for {family}/{leg}/{arm}: {got}")

with open(os.path.join(root, "summary.json"), encoding="utf-8") as h:
    summary = json.load(h)
if not summary.get("self_test") or not summary.get("qualified"):
    raise SystemExit("self-test summary was not marked self_test+qualified")
for family in ("group32", "group64"):
    if not summary["families"][family]["qualified"]:
        raise SystemExit(f"self-test {family} was not qualified")
if summary["families"]["group32"]["rollback"]["route_events"] != 0:
    raise SystemExit("self-test rollback route_events not 0")
PY

    local negative_mode expected_token
    for pair in "digest:exact_outputs" "decode_regression:decode_regression" "route_missing:route_events"; do
        negative_mode="${pair%%:*}"
        expected_token="${pair##*:}"
        status=0
        EVAL_CMD="MOCK_MODE='$negative_mode' python3 '$tmp/mock_hook.py'"
        (
            SELF_TEST_MODE=1
            run_suite "$tmp/run-$negative_mode" "group32"
        ) >"$tmp/$negative_mode.log" 2>&1 || status=$?
        EVAL_CMD="$saved_eval_cmd"
        if [[ "$status" -eq 0 ]]; then
            cat "$tmp/$negative_mode.log" >&2
            die "self-test negative scenario '$negative_mode' unexpectedly passed"
        fi
        if ! grep -q "\[FAIL\] $expected_token" "$tmp/$negative_mode.log"; then
            cat "$tmp/$negative_mode.log" >&2
            die "self-test negative scenario '$negative_mode' failed for the wrong reason"
        fi
    done

    echo "SELF-TEST PASSED: scheduling, gate-env matrix, ABBA analysis, rollback parity and negative rejection verified with a synthetic fixture."
    echo "No GPU, model weights or network were touched; no hardware measurements were produced."
    if [[ "$KEEP_SELF_TEST" -eq 1 ]]; then
        echo "kept self-test scratch: $tmp"
    fi
}

if [[ "$DRY_RUN" -eq 1 ]]; then
    dry_run
    exit 0
fi
if [[ "$SELF_TEST" -eq 1 ]]; then
    self_test
    exit 0
fi

if [[ -z "$EVAL_CMD" ]]; then
    die "real run requires --eval-cmd (or use --dry-run / --self-test)"
fi
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="${TMPDIR:-/tmp}/gemma4-nax-group32-bench-$STAMP"
fi
run_suite "$OUT_DIR" "$FAMILIES"
