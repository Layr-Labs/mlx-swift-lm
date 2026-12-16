#!/usr/bin/env bash
# Paired M5 Ultra/M5 Max measurement driver for Gemma 4 kernel tuning.
#
# Exercises, on one M5 host with one external eval hook (fresh process per leg,
# taskpolicy -b nice -n 19, serial legs, MLX_ENABLE_TF32=0):
#   1. cb-ops:    DARKBLOOM_GEMMA4_CB_OPS sweep 0/50/100/200/400/1000
#                 (baseline 100 = current default), each non-default value in
#                 an ABBA pair against 100.
#   2. mtp-cb:    DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS 0 vs 1 A/B (default on).
#   3. fused-norms: DARKBLOOM_GEMMA4_FUSED_NORMS 0 vs 1 A/B (library default off).
#   4. compiled-ff: DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD 0 vs 1 A/B (default on).
#   5. group32:   DARKBLOOM_GEMMA4_NAX_GROUP32 0 vs 1 parity legs with
#                 GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1, plus rollback leg
#                 (ROW_MAP=1, GROUP32=0). Uses the same JSON output schema and
#                 workload keys as scripts/benchmark-gemma4-row-mapped-nax-group32.sh
#                 (env adds BENCH_KERNEL_TUNING/BENCH_GROUP/BENCH_MTP_ENABLED/
#                 BENCH_EVIDENCE_CLASS, BENCH_HARNESS=gemma4-kernel-tuning-abba,
#                 and names the candidate arm `candidate` rather than `rowmap`).
#
# The driver never loads, downloads or uploads weights, never stops services,
# and never invents measurements: missing hook output or a failed hook aborts
# the run. Results are labelled lab vs production by --evidence-class.
#
# Validation without weights/GPU/network:
#   bash -n scripts/benchmark-gemma4-kernel-tuning.sh
#   scripts/benchmark-gemma4-kernel-tuning.sh --dry-run [--force-non-m5]
#   scripts/benchmark-gemma4-kernel-tuning.sh --self-test
#
# See docs/benchmarks/gemma4-kernel-tuning-2026-12-16/README.md.

set -euo pipefail

PREFILL_CONTEXTS="4096 8192 16384 32768"
DECODE_PROMPT_TOKENS=8192
DECODE_MAX_TOKENS=256
WORKLOADS_FULL="prefill_4096 prefill_8192 prefill_16384 prefill_32768 decode_8192_256"
WORKLOADS_DECODE="decode_8192_256"
ABBA_LEGS="A1:reference B2:candidate B3:candidate A4:reference"

CB_OPS_BASELINE=100
CB_OPS_VALUES="0 50 100 200 400 1000"

MAX_DRIFT_PCT="1.0"
MAX_DECODE_REGRESSION_PCT="1.0"
MAX_PREFILL_REGRESSION_PCT="1.0"
MIN_DECODE_GAIN_PCT="0.0"
MIN_PREFILL_GAIN_PCT="0.0"
SKIP_ROUTE_CHECK=0
SKIP_HOST_CHECK=0
KEEP_SELF_TEST=0
DRY_RUN=0
SELF_TEST=0
SELF_TEST_MODE=0
FORCE_NON_M5=0
FAMILY="all"
EVAL_CMD=""
OUT_DIR=""
EVIDENCE_CLASS="lab"
USE_TASKPOLICY=1
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SELF_TEST_TMP=""

usage() {
    cat <<'USAGE'
Usage:
  benchmark-gemma4-kernel-tuning.sh --dry-run [--force-non-m5]
  benchmark-gemma4-kernel-tuning.sh --self-test [--keep-self-test]
  benchmark-gemma4-kernel-tuning.sh --eval-cmd <command> [options]

Modes:
  --dry-run                 Print arm matrix, ABBA/sweep schedule, env pins,
                            hook contract, acceptance rules, M5 lane paths and
                            exact commands. No GPU, weights or network. On a
                            non-M5 host this requires --force-non-m5.
  --force-non-m5            Accepted only with --dry-run; allows plan-only
                            output on a non-M5 host (no host qualification).
  --self-test               Exercise scheduling, env propagation, analysis and
                            negative rejection with a synthetic fixture hook.
                            No GPU, weights or network; produces no hardware
                            measurements.
  --eval-cmd <command>      Real M5 run. Invoked fresh for every leg via
                            `bash -c`, with the exact gate environment exported.
                            Must write one JSON object to $BENCH_JSON_OUT.

Options:
  --out-dir <dir>           Output directory (default:
                            ${TMPDIR:-/tmp}/gemma4-kernel-tuning-<UTC>)
  --family all|cb-ops|mtp-cb|group32|fused-norms|compiled-ff
                            Family to run (default: all)
  --cb-ops-values "<list>"  Space-separated CB_OPS values
                            (default: "0 50 100 200 400 1000"; 100 is baseline)
  --evidence-class lab|production
                            Label stamped into summary.json (default: lab)
  --max-drift-pct <pct>     Max same-arm decode tok/s drift (default: 1.0)
  --max-decode-regression-pct <pct>
                            Max allowed median paired decode tok/s regression
                            (default: 1.0)
  --max-prefill-regression-pct <pct>
                            Max allowed median paired prefill TTFT regression
                            per context (default: 1.0)
  --min-decode-gain-pct <pct>
                            Required gain for the decode_gain check when > 0
                            (default: 0.0 = report only)
  --min-prefill-gain-pct <pct>
                            Required prefill gain for the prefill_gain check
                            when > 0 (default: 0.0 = report only)
  --skip-route-event-check  Do not require hook route_events evidence
                            (not recommended for group32 qualification)
  --skip-host-check         Skip competing-provider check (not for
                            qualification; never stops services)
  --no-taskpolicy           Do not wrap legs in `taskpolicy -b nice -n 19`
                            (self-test only; real runs should keep it)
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
        --force-non-m5) FORCE_NON_M5=1; shift ;;
        --eval-cmd)
            [[ $# -ge 2 ]] || die "--eval-cmd needs a value"
            EVAL_CMD="$2"; shift 2 ;;
        --out-dir)
            [[ $# -ge 2 ]] || die "--out-dir needs a value"
            OUT_DIR="$2"; shift 2 ;;
        --family)
            [[ $# -ge 2 ]] || die "--family needs a value"
            FAMILY="$2"; shift 2 ;;
        --cb-ops-values)
            [[ $# -ge 2 ]] || die "--cb-ops-values needs a value"
            CB_OPS_VALUES="$2"; shift 2 ;;
        --evidence-class)
            [[ $# -ge 2 ]] || die "--evidence-class needs a value"
            EVIDENCE_CLASS="$2"; shift 2 ;;
        --max-drift-pct)
            [[ $# -ge 2 ]] || die "--max-drift-pct needs a value"
            MAX_DRIFT_PCT="$2"; shift 2 ;;
        --max-decode-regression-pct)
            [[ $# -ge 2 ]] || die "--max-decode-regression-pct needs a value"
            MAX_DECODE_REGRESSION_PCT="$2"; shift 2 ;;
        --max-prefill-regression-pct)
            [[ $# -ge 2 ]] || die "--max-prefill-regression-pct needs a value"
            MAX_PREFILL_REGRESSION_PCT="$2"; shift 2 ;;
        --min-decode-gain-pct)
            [[ $# -ge 2 ]] || die "--min-decode-gain-pct needs a value"
            MIN_DECODE_GAIN_PCT="$2"; shift 2 ;;
        --min-prefill-gain-pct)
            [[ $# -ge 2 ]] || die "--min-prefill-gain-pct needs a value"
            MIN_PREFILL_GAIN_PCT="$2"; shift 2 ;;
        --skip-route-event-check) SKIP_ROUTE_CHECK=1; shift ;;
        --skip-host-check) SKIP_HOST_CHECK=1; shift ;;
        --no-taskpolicy) USE_TASKPOLICY=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

if [[ "$DRY_RUN" -eq 1 && "$SELF_TEST" -eq 1 ]]; then
    die "--dry-run and --self-test are mutually exclusive"
fi
if [[ "$FORCE_NON_M5" -eq 1 && "$DRY_RUN" -ne 1 ]]; then
    die "--force-non-m5 is accepted only with --dry-run"
fi
validate_pct --max-drift-pct "$MAX_DRIFT_PCT"
validate_pct --max-decode-regression-pct "$MAX_DECODE_REGRESSION_PCT"
validate_pct --max-prefill-regression-pct "$MAX_PREFILL_REGRESSION_PCT"
validate_pct --min-decode-gain-pct "$MIN_DECODE_GAIN_PCT"
validate_pct --min-prefill-gain-pct "$MIN_PREFILL_GAIN_PCT"
case "$FAMILY" in
    all|cb-ops|mtp-cb|group32|fused-norms|compiled-ff) ;;
    *) die "--family must be all, cb-ops, mtp-cb, group32, fused-norms or compiled-ff; got '$FAMILY'" ;;
esac
case "$EVIDENCE_CLASS" in
    lab|production) ;;
    *) die "--evidence-class must be lab or production; got '$EVIDENCE_CLASS'" ;;
esac

for value in $CB_OPS_VALUES; do
    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        die "--cb-ops-values entries must be non-negative integers, got '$value'"
    fi
done
has_candidate=0
for value in $CB_OPS_VALUES; do
    if [[ "$value" -ne "$CB_OPS_BASELINE" ]]; then has_candidate=1; fi
done
if [[ "$has_candidate" -ne 1 ]]; then
    die "--cb-ops-values must contain at least one value other than baseline $CB_OPS_BASELINE"
fi

check_dry_run_host() {
    local chip
    chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    if [[ "$chip" != *"Apple M5"* ]]; then
        if [[ "$FORCE_NON_M5" -ne 1 ]]; then
            die "target hardware is M5 (M5 Ultra preferred; M5 Max supported); this host reports '${chip:-unknown}'. Use --dry-run --force-non-m5 for plan-only validation on non-M5, or --self-test for the synthetic fixture."
        fi
        echo "warning: non-M5 host '${chip:-unknown}' overridden for --dry-run only (--force-non-m5); this is not host qualification." >&2
    fi
}

check_m5_host() {
    local chip
    chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    case "$chip" in
        *"Apple M5"*) ;;
        *)
            die "target hardware is M5 (M5 Ultra preferred; M5 Max supported); this host reports '${chip:-unknown}'. M5 numbers are only valid from M5 hardware. Use --dry-run --force-non-m5 or --self-test for non-M5 validation."
            ;;
    esac
    case "$chip" in
        *"M5 Ultra"*|*"M5 Max"*) ;;
        *) echo "warning: host reports '$chip'; qualification target is M5 Ultra" >&2 ;;
    esac
    if [[ "$SKIP_HOST_CHECK" -ne 1 ]]; then
        local competing
        competing="$(pgrep -fl 'darkbloom|omlx|mlx-server' 2>/dev/null || true)"
        if [[ -n "$competing" ]]; then
            echo "$competing" >&2
            die "competing provider/server process running; never stop owner services. Run on a quiet M5 host once the owner clears it (or pass --skip-host-check only if you accept the risk)."
        fi
    fi
    echo "host: ${chip}; macOS $(sw_vers -productVersion 2>/dev/null || echo unknown); load: $(uptime 2>/dev/null | sed 's/.*load averages*: //')"
}

# run_leg family group arm leg workloads mtp_enabled rollback_leg KEY=VALUE ...
run_leg() {
    local family="$1" group="$2" arm="$3" leg="$4"
    local workloads="$5" mtp_enabled="$6" rollback_leg="$7"
    shift 7
    local slug="${group:+$group/}${leg}-${arm}"
    local leg_dir="$OUT_DIR/$family/$slug"
    mkdir -p "$leg_dir"
    local json="$leg_dir/result.json"
    local log="$leg_dir/hook.log"
    rm -f "$json"

    local -a env_cmd
    env_cmd=(env
        -u DARKBLOOM_GEMMA4_NAX_ROW_MAP -u DARKBLOOM_GEMMA4_NAX_GROUP32
        -u DARKBLOOM_GEMMA4_CB_OPS -u DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS
        -u DARKBLOOM_GEMMA4_FUSED_NORMS -u DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD
        -u DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED
        -u DARKBLOOM_GEMMA4_FUSED_EXPERT_SUM -u DARKBLOOM_GEMMA4_FUSED_ATTENTION_PROLOGUE
        -u DARKBLOOM_GEMMA4_FUSED_ROUTING
        -u GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST
        -u MLX_GEMMA4_NAX_GATHER_STAGED -u MLX_GEMMA4_NAX_GATHER_EXPERIMENT
        -u MLX_COMPILED_DECODE -u MLX_GEMMA4_FUSED_WEIGHTED_UNSORT
        -u DARKBLOOM_GEMMA4_PREFILL_CHUNK_EVAL -u DARKBLOOM_GEMMA4_PREFILL_TAIL_ROWS
        -u DARKBLOOM_GEMMA4_PREFILL_TAIL_MIN_CHUNK -u DARKBLOOM_GEMMA4_PREFILL_LAST_QUERY
        "MLX_ENABLE_TF32=0"
        "DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1"
        "BENCH_HARNESS=gemma4-kernel-tuning-abba"
        "BENCH_KERNEL_TUNING=1"
        "BENCH_FAMILY=$family"
        "BENCH_GROUP=$group"
        "BENCH_ARM=$arm"
        "BENCH_LEG=$leg"
        "BENCH_WORKLOADS=$workloads"
        "BENCH_PREFILL_CONTEXTS=$PREFILL_CONTEXTS"
        "BENCH_DECODE_PROMPT_TOKENS=$DECODE_PROMPT_TOKENS"
        "BENCH_DECODE_MAX_TOKENS=$DECODE_MAX_TOKENS"
        "BENCH_JSON_OUT=$json"
        "BENCH_EVIDENCE_CLASS=$EVIDENCE_CLASS"
        "BENCH_MTP_ENABLED=$mtp_enabled"
        "BENCH_ROLLBACK_LEG=$rollback_leg")
    env_cmd+=("$@")

    {
        echo "family=$family group=$group arm=$arm leg=$leg"
        printf '%s\n' "${env_cmd[*]}"
    } >"$leg_dir/leg.txt"

    echo "  leg $family/${group:+$group/}$leg/$arm"
    local status=0
    if [[ "$SELF_TEST_MODE" -eq 1 ]]; then
        "${env_cmd[@]}" bash -c "$EVAL_CMD" >"$log" 2>&1 || status=$?
    elif [[ "$USE_TASKPOLICY" -ne 1 ]]; then
        die "--no-taskpolicy is valid only with --self-test; real M5 runs require taskpolicy -b nice -n 19"
    elif command -v taskpolicy >/dev/null 2>&1; then
        taskpolicy -b nice -n 19 "${env_cmd[@]}" bash -c "$EVAL_CMD" >"$log" 2>&1 || status=$?
    else
        die "taskpolicy not found; required for M5 qualification (use --self-test for synthetic validation)"
    fi
    if [[ "$status" -ne 0 ]]; then
        echo "error: eval hook failed for $family/$slug (exit $status)" >&2
        tail -n 40 "$log" >&2 || true
        return 1
    fi
    if [[ ! -s "$json" ]]; then
        echo "error: eval hook wrote no JSON to $json for $family/$slug" >&2
        tail -n 40 "$log" >&2 || true
        return 1
    fi
    return 0
}

run_ab_leg() {
    local family="$1" arm="$2" leg="$3" envkey="$4" value="$5"
    local workloads="$6" mtp_enabled="$7" rollback_leg="$8"
    local row_map=1 group32=0 cb_ops=100 mtp=1 fused=0 compiled=1
    case "$envkey" in
        DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS) mtp="$value" ;;
        DARKBLOOM_GEMMA4_FUSED_NORMS) fused="$value" ;;
        DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD) compiled="$value" ;;
        *) die "run_ab_leg: unsupported env key $envkey" ;;
    esac
    run_leg "$family" "" "$arm" "$leg" "$workloads" "$mtp_enabled" "$rollback_leg" \
        "DARKBLOOM_GEMMA4_NAX_ROW_MAP=$row_map" \
        "DARKBLOOM_GEMMA4_NAX_GROUP32=$group32" \
        "DARKBLOOM_GEMMA4_CB_OPS=$cb_ops" \
        "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=$mtp" \
        "DARKBLOOM_GEMMA4_FUSED_NORMS=$fused" \
        "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=$compiled"
}

run_ab_family() {
    local family="$1" envkey="$2" workloads="$3" mtp_enabled="$4"
    run_ab_leg "$family" reference A1 "$envkey" 0 "$workloads" "$mtp_enabled" 0 || return 1
    run_ab_leg "$family" candidate B2 "$envkey" 1 "$workloads" "$mtp_enabled" 0 || return 1
    run_ab_leg "$family" candidate B3 "$envkey" 1 "$workloads" "$mtp_enabled" 0 || return 1
    run_ab_leg "$family" reference A4 "$envkey" 0 "$workloads" "$mtp_enabled" 0 || return 1
}

run_cb_ops_family() {
    local value group
    for value in $CB_OPS_VALUES; do
        if [[ "$value" -eq "$CB_OPS_BASELINE" ]]; then continue; fi
        group="cb$value"
        run_leg cb-ops "$group" baseline A1 "$WORKLOADS_DECODE" 0 0 \
            "DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=0" \
            "DARKBLOOM_GEMMA4_CB_OPS=$CB_OPS_BASELINE" \
            "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
            "DARKBLOOM_GEMMA4_FUSED_NORMS=0" \
            "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" || return 1
        run_leg cb-ops "$group" candidate B2 "$WORKLOADS_DECODE" 0 0 \
            "DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=0" \
            "DARKBLOOM_GEMMA4_CB_OPS=$value" \
            "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
            "DARKBLOOM_GEMMA4_FUSED_NORMS=0" \
            "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" || return 1
        run_leg cb-ops "$group" candidate B3 "$WORKLOADS_DECODE" 0 0 \
            "DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=0" \
            "DARKBLOOM_GEMMA4_CB_OPS=$value" \
            "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
            "DARKBLOOM_GEMMA4_FUSED_NORMS=0" \
            "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" || return 1
        run_leg cb-ops "$group" baseline A4 "$WORKLOADS_DECODE" 0 0 \
            "DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=0" \
            "DARKBLOOM_GEMMA4_CB_OPS=$CB_OPS_BASELINE" \
            "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
            "DARKBLOOM_GEMMA4_FUSED_NORMS=0" \
            "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" || return 1
    done
}

run_group32_family() {
    # Mirrors scripts/benchmark-gemma4-row-mapped-nax-group32.sh gate matrix and
    # hook contract; GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1 enables the Swift
    # test-only production parity suite when the hook is a Swift test runner.
    run_leg group32 "" stock A1 "$WORKLOADS_FULL" 0 0 \
        "DARKBLOOM_GEMMA4_NAX_ROW_MAP=0" "DARKBLOOM_GEMMA4_NAX_GROUP32=0" \
        "DARKBLOOM_GEMMA4_CB_OPS=100" "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
        "DARKBLOOM_GEMMA4_FUSED_NORMS=0" "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" \
        "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1" || return 1
    run_leg group32 "" candidate B2 "$WORKLOADS_FULL" 0 0 \
        "DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=1" \
        "DARKBLOOM_GEMMA4_CB_OPS=100" "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
        "DARKBLOOM_GEMMA4_FUSED_NORMS=0" "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" \
        "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1" || return 1
    run_leg group32 "" candidate B3 "$WORKLOADS_FULL" 0 0 \
        "DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=1" \
        "DARKBLOOM_GEMMA4_CB_OPS=100" "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
        "DARKBLOOM_GEMMA4_FUSED_NORMS=0" "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" \
        "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1" || return 1
    run_leg group32 "" stock A4 "$WORKLOADS_FULL" 0 0 \
        "DARKBLOOM_GEMMA4_NAX_ROW_MAP=0" "DARKBLOOM_GEMMA4_NAX_GROUP32=0" \
        "DARKBLOOM_GEMMA4_CB_OPS=100" "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
        "DARKBLOOM_GEMMA4_FUSED_NORMS=0" "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" \
        "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1" || return 1
    run_leg group32 "" rollback R1 "$WORKLOADS_FULL" 0 1 \
        "DARKBLOOM_GEMMA4_NAX_ROW_MAP=1" "DARKBLOOM_GEMMA4_NAX_GROUP32=0" \
        "DARKBLOOM_GEMMA4_CB_OPS=100" "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1" \
        "DARKBLOOM_GEMMA4_FUSED_NORMS=0" "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1" \
        "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1" || return 1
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
    min_dec_gain_s,
    min_pref_gain_s,
    skip_route_s,
    self_test_s,
    cb_ops_values_s,
    evidence_class,
) = sys.argv[1:12]
max_drift = float(max_drift_s)
max_dec_reg = float(max_dec_reg_s)
max_pref_reg = float(max_pref_reg_s)
min_dec_gain = float(min_dec_gain_s)
min_pref_gain = float(min_pref_gain_s)
skip_route = skip_route_s == "1"
self_test = self_test_s == "1"
cb_ops_values = [int(v) for v in cb_ops_values_s.split() if v]
family_names = (
    ["cb-ops", "mtp-cb", "group32", "fused-norms", "compiled-ff"]
    if families_arg == "all"
    else [name for name in families_arg.split(",") if name]
)

PREFILL = ["prefill_4096", "prefill_8192", "prefill_16384", "prefill_32768"]
DECODE = "decode_8192_256"
WORKLOADS_FULL = PREFILL + [DECODE]
HEX64 = re.compile(r"^[0-9a-f]{64}$")
AB_META = {
    "mtp-cb": ("DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS", 1, "mtp_command_buffers"),
    "fused-norms": ("DARKBLOOM_GEMMA4_FUSED_NORMS", 0, "fused_norms"),
    "compiled-ff": ("DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD", 1, "compiled_feedforward"),
}


def is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def load_result(path, label):
    if not os.path.exists(path):
        raise SystemExit(f"error: missing result for {label}: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        raise SystemExit(f"error: invalid JSON for {label}: {exc}")


def validate_result(result, workloads, label, errors):
    if not isinstance(result, dict):
        errors.append(f"{label}: result is not a JSON object")
        return False
    ok = True
    if not is_int(result.get("route_events")) or result.get("route_events", -1) < 0:
        errors.append(f"{label}: route_events must be a non-negative integer")
        ok = False
    feature_events = result.get("feature_events")
    if feature_events is not None and (
        not isinstance(feature_events, dict)
        or not all(
            isinstance(key, str) and is_int(count) and count >= 0
            for key, count in feature_events.items()
        )
    ):
        errors.append(f"{label}: feature_events must map feature names to non-negative integers")
        ok = False
    items = result.get("workloads")
    if not isinstance(items, dict):
        errors.append(f"{label}: workloads must be an object")
        return False
    for name in workloads:
        item = items.get(name)
        if not isinstance(item, dict):
            errors.append(f"{label}: missing workload {name}")
            ok = False
            continue
        if not is_num(item.get("ttft_ms")) or item["ttft_ms"] <= 0:
            errors.append(f"{label}/{name}: ttft_ms must be a positive number")
            ok = False
        digest = item.get("output_sha256")
        if not isinstance(digest, str) or not HEX64.match(digest):
            errors.append(f"{label}/{name}: output_sha256 must be 64 lowercase hex characters")
            ok = False
        if name.startswith("prefill_"):
            context = int(name.split("_")[1])
            if not is_int(item.get("prompt_tokens")) or item["prompt_tokens"] < context:
                errors.append(f"{label}/{name}: prompt_tokens must be an integer >= {context}")
                ok = False
            if item.get("cached_tokens") != 0:
                errors.append(f"{label}/{name}: cold prefill requires cached_tokens == 0")
                ok = False
        elif name == DECODE:
            if not is_int(item.get("prompt_tokens")) or item["prompt_tokens"] < 8192:
                errors.append(f"{label}/{name}: prompt_tokens must be an integer >= 8192")
                ok = False
            if not is_int(item.get("cached_tokens")) or item["cached_tokens"] <= 0:
                errors.append(f"{label}/{name}: warm decode requires cached_tokens > 0")
                ok = False
            elif is_int(item.get("prompt_tokens")) and item["cached_tokens"] > item["prompt_tokens"]:
                errors.append(f"{label}/{name}: cached_tokens exceeds prompt_tokens")
                ok = False
            if not is_int(item.get("completion_tokens")) or item["completion_tokens"] <= 1:
                errors.append(f"{label}/{name}: completion_tokens must be an integer > 1")
                ok = False
            if not is_num(item.get("decode_tok_s")) or item["decode_tok_s"] <= 0:
                errors.append(f"{label}/{name}: decode_tok_s must be a positive number")
                ok = False
    return ok


def add_check(checks, name, passed, detail, skipped=False):
    entry = {"passed": bool(passed), "detail": detail}
    if skipped:
        entry["skipped"] = True
    checks[name] = entry


def all_checks_pass(checks):
    return all(check["passed"] for check in checks.values() if not check.get("skipped"))


def exact_workload_checks(leg_items, workloads, checks, summary_workloads, label_prefix=""):
    problems = []
    for name in workloads:
        items = {leg: leg_items[leg][name] for leg in leg_items}
        digests = {leg: items[leg]["output_sha256"] for leg in items}
        prompts = {leg: items[leg]["prompt_tokens"] for leg in items}
        completions = {
            leg: items[leg].get("completion_tokens") for leg in items
            if "completion_tokens" in items[leg]
        }
        digest_equal = len(set(digests.values())) == 1
        prompt_equal = len(set(prompts.values())) == 1
        completion_equal = len(set(completions.values())) <= 1
        summary_workloads[name] = {
            "output_sha256": digests[next(iter(digests))],
            "output_digests": digests,
            "prompt_tokens": prompts[next(iter(prompts))],
            "completion_tokens": next(iter(completions.values())) if completions else None,
            "exact_outputs": digest_equal,
            "same_prompt_tokens": prompt_equal,
            "same_completion_tokens": completion_equal,
        }
        if not digest_equal:
            problems.append(f"{name}: output mismatched {sorted(set(digests.values()))}")
        if not prompt_equal:
            problems.append(f"{name}: prompt token counts differ {prompts}")
        if not completion_equal:
            problems.append(f"{name}: completion token counts differ {completions}")
    add_check(
        checks,
        f"{label_prefix}exact_outputs",
        not problems,
        "all ABBA legs matched output_sha256 and token counts"
        if not problems
        else "; ".join(problems),
    )
    return not problems


def cold_warm_checks(leg_items, workloads, checks, prefix=""):
    if any(name in workloads for name in PREFILL):
        cold_ok = all(
            leg_items[leg][name]["cached_tokens"] == 0
            for name in PREFILL if name in workloads for leg in leg_items
        )
        add_check(
            checks,
            f"{prefix}cold_prefill_uncached",
            cold_ok,
            "all prefill workloads reported cached_tokens == 0"
            if cold_ok
            else "a prefill workload reported cached_tokens != 0",
        )
    if DECODE in workloads:
        warm_ok = all(leg_items[leg][DECODE]["cached_tokens"] > 0 for leg in leg_items)
        add_check(
            checks,
            f"{prefix}decode_warm_cached",
            warm_ok,
            "decode workload reported cached prompt tokens on every leg"
            if warm_ok
            else "decode workload did not report cached prompt tokens on every leg",
        )


def decode_pair_metrics(leg_items, reference_legs, candidate_legs, checks, prefix=""):
    a1 = leg_items[reference_legs[0]][DECODE]
    a4 = leg_items[reference_legs[1]][DECODE]
    b2 = leg_items[candidate_legs[0]][DECODE]
    b3 = leg_items[candidate_legs[1]][DECODE]
    forward = b2["decode_tok_s"] / a1["decode_tok_s"]
    reverse = b3["decode_tok_s"] / a4["decode_tok_s"]
    median = statistics.median([forward, reverse])
    drift_ref = abs(a4["decode_tok_s"] / a1["decode_tok_s"] - 1.0) * 100.0
    drift_cand = abs(b3["decode_tok_s"] / b2["decode_tok_s"] - 1.0) * 100.0
    threshold = 1.0 - max_dec_reg / 100.0
    no_regression = median >= threshold
    drift_ok = max(drift_ref, drift_cand) <= max_drift
    metrics = {
        "reference_tok_s": [a1["decode_tok_s"], a4["decode_tok_s"]],
        "candidate_tok_s": [b2["decode_tok_s"], b3["decode_tok_s"]],
        "forward_ratio_candidate_over_reference": forward,
        "reverse_ratio_candidate_over_reference": reverse,
        "median_paired_ratio": median,
        "gain_pct": (median - 1.0) * 100.0,
        "same_arm_drift_pct": {"reference": drift_ref, "candidate": drift_cand},
        "no_regression": no_regression,
    }
    add_check(
        checks,
        f"{prefix}same_arm_decode_drift",
        drift_ok,
        f"reference drift {drift_ref:.4f}%, candidate drift {drift_cand:.4f}% (max {max_drift:.4f}%)",
    )
    add_check(
        checks,
        f"{prefix}decode_regression",
        no_regression,
        f"median paired candidate/reference tok/s ratio {median:.6f} (min {threshold:.4f})",
    )
    if min_dec_gain > 0.0:
        add_check(
            checks,
            f"{prefix}decode_gain",
            median > 1.0 + min_dec_gain / 100.0,
            f"median paired candidate/reference tok/s ratio {median:.6f} (required > {1.0 + min_dec_gain / 100.0:.4f})",
        )
    return metrics


def prefill_pair_metrics(leg_items, workloads, reference_legs, candidate_legs, checks, prefix=""):
    result = {}
    no_regression = True
    gain_contexts = []
    threshold = 1.0 - max_pref_reg / 100.0
    for name in PREFILL:
        if name not in workloads:
            continue
        a1 = leg_items[reference_legs[0]][name]
        a4 = leg_items[reference_legs[1]][name]
        b2 = leg_items[candidate_legs[0]][name]
        b3 = leg_items[candidate_legs[1]][name]
        forward = a1["ttft_ms"] / b2["ttft_ms"]
        reverse = a4["ttft_ms"] / b3["ttft_ms"]
        median = statistics.median([forward, reverse])
        passes = median >= threshold
        if not passes:
            no_regression = False
        if median > 1.0 + min_pref_gain / 100.0:
            gain_contexts.append(name)
        result[name] = {
            "reference_ttft_ms": [a1["ttft_ms"], a4["ttft_ms"]],
            "candidate_ttft_ms": [b2["ttft_ms"], b3["ttft_ms"]],
            "forward_ratio_reference_over_candidate": forward,
            "reverse_ratio_reference_over_candidate": reverse,
            "median_paired_ratio": median,
            "gain_pct": (median - 1.0) * 100.0,
            "no_regression": passes,
        }
    if result:
        add_check(
            checks,
            f"{prefix}prefill_ttft_no_regression",
            no_regression,
            f"median paired reference/candidate TTFT ratio >= {threshold:.4f} at every context"
            if no_regression
            else f"median paired TTFT ratio fell below {threshold:.4f} at one or more contexts",
        )
        if min_pref_gain > 0.0:
            add_check(
                checks,
                f"{prefix}prefill_ttft_gain",
                bool(gain_contexts),
                f"median ratio > {1.0 + min_pref_gain / 100.0:.4f} at: {', '.join(gain_contexts)}"
                if gain_contexts
                else f"no context reached median ratio > {1.0 + min_pref_gain / 100.0:.4f}",
            )
    return result


summary = {
    "harness": "scripts/benchmark-gemma4-kernel-tuning.sh",
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "self_test": self_test,
    "evidence_class": evidence_class,
    "measurement_status": (
        "SELF-TEST FIXTURE - NOT A HARDWARE MEASUREMENT"
        if self_test
        else f"Hook-reported {evidence_class} measurements; driver schedules, validates and aggregates only"
    ),
    "note": (
        "Dry-run and self-test do not load weights or run a GPU. Real values come "
        "only from the external eval hook's JSON; this driver never fills in or "
        "invents timings or digests. Do not pool lab and production evidence."
    ),
    "parameters": {
        "max_drift_pct": max_drift,
        "max_decode_regression_pct": max_dec_reg,
        "max_prefill_regression_pct": max_pref_reg,
        "min_decode_gain_pct": min_dec_gain,
        "min_prefill_gain_pct": min_pref_gain,
        "skip_route_event_check": skip_route,
        "cb_ops_values": cb_ops_values,
        "cb_ops_baseline": 100,
        "prefill_contexts": [4096, 8192, 16384, 32768],
        "decode_prompt_tokens": 8192,
        "decode_max_tokens": 256,
    },
    "families": {},
}

all_qualified = True
for family in family_names:
    checks = {}
    errors = []
    family_summary = {
        "checks": checks,
        "schema_errors": errors,
        "qualified": False,
    }

    if family in AB_META:
        envkey, default_state, feature_key = AB_META[family]
        workload_names = [DECODE]
        leg_arms = [("A1", "reference"), ("B2", "candidate"), ("B3", "candidate"), ("A4", "reference")]
        leg_data = {}
        for leg, arm in leg_arms:
            path = os.path.join(out_dir, family, f"{leg}-{arm}", "result.json")
            leg_data[leg] = load_result(path, f"{family}/{leg}/{arm}")
        schema_ok = True
        for leg, arm in leg_arms:
            schema_ok = validate_result(leg_data[leg], workload_names, f"{family}/{leg}/{arm}", errors) and schema_ok
        family_summary.update({
            "gate_env": {
                "reference": {envkey: "0"},
                "candidate": {envkey: "1"},
                "note": f"all other switches pinned; default_state={default_state}",
            },
            "legs": leg_data,
            "workloads": {},
            "decode": {},
            "prefill": {},
            "checks": checks,
            "schema_errors": errors,
        })
        if not schema_ok:
            add_check(checks, "schema", False, "; ".join(errors))
            all_qualified = False
            summary["families"][family] = family_summary
            print(f"== {family}: FAIL (schema) ==")
            for err in errors:
                print(f"  - {err}")
            for name, check in checks.items():
                status = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
                print(f"  [{status}] {name}: {check['detail']}")
            continue
        leg_items = {leg: leg_data[leg]["workloads"] for leg, _ in leg_arms}
        exact_workload_checks(leg_items, workload_names, checks, family_summary["workloads"])
        cold_warm_checks(leg_items, workload_names, checks)
        family_summary["decode"] = decode_pair_metrics(
            leg_items, ["A1", "A4"], ["B2", "B3"], checks
        )
        family_summary["prefill"] = prefill_pair_metrics(
            leg_items, workload_names, ["A1", "A4"], ["B2", "B3"], checks
        )
        feature_events = {
            leg: leg_data[leg].get("feature_events", {}) for leg, _ in leg_arms
        }
        def feature_count(leg):
            events = feature_events[leg]
            return events.get(feature_key) if isinstance(events, dict) else None
        reference_counts = [feature_count(leg) for leg in ("A1", "A4")]
        candidate_counts = [feature_count(leg) for leg in ("B2", "B3")]
        evidence_ok = all(
            is_int(count) and count == 0 for count in reference_counts
        ) and all(is_int(count) and count > 0 for count in candidate_counts)
        evidence_detail = (
            f"feature={feature_key} reference={reference_counts} candidate={candidate_counts}"
        )
        add_check(
            checks,
            "feature_evidence",
            evidence_ok,
            evidence_detail
            if evidence_ok
            else evidence_detail
            + f"; expected reference {feature_key} == 0 and candidate {feature_key} > 0",
        )
        qualified = all_checks_pass(checks)
        family_summary["qualified"] = qualified
        all_qualified = all_qualified and qualified
        summary["families"][family] = family_summary
        print(f"== {family}: {'PASS' if qualified else 'FAIL'} ==")
        print(
            f"  decode {DECODE}: median paired candidate/reference ratio="
            f"{family_summary['decode']['median_paired_ratio']:.4f} "
            f"({family_summary['decode']['gain_pct']:+.2f}%)"
        )
        for name, check in checks.items():
            status = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
            print(f"  [{status}] {name}: {check['detail']}")
        continue

    if family == "group32":
        workload_names = WORKLOADS_FULL
        leg_arms = [
            ("A1", "stock"), ("B2", "candidate"), ("B3", "candidate"),
            ("A4", "stock"), ("R1", "rollback"),
        ]
        leg_data = {}
        for leg, arm in leg_arms:
            path = os.path.join(out_dir, family, f"{leg}-{arm}", "result.json")
            leg_data[leg] = load_result(path, f"{family}/{leg}/{arm}")
        schema_ok = True
        for leg, arm in leg_arms:
            schema_ok = validate_result(leg_data[leg], workload_names, f"{family}/{leg}/{arm}", errors) and schema_ok
        family_summary.update({
            "gate_env": {
                "stock": {
                    "DARKBLOOM_GEMMA4_NAX_ROW_MAP": "0",
                    "DARKBLOOM_GEMMA4_NAX_GROUP32": "0",
                    "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST": "1",
                },
                "candidate": {
                    "DARKBLOOM_GEMMA4_NAX_ROW_MAP": "1",
                    "DARKBLOOM_GEMMA4_NAX_GROUP32": "1",
                    "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST": "1",
                },
                "rollback": {
                    "DARKBLOOM_GEMMA4_NAX_ROW_MAP": "1",
                    "DARKBLOOM_GEMMA4_NAX_GROUP32": "0",
                    "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST": "1",
                },
            },
            "legs": leg_data,
            "workloads": {},
            "prefill": {},
            "decode": {},
            "rollback": {},
            "checks": checks,
            "schema_errors": errors,
        })
        if not schema_ok:
            add_check(checks, "schema", False, "; ".join(errors))
            all_qualified = False
            summary["families"][family] = family_summary
            print(f"== {family}: FAIL (schema) ==")
            for err in errors:
                print(f"  - {err}")
            for name, check in checks.items():
                status = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
                print(f"  [{status}] {name}: {check['detail']}")
            continue
        leg_items = {leg: leg_data[leg]["workloads"] for leg, _ in leg_arms if leg != "R1"}
        exact_workload_checks(leg_items, workload_names, checks, family_summary["workloads"])
        cold_warm_checks(leg_items, workload_names, checks)
        family_summary["prefill"] = prefill_pair_metrics(
            leg_items, workload_names, ["A1", "A4"], ["B2", "B3"], checks
        )
        family_summary["decode"] = decode_pair_metrics(
            leg_items, ["A1", "A4"], ["B2", "B3"], checks
        )
        route_events = {leg: leg_data[leg]["route_events"] for leg, _ in leg_arms}
        stock_legs = ["A1", "A4"]
        cand_legs = ["B2", "B3"]
        route_ok = all(route_events[leg] == 0 for leg in stock_legs) and all(
            route_events[leg] > 0 for leg in cand_legs
        )
        route_detail = f"stock={[route_events[l] for l in stock_legs]}, candidate={[route_events[l] for l in cand_legs]}"
        if skip_route:
            add_check(checks, "route_events", True, route_detail + " (check skipped)", skipped=True)
        else:
            add_check(
                checks,
                "route_events",
                route_ok,
                route_detail if route_ok else route_detail + "; expected stock route_events == 0 and candidate route_events > 0",
            )
        rollback_result = leg_data["R1"]
        rollback_problems = []
        for name in workload_names:
            item = rollback_result["workloads"][name]
            ref = leg_data["A1"]["workloads"][name]
            if item["output_sha256"] != ref["output_sha256"]:
                rollback_problems.append(f"{name}: output digest differs from stock")
            if item["prompt_tokens"] != ref["prompt_tokens"]:
                rollback_problems.append(f"{name}: prompt_tokens differs from stock")
            if name == DECODE and item.get("completion_tokens") != ref.get("completion_tokens"):
                rollback_problems.append(f"{name}: completion_tokens differs from stock")
        rollback_exact = not rollback_problems
        family_summary["rollback"] = {
            "route_events": rollback_result["route_events"],
            "exact_outputs": rollback_exact,
            "problems": rollback_problems,
            "gate_env": {
                "DARKBLOOM_GEMMA4_NAX_ROW_MAP": "1",
                "DARKBLOOM_GEMMA4_NAX_GROUP32": "0",
                "GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST": "1",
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
                rollback_result["route_events"] == 0,
                f"rollback route_events={rollback_result['route_events']}",
            )
        qualified = all_checks_pass(checks)
        family_summary["qualified"] = qualified
        all_qualified = all_qualified and qualified
        summary["families"][family] = family_summary
        print(f"== {family}: {'PASS' if qualified else 'FAIL'} ==")
        for name in PREFILL:
            row = family_summary["prefill"][name]
            print(
                f"  {name:14s} ratio={row['median_paired_ratio']:.4f} "
                f"gain={row['gain_pct']:+.2f}%"
            )
        print(
            f"  decode {DECODE}: median paired candidate/stock ratio="
            f"{family_summary['decode']['median_paired_ratio']:.4f} "
            f"({family_summary['decode']['gain_pct']:+.2f}%)"
        )
        for name, check in checks.items():
            status = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
            print(f"  [{status}] {name}: {check['detail']}")
        continue

    if family == "cb-ops":
        workload_names = [DECODE]
        candidate_values = [v for v in cb_ops_values if v != 100]
        family_summary.update({
            "gate_env": {
                "baseline": {"DARKBLOOM_GEMMA4_CB_OPS": "100"},
                "candidate": {"DARKBLOOM_GEMMA4_CB_OPS": "value"},
                "note": "all other switches pinned; 0 or less disables command-buffer limits (MLX defaults)",
            },
            "candidates": {},
            "baseline_legs": {},
            "checks": checks,
            "schema_errors": errors,
        })
        any_schema_error = False
        all_reference_values = []
        all_candidate_summaries = []
        for value in candidate_values:
            group = f"cb{value}"
            leg_specs = [("A1", "baseline"), ("B2", "candidate"), ("B3", "candidate"), ("A4", "baseline")]
            leg_data = {}
            group_errors = []
            for leg, arm in leg_specs:
                path = os.path.join(out_dir, "cb-ops", group, f"{leg}-{arm}", "result.json")
                leg_data[leg] = load_result(path, f"cb-ops/{group}/{leg}/{arm}")
            for leg, arm in leg_specs:
                if not validate_result(leg_data[leg], workload_names, f"cb-ops/{group}/{leg}/{arm}", group_errors):
                    any_schema_error = True
            family_summary["baseline_legs"][group] = {
                "A1": leg_data["A1"], "A4": leg_data["A4"],
            }
            if group_errors:
                errors.extend(group_errors)
                family_summary["candidates"][str(value)] = {
                    "value": value,
                    "schema_errors": group_errors,
                    "qualified": False,
                }
                continue
            leg_items = {leg: leg_data[leg]["workloads"] for leg, _ in leg_specs}
            group_checks = {}
            group_summary = {
                "value": value,
                "gate_env": {"DARKBLOOM_GEMMA4_CB_OPS": str(value)},
                "legs": leg_data,
                "workloads": {},
                "decode": {},
                "checks": group_checks,
                "qualified": False,
            }
            exact_workload_checks(leg_items, workload_names, group_checks, group_summary["workloads"])
            cold_warm_checks(leg_items, workload_names, group_checks)
            group_summary["decode"] = decode_pair_metrics(
                leg_items, ["A1", "A4"], ["B2", "B3"], group_checks
            )
            group_summary["qualified"] = all_checks_pass(group_checks)
            all_reference_values.extend([
                leg_data["A1"]["workloads"][DECODE]["decode_tok_s"],
                leg_data["A4"]["workloads"][DECODE]["decode_tok_s"],
            ])
            all_candidate_summaries.append(group_summary)
            family_summary["candidates"][str(value)] = group_summary
            print(
                f"== cb-ops value={value}: "
                f"{'PASS' if group_summary['qualified'] else 'FAIL'}"
            )
            print(
                f"  cb-ops={value}: median paired candidate(={value})/baseline(100) tok/s ratio="
                f"{group_summary['decode']['median_paired_ratio']:.4f} "
                f"({group_summary['decode']['gain_pct']:+.2f}%)"
            )
            for name, check in group_checks.items():
                status = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
                print(f"  [{status}] {name}: {check['detail']}")
            for check in group_checks.values():
                if not check["passed"] and not check.get("skipped"):
                    family_summary["qualified"] = False
        if any_schema_error:
            add_check(checks, "schema", False, "; ".join(errors))
        if all_reference_values:
            baseline_drift = abs(max(all_reference_values) / min(all_reference_values) - 1.0) * 100.0
            add_check(
                checks,
                "baseline_drift_across_sweep",
                baseline_drift <= max_drift,
                f"baseline(100) decode tok/s spread {baseline_drift:.4f}% (max {max_drift:.4f}%)",
            )
        else:
            baseline_drift = None
        family_summary["baseline_drift_pct"] = baseline_drift
        ranking = sorted(
            all_candidate_summaries,
            key=lambda item: item["decode"]["median_paired_ratio"],
            reverse=True,
        )
        family_summary["ranking"] = [
            {
                "value": item["value"],
                "median_paired_ratio": item["decode"]["median_paired_ratio"],
                "gain_pct": item["decode"]["gain_pct"],
                "admissible": item["qualified"],
            }
            for item in ranking
        ]
        admissible = [item for item in ranking if item["qualified"]]
        family_summary["best_admissible_value"] = admissible[0]["value"] if admissible else None
        qualified = bool(all_candidate_summaries) and not any_schema_error and all(
            item["qualified"] for item in all_candidate_summaries
        ) and all_checks_pass(checks)
        family_summary["qualified"] = qualified
        all_qualified = all_qualified and qualified
        summary["families"][family] = family_summary
        print(f"== cb-ops: {'PASS' if qualified else 'FAIL'} ==")
        if family_summary["ranking"]:
            print("  ranking (median candidate/baseline decode tok/s):")
            for row in family_summary["ranking"]:
                print(
                    f"    cb-ops={row['value']}: ratio={row['median_paired_ratio']:.4f} "
                    f"({row['gain_pct']:+.2f}%) admissible={row['admissible']}"
                )
        print(
            f"  best_admissible_value={family_summary['best_admissible_value']} "
            "(default remains 100; no default flip by this script)"
        )
        for name, check in checks.items():
            status = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
            print(f"  [{status}] {name}: {check['detail']}")
        continue

    raise SystemExit(f"error: unknown family in analysis: {family}")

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
    if [[ "$SELF_TEST_MODE" -ne 1 ]]; then
        check_m5_host
    fi

    echo "Gemma4 kernel tuning ABBA bench: out=$OUT_DIR families=$families_arg evidence=$EVIDENCE_CLASS"
    if [[ "$SELF_TEST_MODE" -eq 1 ]]; then
        echo "SELF-TEST MODE: synthetic fixture hook; NOT a hardware measurement"
    fi

    local family
    local selected=""
    if [[ "$families_arg" == "all" ]]; then
        selected="cb-ops mtp-cb group32 fused-norms compiled-ff"
    else
        selected="$(echo "$families_arg" | tr ',' ' ')"
    fi
    for family in $selected; do
        case "$family" in
            cb-ops) run_cb_ops_family || return 1 ;;
            mtp-cb) run_ab_family mtp-cb DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS "$WORKLOADS_DECODE" 1 || return 1 ;;
            fused-norms) run_ab_family fused-norms DARKBLOOM_GEMMA4_FUSED_NORMS "$WORKLOADS_DECODE" 0 || return 1 ;;
            compiled-ff) run_ab_family compiled-ff DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD "$WORKLOADS_DECODE" 0 || return 1 ;;
            group32) run_group32_family || return 1 ;;
            *) die "invalid family: $family" ;;
        esac
    done

    local families_csv
    families_csv="$(echo "$selected" | tr ' ' ',')"
    analyze_suite "$OUT_DIR" "$families_csv" "$MAX_DRIFT_PCT" "$MAX_DECODE_REGRESSION_PCT" \
        "$MAX_PREFILL_REGRESSION_PCT" "$MIN_DECODE_GAIN_PCT" "$MIN_PREFILL_GAIN_PCT" \
        "$SKIP_ROUTE_CHECK" "$SELF_TEST_MODE" "$CB_OPS_VALUES" "$EVIDENCE_CLASS"
}

dry_run() {
    local chip
    chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    cat <<EOF
Gemma4 kernel tuning ABBA benchmark plan
DRY RUN - no GPU/model/network calls, no weights loaded or uploaded, no measurements taken.
Host: ${chip:-unknown}
Evidence class: $EVIDENCE_CLASS (lab vs production; never pool them)
Requested family: $FAMILY

Target hardware: Apple M5 Ultra (preferred) or M5 Max; other hosts are refused for real runs.
A synthetic self-test is host-independent; --dry-run on non-M5 requires --force-non-m5.

What this driver measures (fresh process per leg, serial legs, taskpolicy -b nice -n 19):
  1. cb-ops sweep: DARKBLOOM_GEMMA4_CB_OPS in {$CB_OPS_VALUES}; default/baseline stays 100.
     Each non-100 value runs ABBA vs baseline 100 on workload $WORKLOADS_DECODE
     (MTP command buffers pinned on; plain decode rows; MTP rounds not required).
  2. mtp-cb A/B: DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=0 (reference) vs 1 (candidate),
     default stays on (1); hook runs decode with MTP enabled (BENCH_MTP_ENABLED=1).
  3. fused-norms A/B: DARKBLOOM_GEMMA4_FUSED_NORMS=0 (reference) vs 1 (candidate);
     mlx library default is off; the provider injects 1 on M5 Ultra only. ABBA decode.
  4. compiled-ff A/B: DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=0 (reference) vs 1 (candidate);
     default stays on (1). ABBA decode.
  5. group32 parity: stock (ROW_MAP=0,GROUP32=0), candidate (ROW_MAP=1,GROUP32=1),
     rollback R1 (ROW_MAP=1,GROUP32=0), all with GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1;
     workloads: $WORKLOADS_FULL.
     This matches scripts/benchmark-gemma4-row-mapped-nax-group32.sh's gate matrix,
     workload keys and external eval-hook contract; that script remains the canonical
     group64/group32 ABBA timing driver. The production parity suite is test-only and
     enabled when the hook is a Swift test runner.

Pinned env for every leg (all six set explicitly, overriding the caller's shell):
  DARKBLOOM_GEMMA4_NAX_ROW_MAP=1          (parent group-64 route, default "1")
  DARKBLOOM_GEMMA4_NAX_GROUP32=0          (group-32 gate off by default; exact "1" enables)
  DARKBLOOM_GEMMA4_CB_OPS=100             (default 100; 0 or less disables limits = MLX defaults)
  DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1  (default on: unset/1/true/yes/on)
  DARKBLOOM_GEMMA4_FUSED_NORMS=0          (mlx gate off unless exact "1")
  DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=1 (default on: unset/1/true/yes/on)
  MLX_ENABLE_TF32=0
  DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1
  GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1 only in group32 legs (test-only)
  DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED, fused diagnostic sub-switches,
  MLX_GEMMA4_NAX_GATHER_STAGED/EXPERIMENT explicitly unset (defaults).

Exact rollback env values:
  CB_OPS back to prior default:        DARKBLOOM_GEMMA4_CB_OPS=100   (or unset -> 100)
  CB_OPS back to MLX no-limit default: DARKBLOOM_GEMMA4_CB_OPS=0     (0 or less)
  MTP CB back to default on:           DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1 (or unset)
  MTP CB off (MLX defaults for rounds):DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=0
  group32 rollback to parent group-64: DARKBLOOM_GEMMA4_NAX_GROUP32=0 (or unset); keep ROW_MAP=1
  whole row-map route off:             DARKBLOOM_GEMMA4_NAX_ROW_MAP=0
  FusedNorms rollback (mlx):           DARKBLOOM_GEMMA4_FUSED_NORMS=0 (or unset)
  FusedNorms provider M5 Ultra default: provider injects DARKBLOOM_GEMMA4_FUSED_NORMS=1
                                       via SDKFeatureDefaults (d-inf); operator =0 rolls back
  CompiledFF rollback:                 DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=0 (or false/no/off)
  CompiledFF sorted-path rollback:     DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED=0

ABBA schedule per A/B family (fresh process per leg):
  A1 reference(0) -> B2 candidate(1) -> B3 candidate(1) -> A4 reference(0)
cb-ops schedule (per non-100 value v):
  cb<v>: A1 baseline(CB_OPS=100) -> B2 candidate(CB_OPS=v) -> B3 candidate(CB_OPS=v) -> A4 baseline(100)
group32 schedule:
  A1 stock(ROW_MAP=0) -> B2 candidate(GROUP32=1) -> B3 candidate(GROUP32=1) -> A4 stock
  -> R1 rollback(ROW_MAP=1,GROUP32=0; parity/route check, not in speed ratios)

External eval-hook contract (same as scripts/benchmark-gemma4-row-mapped-nax-group32.sh):
  Invoked as: taskpolicy -b nice -n 19 env ... bash -c <eval-cmd>
  Env passed to every hook:
    BENCH_HARNESS=gemma4-kernel-tuning-abba
    BENCH_KERNEL_TUNING=1
    BENCH_EVIDENCE_CLASS=$EVIDENCE_CLASS
    BENCH_FAMILY=cb-ops|mtp-cb|group32|fused-norms|compiled-ff
    BENCH_GROUP=<cb value group or empty>
    BENCH_ARM=baseline|reference|candidate|stock|rollback
    BENCH_LEG=A1|B2|B3|A4|R1
    BENCH_WORKLOADS="..."
    BENCH_PREFILL_CONTEXTS="$PREFILL_CONTEXTS"
    BENCH_DECODE_PROMPT_TOKENS=$DECODE_PROMPT_TOKENS
    BENCH_DECODE_MAX_TOKENS=$DECODE_MAX_TOKENS
    BENCH_JSON_OUT=<path>
    BENCH_MTP_ENABLED=0|1
    BENCH_ROLLBACK_LEG=0|1
    plus the pinned gate variables above.
  The hook must write one JSON object to \$BENCH_JSON_OUT:
    {
      "route_events": <non-negative integer>,
      "feature_events": {"mtp_command_buffers": <int >= 0>, "fused_norms": <int >= 0>, "compiled_feedforward": <int >= 0>},
      "workloads": {
        "decode_8192_256": {"ttft_ms": <number>, "prompt_tokens": <int >= 8192>, "cached_tokens": <int > 0>, "completion_tokens": <int > 1>, "decode_tok_s": <number>, "output_sha256": "<64 lowercase hex>"},
        "prefill_4096":  {"ttft_ms": <number>, "prompt_tokens": <int >= 4096>, "cached_tokens": 0, "output_sha256": "<64 lowercase hex>"}
        ... (prefill_8192/16384/32768 when requested)
      }
    }
  Required keys are exactly the names in \$BENCH_WORKLOADS; extra keys are ignored.
  output_sha256 must hash the complete emitted token/output sequence with the same method
  in every arm and leg. route_events counts route evidence observed in that leg (for group32
  stock must be 0, candidate > 0, rollback 0). feature_events must be observed runtime
  feature-engagement counts (not echoed env): for the family under test the reference legs
  must report 0 and the candidate legs > 0 for its key (mtp-cb: mtp_command_buffers;
  fused-norms: fused_norms; compiled-ff: compiled_feedforward). For mtp-cb the hook must run
  with MTP enabled (BENCH_MTP_ENABLED=1). For fused-norms and compiled-ff the hook should run
  decode rows including the provider-like M5 Ultra posture; FusedNorms only engages on GPU
  family 17 (M5), width 1...4096, default GPU stream, and after the Readiness self-check.
  The hook must report real measured values; this driver never fills in numbers.

Acceptance rules (current):
  - Exact parity: all ABBA legs of a pair have identical output_sha256, prompt token
    counts and completion token counts for every workload; decode cached_tokens > 0;
    prefill cached_tokens == 0.
  - Same-arm decode drift <= ${MAX_DRIFT_PCT}%; candidate median paired decode tok/s
    ratio >= 1 - ${MAX_DECODE_REGRESSION_PCT}% (no more than ${MAX_DECODE_REGRESSION_PCT}% regression);
    prefill median paired reference/candidate TTFT ratio >= 1 - ${MAX_PREFILL_REGRESSION_PCT}% per context.
  - group32: stock route_events == 0, candidate route_events > 0, rollback outputs match
    stock and rollback route_events == 0.
  - A/B families: reference feature_events key == 0 and candidate feature_events key > 0;
    missing or zero candidate feature evidence fails qualification.
  - cb-ops: baseline(100) spread <= ${MAX_DRIFT_PCT}%; each candidate paired against 100.
    Selection is advisory only; default stays 100 unless the lead decides on M5 evidence.
  - Optional gain checks only when --min-decode-gain-pct / --min-prefill-gain-pct > 0.
  - Any failed check means FAIL; no default flip from this script. No M5 measurements yet.

M5 lane m5u-sandiego (read-only audit captured 2026-12-16T05:18Z; lane is shared):
  SSH: ssh -o BatchMode=yes m5u-sandiego
  Host: Apple M5 Ultra, 256 GB, macOS 27.2.1, Xcode at /Users/darkbloom/Applications/Xcode.app,
        Swift 6.4; default /usr/bin/swift is CLT-only and lacks the metal tool.
        oMLX/omlx-server is currently running (pids observed 6525/25433) so a real run
        refuses the host until the owner clears it; never stop owner services.
  Own worktree: ~/w6-mega/o1-ker/wt/mlx-o1-ker (created 21:18Z; verify checkout/pin before use).
  Other lanes use ~/w6-mega/wt/mlx-verify and ~/w6-mega/wt-bench/mlx (do not edit them).
  Host serialization: ~/w6-mega/run-agent1.sh <logname> <cmd> takes ~/w6-mega/.host.lock;
  run one GPU/Swift job at a time; never run a second GPU job on this host.
  Weights (local read-only paths; driver never loads/uploads/copies weights):
    qat-4bit (15G, 3 safetensors):
      /Users/darkbloom/.cache/huggingface/hub/models--gemma-4-26b-qat-4bit/snapshots/.revision-34f030b1aac6d9459735c2cc81d254cb72a4a6f2714db345619b9e78cc9afefb
      (cluster-model copy: /Users/darkbloom/.cache/huggingface/darkbloom-cluster-models/gemma-4-26b-qat-4bit-2026-06-08-r1)
    8bit (26G, 6 safetensors):
      /Users/darkbloom/.cache/huggingface/hub/models--gemma-4-26b-8bit/snapshots/.revision-34dd3f6eb8bd5153c6d628d94041166b48c4b33f7fca76829155d4287117d23d
      (cluster-model copy: /Users/darkbloom/.cache/huggingface/darkbloom-cluster-models/gemma-4-26b-8bit-2026-05-25-r1)
    No local gemma assistant/drafter weights were found under ~/.cache/huggingface at audit time;
    MTP cells need a local assistant artifact or a synthetic hook (never upload weights).
  Metallib staging:
    seed: /Users/darkbloom/w6-mega/seed/metallib/mlx.metallib
    sha256: 49145a2c8e5c0951e13d3bb8cb327f96eddcb707e308f573b35148fd1a9f962a
    script: /Users/darkbloom/w6-mega/stage-metallib.sh <worktree>
    (copies seed to \$(swift build --show-bin-path)/mlx.metallib and each *.xctest/Contents/MacOS/mlx.metallib;
     prints SHA-256; stage after each build before GPU tests)
  Toolchain exports used by the lane's run scripts:
    export MLX_ENABLE_TF32=0
    export XC=/Users/darkbloom/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift
    export XD=/Users/darkbloom/Applications/Xcode.app/Contents/Developer
    export F=\$XD/Platforms/MacOSX.platform/Developer/Library/Frameworks
    export U=\$XD/Platforms/MacOSX.platform/Developer/usr/lib
    export S=\$XD/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
    cd ~/w6-mega/o1-ker/wt/mlx-o1-ker
    taskpolicy -b nice -n 19 \$XC build --build-system native --build-tests --jobs 4 --disable-automatic-resolution \\
      -Xswiftc -sdk -Xswiftc "\$S" -Xswiftc -F -Xswiftc "\$F" -Xswiftc -I -Xswiftc "\$U" \\
      -Xlinker -F -Xlinker "\$F" -Xlinker -L -Xlinker "\$U" -Xlinker -rpath -Xlinker "\$F" -Xlinker -rpath -Xlinker "\$U"
    ~/w6-mega/stage-metallib.sh ~/w6-mega/o1-ker/wt/mlx-o1-ker
    # Release build for bench hooks: replace \`build --build-tests\` with \`build -c release --build-tests\`.
  Group32 production parity Swift suite (M5/NAX only; gate ON):
    DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 DARKBLOOM_GEMMA4_NAX_GROUP32=1 \\
    GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1 taskpolicy -b nice -n 19 \\
      \$XC test --build-system native --skip-build --jobs 4 --disable-automatic-resolution \\
      --filter 'Gemma4RowMappedNAXGroup32ProductionParityTests' </dev/null
    # Gate OFF rollback suite: same command with DARKBLOOM_GEMMA4_NAX_GROUP32=0 and
    # --filter 'Gemma4RowMappedNAXGroup32RollbackTests'.
  Sibling group32 ABBA driver:
    scripts/benchmark-gemma4-row-mapped-nax-group32.sh --eval-cmd '<hook>' --family both \\
      --out-dir "\$HOME/.capy/work/gemma4-nax-group32-bench/2026-12-16"
  This driver real run on a cleared M5 host:
    scripts/benchmark-gemma4-kernel-tuning.sh --family all \\
      --eval-cmd '<your-hook>' --evidence-class lab \\
      --out-dir "\$HOME/.capy/work/gemma4-kernel-tuning/2026-12-16"
    # Record pins: git rev-parse HEAD, git status --short, metallib SHA-256, weights manifest
    # SHA-256, binary SHA-256, chip/RAM/macOS, load average, and all env values.
    # Never upload weights; never kill oMLX or provider processes.

Validation commands (no GPU/weights/network):
  bash -n scripts/benchmark-gemma4-kernel-tuning.sh
  scripts/benchmark-gemma4-kernel-tuning.sh --dry-run --force-non-m5   # non-M5 plan check
  scripts/benchmark-gemma4-kernel-tuning.sh --self-test                # synthetic fixture
EOF
}

self_test() {
    SELF_TEST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/gemma4-kernel-tuning-selftest.XXXXXX")" \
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
group = os.environ.get("BENCH_GROUP", "")
arm = os.environ["BENCH_ARM"]
leg = os.environ["BENCH_LEG"]
out = os.environ["BENCH_JSON_OUT"]
workloads_requested = os.environ["BENCH_WORKLOADS"].split()

def env_or_unset(name):
    return os.environ.get(name, "UNSET")

is_candidate = arm == "candidate"

prefill_bases = {
    "prefill_4096": 1000.0,
    "prefill_8192": 1900.0,
    "prefill_16384": 3700.0,
    "prefill_32768": 7300.0,
}
decode = 100.0
ttft_mult = 1.0
if family == "cb-ops":
    if arm == "candidate":
        value = int(group[2:])
        decode = 100.0 + min(value, 1000) / 10000.0 * 10.0
        if leg == "B3":
            decode += 0.02
    else:
        if leg == "A4":
            decode += 0.002
elif family == "group32":
    if arm == "candidate":
        ttft_mult = 0.901 if leg == "B3" else 0.90
        decode = 100.7 if leg == "B3" else 101.0
    else:
        ttft_mult = 1.002 if leg == "A4" else 1.0
        decode = 100.05 if leg == "A4" else 100.0
else:
    if arm == "candidate":
        decode = 101.0
        if leg == "B3":
            decode = 100.7
    elif leg == "A4":
        decode = 100.05

if mode == "decode_regression" and family in ("fused-norms", "mtp-cb", "compiled-ff") and is_candidate:
    decode = 94.0
if mode == "decode_regression" and family == "cb-ops" and is_candidate:
    decode = 94.0

workloads = {}
for name in workloads_requested:
    if name in prefill_bases:
        tokens = int(name.split("_")[1])
        digest = hashlib.sha256(f"{family}:{name}:exact".encode()).hexdigest()
        workloads[name] = {
            "ttft_ms": round(prefill_bases[name] * ttft_mult, 4),
            "prompt_tokens": tokens,
            "cached_tokens": 0,
            "output_sha256": digest,
        }
    elif name == "decode_8192_256":
        digest = hashlib.sha256(f"{family}:{name}:exact".encode()).hexdigest()
        if mode == "digest" and is_candidate and leg == "B2" and family in ("mtp-cb", "fused-norms", "compiled-ff"):
            digest = hashlib.sha256(b"deliberate-mismatch-decode").hexdigest()
        if mode == "digest" and is_candidate and leg == "B2" and family == "cb-ops":
            digest = hashlib.sha256(b"deliberate-mismatch-cb-ops").hexdigest()
        if mode in ("digest", "rollback_mismatch") and arm == "rollback" and family == "group32":
            digest = hashlib.sha256(b"deliberate-mismatch-rollback").hexdigest()
        decode_item = {
            "ttft_ms": 2000.0,
            "prompt_tokens": 8204,
            "cached_tokens": 8192,
            "completion_tokens": 256,
            "decode_tok_s": decode,
            "output_sha256": digest,
        }
        if mode == "missing_workload" and is_candidate and leg == "B2" and family == "compiled-ff":
            continue
        workloads[name] = decode_item
    else:
        raise SystemExit(f"mock hook: unexpected workload {name}")

route_events = 0
if family == "group32" and arm == "candidate":
    route_events = 12
if mode == "route_missing" and family == "group32" and is_candidate:
    route_events = 0

feature_events = {}
if family == "mtp-cb":
    feature_events["mtp_command_buffers"] = 4 if is_candidate else 0
elif family == "fused-norms":
    feature_events["fused_norms"] = 5 if is_candidate else 0
elif family == "compiled-ff":
    feature_events["compiled_feedforward"] = 6 if is_candidate else 0
if mode == "feature_missing" and family == "compiled-ff" and is_candidate:
    feature_events["compiled_feedforward"] = 0

result = {
    "route_events": route_events,
    "feature_events": feature_events,
    "workloads": workloads,
    "observed_env": {
        "family": family,
        "group": group,
        "arm": arm,
        "leg": leg,
        "nax_row_map": env_or_unset("DARKBLOOM_GEMMA4_NAX_ROW_MAP"),
        "nax_group32": env_or_unset("DARKBLOOM_GEMMA4_NAX_GROUP32"),
        "cb_ops": env_or_unset("DARKBLOOM_GEMMA4_CB_OPS"),
        "mtp_command_buffers": env_or_unset("DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS"),
        "fused_norms": env_or_unset("DARKBLOOM_GEMMA4_FUSED_NORMS"),
        "compiled_feedforward": env_or_unset("DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD"),
        "prod_test": env_or_unset("GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST"),
        "mtp_enabled": env_or_unset("BENCH_MTP_ENABLED"),
        "evidence_class": env_or_unset("BENCH_EVIDENCE_CLASS"),
        "mlx_enable_tf32": env_or_unset("MLX_ENABLE_TF32"),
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
        USE_TASKPOLICY=0
        run_suite "$tmp/run-pass" "all"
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

def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)

def observed(family, group, leg, arm):
    parts = [root, family]
    if group:
        parts.append(group)
    parts.append(f"{leg}-{arm}")
    parts.append("result.json")
    return load(os.path.join(*parts))["observed_env"]

def check_env(family, group, leg, arm, expected):
    got = observed(family, group, leg, arm)
    defaults = {
        "nax_row_map": "1", "nax_group32": "0", "cb_ops": "100",
        "mtp_command_buffers": "1", "fused_norms": "0", "compiled_feedforward": "1",
        "prod_test": "UNSET", "mtp_enabled": "0", "evidence_class": "lab",
        "mlx_enable_tf32": "0",
    }
    defaults.update(expected)
    for key, want in defaults.items():
        if got.get(key) != want:
            raise SystemExit(f"env mismatch {family}/{group}/{leg}/{arm} {key}: got {got.get(key)!r}, want {want!r}")
    if got.get("family") != family or got.get("group") != group or got.get("arm") != arm or got.get("leg") != leg:
        raise SystemExit(f"leg identity mismatch {family}/{group}/{leg}/{arm}: {got}")

for value in (0, 50, 200, 400, 1000):
    group = f"cb{value}"
    for leg, arm in (("A1", "baseline"), ("B2", "candidate"), ("B3", "candidate"), ("A4", "baseline")):
        expected = {"cb_ops": "100"} if arm == "baseline" else {"cb_ops": str(value)}
        check_env("cb-ops", group, leg, arm, expected)

for leg, arm, mtp in (("A1", "reference", "0"), ("B2", "candidate", "1"), ("B3", "candidate", "1"), ("A4", "reference", "0")):
    check_env("mtp-cb", "", leg, arm, {"mtp_command_buffers": mtp, "mtp_enabled": "1"})
    check_env("fused-norms", "", leg, arm, {"fused_norms": "1" if arm == "candidate" else "0"})
    check_env("compiled-ff", "", leg, arm, {"compiled_feedforward": "1" if arm == "candidate" else "0", "fused_norms": "0"})

check_env("group32", "", "A1", "stock", {"nax_row_map": "0", "nax_group32": "0", "prod_test": "1"})
check_env("group32", "", "B2", "candidate", {"nax_row_map": "1", "nax_group32": "1", "prod_test": "1"})
check_env("group32", "", "B3", "candidate", {"nax_row_map": "1", "nax_group32": "1", "prod_test": "1"})
check_env("group32", "", "A4", "stock", {"nax_row_map": "0", "nax_group32": "0", "prod_test": "1"})
check_env("group32", "", "R1", "rollback", {"nax_row_map": "1", "nax_group32": "0", "prod_test": "1"})

summary = load(os.path.join(root, "summary.json"))
if not summary.get("self_test") or not summary.get("qualified"):
    raise SystemExit("self-test summary was not marked self_test+qualified")
if summary.get("measurement_status") != "SELF-TEST FIXTURE - NOT A HARDWARE MEASUREMENT":
    raise SystemExit("self-test summary measurement_status is not the fixture label")
for family in ("cb-ops", "mtp-cb", "group32", "fused-norms", "compiled-ff"):
    if not summary["families"][family]["qualified"]:
        raise SystemExit(f"self-test {family} was not qualified")
if summary["families"]["group32"]["rollback"]["route_events"] != 0:
    raise SystemExit("self-test rollback route_events not 0")
if summary["families"]["cb-ops"]["best_admissible_value"] not in (0, 50, 200, 400, 1000):
    raise SystemExit("self-test cb-ops best admissible value missing")
if "default_state=1" not in summary["families"]["compiled-ff"]["gate_env"]["note"]:
    raise SystemExit("self-test compiled-ff default_state note is not 1")
for family in ("mtp-cb", "fused-norms", "compiled-ff"):
    check = summary["families"][family]["checks"].get("feature_evidence")
    if not check or not check.get("passed"):
        raise SystemExit(f"self-test {family} feature_evidence check missing or failed")
PY

    local negative_mode negative_family expected_token
    for spec in \
        "digest:fused-norms:exact_outputs" \
        "decode_regression:fused-norms:decode_regression" \
        "route_missing:group32:route_events" \
        "rollback_mismatch:group32:rollback_exact_outputs" \
        "missing_workload:compiled-ff:schema" \
        "feature_missing:compiled-ff:feature_evidence"; do
        IFS=':' read -r negative_mode negative_family expected_token <<<"$spec"
        status=0
        EVAL_CMD="MOCK_MODE='$negative_mode' python3 '$tmp/mock_hook.py'"
        (
            SELF_TEST_MODE=1
            USE_TASKPOLICY=0
            run_suite "$tmp/run-$negative_mode" "$negative_family"
        ) >"$tmp/$negative_mode.log" 2>&1 || status=$?
        EVAL_CMD="$saved_eval_cmd"
        if [[ "$status" -eq 0 ]]; then
            cat "$tmp/$negative_mode.log" >&2
            die "self-test negative scenario '$negative_mode' unexpectedly passed"
        fi
        if ! grep -q "\[FAIL\] $expected_token" "$tmp/$negative_mode.log"; then
            cat "$tmp/$negative_mode.log" >&2
            die "self-test negative scenario '$negative_mode' failed for the wrong reason (expected [FAIL] $expected_token)"
        fi
    done

    echo "SELF-TEST PASSED: scheduling, env pinning across all families, ABBA/sweep analysis, group32 rollback parity and negative rejection verified with a synthetic fixture."
    echo "No GPU, model weights or network were touched; no hardware measurements were produced."
    if [[ "$KEEP_SELF_TEST" -eq 1 ]]; then
        echo "kept self-test scratch: $tmp"
    fi
}

if [[ "$DRY_RUN" -eq 1 ]]; then
    check_dry_run_host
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
    OUT_DIR="${TMPDIR:-/tmp}/gemma4-kernel-tuning-$STAMP"
fi
run_suite "$OUT_DIR" "$FAMILY"
