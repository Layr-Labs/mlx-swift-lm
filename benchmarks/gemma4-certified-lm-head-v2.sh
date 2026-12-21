#!/usr/bin/env bash
# Gemma 4 certified LM-head v2 ABBA benchmark and token-equality harness.
#
# Proposal extended from benchmarks/gemma4-certified-lm-head.sh (v1). Each cell is a
# fresh release test process so process-once switches are read cleanly. Real cells
# invoke the opt-in GPU test:
#
#   Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2
#
# (override with --filter; the v1 test does not emit the per-row v2 receipt).
#
# Configs (paired mirrored ABBA per repetition: baseline, treatment, treatment, baseline):
#
#   greedy-r1    rows=1 greedy                     baseline vs certified
#   greedy-r2    rows=2 greedy, MULTI_ROW=1        baseline vs certified
#   greedy-r3    rows=3 mandatory full-batch certification
#   temp-r3      rows=3 mandatory greedy and sampled full-batch certification
#   greedy-r4    rows=4 greedy, MULTI_ROW=1        baseline vs certified
#   greedy-r8    rows=8 greedy, MULTI_ROW=1        baseline vs certified
#   temp-r1      rows=1 temperature-only, TEMPERATURE=1        baseline vs certified
#   temp-r4      rows=4 temperature-only, TEMPERATURE=1,
#                MULTI_ROW=1                       baseline vs certified
#   fallback-r1  rows=1 greedy, gate=1 + FORCE_FALLBACK=1      baseline vs force-fallback
#
# Baseline cells keep DARKBLOOM_GEMMA4_CERTIFIED_HEAD=0 and both new sub-switches 0.
# Treatment cells set gate=1 and, for the config, MULTI_ROW/TEMPERATURE=1 (except
# fallback-r1, which also sets FORCE_FALLBACK=1 and keeps the sub-switches 0).
#
# Required test env names (must match Gemma4CertifiedHeadRealModelV2Tests):
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL           local Gemma 4 model directory
#   DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1           exclusive GPU lane assertion
#   DARKBLOOM_CERTIFIED_TOKENS=1                    seam on (default on)
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD=0|1             parent gate
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=0|1
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW=0|1   new v2 sub-switch
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE=0|1 new v2 sub-switch
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MODE=baseline|certified|fallback
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_CONFIG=<config name>
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_ROWS=1|2|4|8
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_TEMPERATURE=0|1
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MULTI_ROW=0|1
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_SEED=1729
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_STEPS=<int>
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_PROMPT_TOKENS=<int>
#
# The v2 test must load the model once, run `rows` concurrent decode requests through
# EngineV2 + CBv2DefaultSampler (one greedy run at temperature 0 with maxTokens=steps and
# one sampled run at temperature 0.7 with fixed per-row seeds derived from BENCH_SEED and
# maxTokens=min(steps, 64)) and print one `GEMMA4_CERTIFIED_HEAD_RECEIPT {json}` line
# with schema_version=2 and the per-row token arrays/per-run counters documented in
# docs/engine-v2/gemma4-certified-head.md.
#
# Usage:
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=/path/to/gemma-4-26b-8bit \
#     benchmarks/gemma4-certified-lm-head-v2.sh [--steps 128] [--prompt-tokens 64]
#       [--repeats 2] [--configs greedy-r1,greedy-r2,greedy-r3,greedy-r4,greedy-r8,temp-r1,temp-r3,temp-r4,fallback-r1]
#       [--out benchmarks/reports/gemma4-certified-lm-head-v2-<UTC>.md] [-- --extra swift args]
#   benchmarks/gemma4-certified-lm-head-v2.sh --dry-run
#   benchmarks/gemma4-certified-lm-head-v2.sh --report-self-test
#   benchmarks/gemma4-certified-lm-head-v2.sh --self-test
#
# Requires a release test build (`swift test -c release`) or, on hosts where
# `swift test --enable-xctest` cannot query xcrun, set `DARKBLOOM_XCTEST_BIN`
# and `DARKBLOOM_XCTEST_BUNDLE` to run the already-built release bundle through
# `xctest -XCTest <filter> <bundle>` directly (no rebuild). A code 65/66 test
# exit is reported with the cell log tail and stops the run.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPORT_PY=${GEMMA4_REPORT_PY:-$SCRIPT_DIR/gemma4_report_v2.py}
PARSER_TEST_PY=${GEMMA4_REPORT_TEST_PY:-$SCRIPT_DIR/test_gemma4_report_v2.py}
if [[ ! -f "$REPORT_PY" ]]; then
    echo "error: report parser not found: $REPORT_PY (set GEMMA4_REPORT_PY)" >&2
    exit 2
fi

DRY_RUN=0
SELF_TEST=0
REPORT_SELF_TEST=0
STEPS=128
PROMPT_TOKENS=64
REPEATS=1
OUT=""
ROOT=${DARKBLOOM_BENCH_REPO:-}
MODEL_DIR=${DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL:-}
FILTER="Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2"
CONFIGS_ARG="greedy-r1,greedy-r2,greedy-r3,greedy-r4,greedy-r8,temp-r1,temp-r3,temp-r4,fallback-r1"
ALLOW_BUSY=${DARKBLOOM_BENCH_ALLOW_BUSY:-0}
SEED=1729
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps)        STEPS="$2"; shift 2 ;;
        --prompt-tokens) PROMPT_TOKENS="$2"; shift 2 ;;
        --repeats)      REPEATS="$2"; shift 2 ;;
        --out)          OUT="$2"; shift 2 ;;
        --repo)         ROOT="$2"; shift 2 ;;
        --model)        MODEL_DIR="$2"; shift 2 ;;
        --configs)      CONFIGS_ARG="$2"; shift 2 ;;
        --filter)       FILTER="$2"; shift 2 ;;
        --seed)         SEED="$2"; shift 2 ;;
        --allow-busy)   ALLOW_BUSY=1; shift ;;
        --dry-run)      DRY_RUN=1; shift ;;
        --self-test)    SELF_TEST=1; shift ;;
        --report-self-test) REPORT_SELF_TEST=1; shift ;;
        --)             shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help)      sed -n '2,58p' "$0"; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; exit 2 ;;
    esac
done

if ! [[ "$STEPS" =~ ^[1-9][0-9]*$ && "$PROMPT_TOKENS" =~ ^[1-9][0-9]*$ && "$REPEATS" =~ ^[1-9][0-9]*$ && "$SEED" =~ ^[0-9]+$ ]]; then
    echo "error: --steps, --prompt-tokens and --repeats must be positive integers; --seed an integer" >&2
    exit 2
fi

if [[ "$REPORT_SELF_TEST" == 1 || "$SELF_TEST" == 1 ]]; then
    python3 "$PARSER_TEST_PY"
    echo "python report-parser self-test PASS" >&2
fi
if [[ "$REPORT_SELF_TEST" == 1 && "$SELF_TEST" != 1 ]]; then
    exit 0
fi

# ---- config table -----------------------------------------------------------
# spec: rows bench_temperature multi_row treatment_cell
config_spec() {
    case "$1" in
        greedy-r1)   echo "1 0 0 certified" ;;
        greedy-r2)   echo "2 0 1 certified" ;;
        greedy-r3)   echo "3 0 1 certified" ;;
        temp-r3)     echo "3 1 1 certified" ;;
        greedy-r4)   echo "4 0 1 certified" ;;
        greedy-r8)   echo "8 0 1 certified" ;;
        temp-r1)     echo "1 1 0 certified" ;;
        temp-r4)     echo "4 1 1 certified" ;;
        fallback-r1) echo "1 0 0 fallback" ;;
        *) return 1 ;;
    esac
}

IFS=',' read -r -a CONFIGS <<< "$CONFIGS_ARG"
for cfg in "${CONFIGS[@]}"; do
    if ! spec=$(config_spec "$cfg"); then
        echo "error: unknown config '$cfg' (allowed: greedy-r1 greedy-r2 greedy-r3 greedy-r4 greedy-r8 temp-r1 temp-r3 temp-r4 fallback-r1)" >&2
        exit 2
    fi
done

if [[ -z "$ROOT" ]]; then
    if [[ -f "$SCRIPT_DIR/../Package.swift" ]]; then
        ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
    else
        ROOT=$(pwd)
    fi
fi

# ---- host and build metadata ------------------------------------------------
TIMESTAMP=$(date -u +"%Y%m%dT%H%M%SZ")
CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "unknown")
GPU_CORES=$(system_profiler SPDisplaysDataType 2>/dev/null | awk '/Total Number of Cores/{print $NF; exit}' || echo "unknown")
RAM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1024 / 1024 / 1024 ))
MACOS=$(sw_vers -productName 2>/dev/null || echo macOS)
MACOS_VERSION=$(sw_vers -productVersion 2>/dev/null || echo "unknown")
MACOS_BUILD=$(sw_vers -buildVersion 2>/dev/null || echo "unknown")
SWIFT_VERSION=$(swift --version 2>/dev/null | head -1 || echo "unknown")
LOAD=$(uptime 2>/dev/null || echo "unknown")
GIT_REV=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")
GIT_BRANCH=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")
GIT_DIRTY=$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ' || echo "0")
BUSY_PROVIDER=$(pgrep -fl 'darkbloom|omlx' 2>/dev/null | head -5 || true)
PINS="none"
if [[ -n "${DARKBLOOM_BENCH_PINS_FILE:-}" && -f "${DARKBLOOM_BENCH_PINS_FILE}" ]]; then
    PINS=$(shasum -a 256 "$DARKBLOOM_BENCH_PINS_FILE" | awk '{print $1}')" (${DARKBLOOM_BENCH_PINS_FILE})"
elif [[ -n "${DARKBLOOM_BENCH_PINS:-}" ]]; then
    PINS=${DARKBLOOM_BENCH_PINS}
fi
METALLIB_SHA=${DARKBLOOM_METALLIB_SHA:-unknown}
if [[ "$METALLIB_SHA" == "unknown" && -d "$ROOT/.build" ]]; then
    METAL_FILE=$(find "$ROOT/.build" -name 'mlx.metallib' -type f 2>/dev/null | head -1 || true)
    if [[ -n "$METAL_FILE" ]]; then
        METALLIB_SHA=$(shasum -a 256 "$METAL_FILE" | awk '{print $1}')
    fi
fi

if [[ "$DRY_RUN" == 0 && "$SELF_TEST" == 0 ]]; then
    if [[ ! -f "$ROOT/Package.swift" ]]; then
        echo "error: --repo '$ROOT' does not look like the mlx-swift-lm package root (no Package.swift)" >&2
        exit 2
    fi
    if [[ -z "$MODEL_DIR" ]]; then
        echo "error: set DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL or --model to a local Gemma 4 model directory" >&2
        exit 2
    fi
    if [[ ! -d "$MODEL_DIR" ]]; then
        echo "error: model directory not found: $MODEL_DIR" >&2
        exit 2
    fi
fi
if [[ -n "$MODEL_DIR" && -d "$MODEL_DIR" ]]; then
    MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
fi
if [[ "$DRY_RUN" == 0 && "$SELF_TEST" == 0 ]]; then
    if [[ "$ALLOW_BUSY" != "1" && -n "$BUSY_PROVIDER" ]]; then
        echo "error: a darkbloom/omlx provider process is visible; refusing to measure GPU while it serves." >&2
        echo "       stop it (or run on an idle machine) before benchmarking, or pass --allow-busy" >&2
        echo "       (DARKBLOOM_BENCH_ALLOW_BUSY=1) and label the run as contended." >&2
        exit 2
    fi
    if [[ "$CHIP" != *M5* ]]; then
        echo "note: this host is '$CHIP' (not M5). Report will label it as such; do not cite these as M5 numbers." >&2
    fi
    if [[ -n "$BUSY_PROVIDER" ]]; then
        echo "warning: provider process resident and --allow-busy set; report will be labelled contended." >&2
    fi
fi

TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/gemma4-cert-head-bench-v2.XXXXXX")
trap 'rm -rf "$TMPDIR"' EXIT
if [[ -z "$OUT" ]]; then
    if [[ "$DRY_RUN" == 1 || "$SELF_TEST" == 1 ]]; then
        OUT="$TMPDIR/dry-run-report.md"
    else
        mkdir -p "$ROOT/benchmarks/reports"
        OUT="$ROOT/benchmarks/reports/gemma4-certified-lm-head-v2-${TIMESTAMP}.md"
    fi
else
    if [[ "$OUT" != /* ]]; then
        if [[ "$DRY_RUN" == 0 && "$SELF_TEST" == 0 ]]; then
            OUT="$ROOT/$OUT"
        else
            OUT="$(pwd)/$OUT"
        fi
    fi
fi
mkdir -p "$(dirname "$OUT")"

WEIGHTS_HASH="dry-run"
WEIGHTS_FILES="0"
if [[ "$DRY_RUN" == 0 && "$SELF_TEST" == 0 ]]; then
    echo "hashing model weights under $MODEL_DIR ..." >&2
    WEIGHTS_MANIFEST="$TMPDIR/weights.manifest"
    (
        cd "$MODEL_DIR"
        find . -maxdepth 1 -type f \( -name 'config.json' -o -name 'model.safetensors*' -o -name '*.index.json' \) -print0 \
            | sort -z | xargs -0 shasum -a 256
    ) > "$WEIGHTS_MANIFEST"
    if [[ ! -s "$WEIGHTS_MANIFEST" ]]; then
        echo "error: no config.json / model.safetensors* / *.index.json found under $MODEL_DIR" >&2
        exit 2
    fi
    WEIGHTS_HASH=$(shasum -a 256 "$WEIGHTS_MANIFEST" | awk '{print $1}')
    WEIGHTS_FILES=$(wc -l < "$WEIGHTS_MANIFEST" | tr -d ' ')
fi

# ---- cell environment -------------------------------------------------------
CELL_ENV=()
build_cell_env() {
    local cfg="$1" cell="$2"
    local spec rows temp multi treat
    spec=$(config_spec "$cfg")
    read -r rows temp multi treat <<< "$spec"
    local gate force mrenv tempenv
    if [[ "$cell" == "baseline" ]]; then
        gate=0; force=0; mrenv=0; tempenv=0
    elif [[ "$cell" == "fallback" ]]; then
        gate=1; force=1; mrenv=0; tempenv=0
    else
        gate=1; force=0; mrenv=$multi; tempenv=$temp
    fi
    CELL_ENV=(
        "DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE=0"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD=$gate"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=$force"
        "DARKBLOOM_CERTIFIED_TOKENS=1"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW=$mrenv"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE=$tempenv"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=${MODEL_DIR:-/dry-run/model}"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MODE=$cell"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_CONFIG=$cfg"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_ROWS=$rows"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_TEMPERATURE=$temp"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MULTI_ROW=$multi"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_SEED=$SEED"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_STEPS=$STEPS"
        "DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_PROMPT_TOKENS=$PROMPT_TOKENS"
        "DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1"
        "MLX_ENABLE_TF32=0"
    )
}

plan_record() {
    local cfg="$1" cell="$2" order="$3" rep="$4"
    python3 - "$TMPDIR/plan.jsonl" "$cfg" "$cell" "$order" "$rep" "${CELL_ENV[@]}" <<'PY'
import json, sys
out, cfg, cell, order, rep = sys.argv[1:6]
env = {}
for item in sys.argv[6:]:
    k, v = item.split("=", 1)
    env[k] = v
rec = {"config": cfg, "cell": cell, "order": int(order),
       "repetition": int(rep), "env": env}
with open(out, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, sort_keys=True) + "\n")
PY
}

SWIFT_BIN=${DARKBLOOM_SWIFT_BIN:-swift}
SWIFT_PREFIX=()
if [[ "${DARKBLOOM_BENCH_TASKPOLICY:-0}" == "1" ]] && command -v taskpolicy >/dev/null 2>&1; then
    SWIFT_PREFIX=(taskpolicy -b nice -n 19)
fi

RESULTS="$TMPDIR/results.jsonl"
: > "$RESULTS"
: > "$TMPDIR/plan.jsonl"

build_cell_cmd() {
    CELL_CMD=()
    if [[ -n "${DARKBLOOM_XCTEST_BIN:-}" || -n "${DARKBLOOM_XCTEST_BUNDLE:-}" ]]; then
        if [[ ! -x "${DARKBLOOM_XCTEST_BIN:-}" || ! -d "${DARKBLOOM_XCTEST_BUNDLE:-}" ]]; then
            echo "error: DARKBLOOM_XCTEST_BIN must be an executable and DARKBLOOM_XCTEST_BUNDLE a bundle directory" >&2
            exit 2
        fi
        CELL_CMD=(env "${CELL_ENV[@]}"
            "$DARKBLOOM_XCTEST_BIN" -XCTest "$FILTER" "$DARKBLOOM_XCTEST_BUNDLE")
    else
        CELL_CMD=(env "${CELL_ENV[@]}"
            "$SWIFT_BIN" test --package-path "$ROOT" -c release --build-system native --jobs 4 --disable-automatic-resolution
            --filter "$FILTER")
        if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
            CELL_CMD+=("${EXTRA_ARGS[@]}")
        fi
    fi
    if [[ ${#SWIFT_PREFIX[@]} -gt 0 ]]; then
        CELL_CMD=("${SWIFT_PREFIX[@]}" "${CELL_CMD[@]}")
    fi
}

run_real_cell() {
    local cfg="$1" cell="$2" order="$3" rep="$4"
    local log="$TMPDIR/${rep}-${order}-${cfg}-${cell}.log"
    echo "  [rep $rep order $order] $cfg/$cell" >&2
    build_cell_cmd
    if ! "${CELL_CMD[@]}" >"$log" 2>&1; then
        echo "error: cell $cfg/$cell failed; log follows:" >&2
        tail -80 "$log" >&2
        exit 1
    fi
    if ! grep -q '^GEMMA4_CERTIFIED_HEAD_RECEIPT ' "$log"; then
        echo "error: cell $cfg/$cell produced no receipt line; log follows:" >&2
        tail -80 "$log" >&2
        exit 1
    fi
    grep '^GEMMA4_CERTIFIED_HEAD_RECEIPT ' "$log" | tail -1 \
        | sed 's/^GEMMA4_CERTIFIED_HEAD_RECEIPT //' \
        | python3 -c "import json,sys; r=json.load(sys.stdin); r.update({'config':sys.argv[1],'cell':sys.argv[2],'label':sys.argv[1]+':'+sys.argv[2],'order':int(sys.argv[3]),'repetition':int(sys.argv[4])}); print(json.dumps(r, sort_keys=True))" \
            "$cfg" "$cell" "$order" "$rep" >> "$RESULTS"
}

self_test_real_cell_arrays() {
    local st_dir="$TMPDIR/real-cell-selftest"
    mkdir -p "$st_dir/bundle"
    local fake_xctest="$st_dir/fake-xctest"
    local fake_swift="$st_dir/fake-swift"
    printf '%s\n' '#!/bin/bash' "printf '%s\\n' 'GEMMA4_CERTIFIED_HEAD_RECEIPT {\"schema_version\":2,\"selftest\":true}'" > "$fake_xctest"
    printf '%s\n' '#!/bin/bash' "printf '%s\\n' 'GEMMA4_CERTIFIED_HEAD_RECEIPT {\"schema_version\":2,\"selftest\":true}'" > "$fake_swift"
    chmod +x "$fake_xctest" "$fake_swift"
    local TMPDIR="$st_dir"
    local RESULTS="$st_dir/results.jsonl"
    local SWIFT_PREFIX=()
    local EXTRA_ARGS=()
    local CELL_ENV=("DARKBLOOM_SELFTEST=1")
    local DARKBLOOM_XCTEST_BIN="$fake_xctest"
    local DARKBLOOM_XCTEST_BUNDLE="$st_dir/bundle"
    run_real_cell "selftest" "baseline" 1 1
    DARKBLOOM_XCTEST_BIN=""
    DARKBLOOM_XCTEST_BUNDLE=""
    local SWIFT_BIN="$fake_swift"
    local ROOT="$st_dir"
    run_real_cell "selftest" "baseline" 2 1
    if [[ "$(wc -l < "$RESULTS" | tr -d ' ')" != "2" ]]; then
        echo "error: self-test real-cell command builder did not record both paths" >&2
        exit 1
    fi
    echo "self-test: real-cell command builder empty-array paths PASS" >&2
}

for rep in $(seq 1 "$REPEATS"); do
    for cfg in "${CONFIGS[@]}"; do
        spec=$(config_spec "$cfg")
        read -r _rows _temp _multi treatment <<< "$spec"
        orders=(baseline "$treatment" "$treatment" baseline)
        order=1
        for cell in "${orders[@]}"; do
            build_cell_env "$cfg" "$cell"
            plan_record "$cfg" "$cell" "$order" "$rep"
            if [[ "$DRY_RUN" == 0 && "$SELF_TEST" == 0 ]]; then
                run_real_cell "$cfg" "$cell" "$order" "$rep"
            fi
            order=$((order + 1))
        done
    done
done

# ---- dry-run simulation -----------------------------------------------------
if [[ "$DRY_RUN" == 1 || "$SELF_TEST" == 1 ]]; then
    python3 - "$TMPDIR/plan.jsonl" "$RESULTS" <<'PY'
import json, sys

plan_path, results_path = sys.argv[1:3]
plan = [json.loads(line) for line in open(plan_path) if line.strip()]
assert plan, "empty plan"

def row_tokens(rows, kind, seed, length):
    out = []
    for r in range(rows):
        base = 1000 * (r + 1) + (0 if kind == "greedy" else 500)
        out.append([base + seed % 97 + i for i in range(length)])
    return out

def simulate(entry, bump=False):
    env = entry["env"]
    cell = entry["cell"]
    cfg = entry["config"]
    rows = int(env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_ROWS"])
    temp = int(env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_TEMPERATURE"])
    multi = int(env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MULTI_ROW"])
    seed = int(env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_SEED"])
    steps = int(env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_STEPS"])
    # Validate the env contract the shell built.
    assert env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MODE"] == cell
    assert env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD"] == ("0" if cell == "baseline" else "1")
    assert env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK"] == ("1" if cell == "fallback" else "0")
    if cell == "certified":
        assert env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW"] == str(multi)
        assert env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE"] == str(temp)
    else:
        assert env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW"] == "0"
        assert env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE"] == "0"
    sampled_steps = min(steps, 64)
    greedy = row_tokens(rows, "greedy", seed, steps)
    sampled = row_tokens(rows, "sampled", seed, sampled_steps)
    if bump and cell == "certified":
        sampled[0][-1] += 1
    r = {
        "schema_version": 2, "config": cfg, "cell": cell, "mode": cell,
        "order": entry["order"], "repetition": entry["repetition"],
        "label": f"{cfg}:{cell}", "rows": rows,
        "bench_temperature": bool(temp), "multi_row": bool(multi), "seed": seed,
        "prompt_tokens": int(env["DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_PROMPT_TOKENS"]),
        "steps": steps, "sampled_steps": sampled_steps,
        "gate_enabled": cell in ("certified", "fallback"),
        "force_fallback": cell == "fallback",
        "certified_support": cell in ("certified", "fallback"),
        "embedding_quantized": True,
        "embedding_bits": 8,
        "embedding_group_size": 64,
        "head_geometry_supported": True,
        "multi_row_enabled": cell == "certified" and bool(multi),
        "temperature_enabled": cell == "certified" and bool(temp),
        "greedy_rows_tokens": greedy, "sampled_rows_tokens": sampled,
        "greedy_token_count": sum(len(t) for t in greedy),
        "sampled_token_count": sum(len(t) for t in sampled),
        "greedy_decode_tps": 100.0 * rows, "sampled_decode_tps": 80.0 * rows,
        "greedy_per_row_decode_tps": 100.0, "sampled_per_row_decode_tps": 80.0,
        "greedy_decode_steps_per_second": 100.0 / max(steps - 1, 1),
        "sampled_decode_steps_per_second": 80.0 / max(steps - 1, 1),
        "greedy_certified_steps": 0, "greedy_certified_rows": 0,
        "sampled_certified_steps": 0, "sampled_certified_rows": 0,
        "greedy_offers": 0, "greedy_certified": 0, "greedy_fallbacks": 0,
        "sampled_offers": 0, "sampled_certified": 0, "sampled_fallbacks": 0,
        "certified_steps": 0, "certified_rows": 0,
        "offers": 0, "certified": 0, "fallbacks": 0,
        "head_builds": 0, "mlx_peak_memory_bytes": 20 << 30,
        "candidate_rows_last": 0, "candidate_rows_sum": 0,
    }
    if cell == "certified":
        gs = max(steps - 2, 1); gc = gs; gf = 0
        r.update({
            "greedy_certified_steps": gs, "greedy_certified_rows": gs * rows,
            "greedy_offers": gs, "greedy_certified": gc, "greedy_fallbacks": gf,
            "head_builds": 1, "candidate_rows_last": 500 * rows,
            "candidate_rows_sum": 500 * rows * gs,
        })
        if temp:
            ss = max(steps - 3, 1); sc = ss
            r.update({
                "sampled_certified_steps": ss, "sampled_certified_rows": ss * rows,
                "sampled_offers": ss, "sampled_certified": sc,
                "sampled_fallbacks": ss - sc,
            })
        else:
            r.update({"sampled_offers": steps - 2, "sampled_fallbacks": steps - 2})
        r["certified_steps"] = r["greedy_certified_steps"] + r["sampled_certified_steps"]
        r["certified_rows"] = r["greedy_certified_rows"] + r["sampled_certified_rows"]
        r["offers"] = r["greedy_offers"] + r["sampled_offers"]
        r["certified"] = r["greedy_certified"] + r["sampled_certified"]
        r["fallbacks"] = r["greedy_fallbacks"] + r["sampled_fallbacks"]
    elif cell == "fallback":
        r.update({
            "greedy_offers": steps - 2, "greedy_fallbacks": steps - 2,
            "sampled_offers": steps - 2, "sampled_fallbacks": steps - 2,
            "offers": 2 * (steps - 2), "fallbacks": 2 * (steps - 2),
        })
    return r

with open(results_path, "w", encoding="utf-8") as fh:
    for entry in plan:
        fh.write(json.dumps(simulate(entry), sort_keys=True) + "\n")
with open(results_path + ".mismatch", "w", encoding="utf-8") as fh:
    for entry in plan:
        fh.write(json.dumps(simulate(entry, bump=True), sort_keys=True) + "\n")
print(f"dry-run: simulated {len(plan)} cells")
PY
fi

# ---- metadata and report ----------------------------------------------------
python3 - "$TMPDIR/meta.json" \
    "$CHIP" "$GPU_CORES" "$RAM_GB" "$MACOS $MACOS_VERSION ($MACOS_BUILD)" \
    "$SWIFT_VERSION" "$GIT_REV" "$GIT_BRANCH" "$GIT_DIRTY" "$LOAD" \
    "$MODEL_DIR" "$WEIGHTS_HASH" "$WEIGHTS_FILES" "$STEPS" "$PROMPT_TOKENS" \
    "$TIMESTAMP" "$REPEATS" "$PINS" "$METALLIB_SHA" "$FILTER" \
    "$(( DRY_RUN || SELF_TEST ))" "$BUSY_PROVIDER" "$CONFIGS_ARG" <<'PY'
import json, sys
(args, chip, gpu_cores, ram_gb, os_version, swift_version, git_rev, git_branch,
 git_dirty, load, model_dir, weights_hash, weights_files, steps, prompt_tokens,
 timestamp, repeats, pins, metallib_sha, filt, dry_run, busy, configs) = sys.argv[1:]
meta = {
    "timestamp": timestamp, "chip": chip, "gpu_cores": gpu_cores, "ram_gb": ram_gb,
    "os_version": os_version, "swift_version": swift_version, "git_rev": git_rev,
    "git_branch": git_branch, "git_dirty": git_dirty, "load": load,
    "model_dir": model_dir or "(dry-run)", "weights_hash": weights_hash,
    "weights_files": weights_files, "steps": steps, "prompt_tokens": prompt_tokens,
    "repeats": int(repeats), "pins": pins, "metallib_sha": metallib_sha,
    "filter": filt, "dry_run": bool(int(dry_run)), "busy_provider": busy,
    "configs": [c for c in configs.split(",") if c],
}
with open(args, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2, sort_keys=True)
PY

if [[ "$DRY_RUN" == 1 || "$SELF_TEST" == 1 ]]; then
    # Valid simulated receipts must pass; a one-token mutation must fail.
    python3 "$REPORT_PY" --results "$RESULTS" --out "$OUT" --meta "$TMPDIR/meta.json" >/dev/null
    echo "dry-run: valid simulated matrix PASS" >&2
    if python3 "$REPORT_PY" --results "$RESULTS.mismatch" \
        --out "$TMPDIR/mismatch-report.md" --meta "$TMPDIR/meta.json" >/dev/null 2>"$TMPDIR/mismatch.err"; then
        echo "error: parser accepted a mismatched simulated matrix" >&2
        exit 1
    fi
    if ! grep -q 'token mismatch' "$TMPDIR/mismatch.err"; then
        echo "error: mismatch simulation failed without a token-mismatch diagnostic" >&2
        cat "$TMPDIR/mismatch.err" >&2
        exit 1
    fi
    echo "dry-run: one-token mutation correctly FAILED" >&2
    grep -E '^\*\*PASS\*\*|^> \*\*DRY RUN|^# ' "$OUT" >&2 || true
    if [[ "$SELF_TEST" == 1 ]]; then
        self_test_real_cell_arrays
        echo "SELF-TEST PASS" >&2
    else
        echo "DRY-RUN PASS (simulated receipts, not a measurement)" >&2
    fi
    exit 0
fi

if ! python3 "$REPORT_PY" --results "$RESULTS" --out "$OUT" --meta "$TMPDIR/meta.json"; then
    echo "error: report validation failed (see $OUT)" >&2
    exit 1
fi
echo "wrote $OUT" >&2
