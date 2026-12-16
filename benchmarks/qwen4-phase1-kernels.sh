#!/usr/bin/env bash
# Qwen4 kernel-roadmap Phase 1: targeted parity and synthetic benchmark runner.
#
# Covers:
#   P1.1 selector flag forwarding (T4-06-F1/F2) and compact paged-layer writes
#   P1.4 Flash-Next routed + shared MoE folds behind the default-off exact-1
#        switch DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS.
#
# Default is a dry run: it prints the exact commands and exits without touching
# the GPU, running Swift, or probing processes. Pass --run to execute on an
# assigned Mac after reading the custody rules below.
#
# Custody rules enforced with --run:
#   - pgrep -fl "darkbloom|omlx" must find nothing (no oMLX / provider running).
#   - --lane m5-ultra / m5-max / m5-any checks the chip; M5 numbers never come
#     from a non-M5 Mac. Use --lane any for a labelled exploratory run.
#   - HEAD is recorded (and must equal --pin when given); a dirty worktree is
#     refused unless --allow-dirty is passed.
#   - Every test command runs sequentially, one suite at a time, with
#     MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 under
#     `taskpolicy -b nice -n 19 ... --jobs 4 --disable-automatic-resolution`.
#   - This script only runs Swift test filters in this repository. It never
#     starts mlx-server, darkbloom, a provider, or oMLX, and sends no network or
#     provider traffic. No result is synthesized; logs hold raw test output.
#
# Usage:
#   benchmarks/qwen4-phase1-kernels.sh [options]
#
# Options:
#   --run                 Execute the printed commands (default: dry run)
#   --dry-run             Print the plan only (default)
#   --lane NAME           any | m5-ultra | m5-max | m5-any       (default: any)
#   --pin SHA             Require git HEAD == SHA before anything runs
#   --layers N            Synthetic layers, multiple of 4, >= 4   (default: 40)
#   --verify-prompt N     Synthetic verify prompt tokens          (default: 8192)
#   --verify-tokens N     Synthetic verify timed rounds           (default: 64)
#   --runs N              ABBA runs per cell, even, >= 2          (default: 2)
#   --stage NAME          all | parity | benches                  (default: all)
#   --output DIR          Log directory (default: benchmarks/reports/qwen4-phase1-<UTC>)
#   --allow-dirty         Permit a dirty worktree with --run (recorded in env log)
#   -h, --help            Show this help
#
# ABBA notes for M5 Ultra and M5 Max lanes:
#   - Run two (or more) runs per cell in A-B-B-A order on the same pinned HEAD,
#     logging the exact commands and raw output. Run one GPU job at a time.
#   - P1.1 arms: A = unset (parent, off), B = exact
#     DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1 (resolved selector flags forwarded
#     into verify and crossover/canonical columns). On M5 Ultra B forwards both
#     selector flags; on M5 Max B forwards decodeSelector only. Optionally
#     cross-check DARKBLOOM_QWEN4_QSA_SELECTOR_V2=0 (legacy narrow scoring/top-k
#     while the narrow decode selector stays on). Always compare token identity
#     from the parity suites.
#   - P1.4 arms: A = unset (parent, default off), B = exact
#     DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1. The SDK synthetic benches on this
#     base build A3B geometry, not Flash-Next; Flash-Next throughput must come
#     from a qualified-artifact real-model run on M5 hardware (handoff, not run
#     by this script). Never present estimates as measurements.
#   - Record chip, OS, HEAD, memory, model artifact hash (if any real-model
#     handoff run), and loads. Never claim M5 numbers from an M3 machine.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=dry
LANE=any
PIN=""
LAYERS=40
VERIFY_PROMPT=8192
VERIFY_TOKENS=64
RUNS=2
STAGE=all
ALLOW_DIRTY=0
OUTDIR=""
STAMP=$(date -u +%Y%m%dT%H%M%SZ)

usage() {
    sed -n '/^# Usage:/,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run) MODE=run; shift ;;
        --dry-run) MODE=dry; shift ;;
        --lane) shift; [[ $# -gt 0 ]] || die "--lane needs a value"; LANE=$1; shift ;;
        --pin) shift; [[ $# -gt 0 ]] || die "--pin needs a value"; PIN=$1; shift ;;
        --layers) shift; [[ $# -gt 0 ]] || die "--layers needs a value"; LAYERS=$1; shift ;;
        --verify-prompt)
            shift; [[ $# -gt 0 ]] || die "--verify-prompt needs a value"; VERIFY_PROMPT=$1; shift ;;
        --verify-tokens)
            shift; [[ $# -gt 0 ]] || die "--verify-tokens needs a value"; VERIFY_TOKENS=$1; shift ;;
        --runs) shift; [[ $# -gt 0 ]] || die "--runs needs a value"; RUNS=$1; shift ;;
        --stage) shift; [[ $# -gt 0 ]] || die "--stage needs a value"; STAGE=$1; shift ;;
        --output) shift; [[ $# -gt 0 ]] || die "--output needs a value"; OUTDIR=$1; shift ;;
        --allow-dirty) ALLOW_DIRTY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

case "$LANE" in
    any|m5-ultra|m5-max|m5-any) ;;
    *) die "--lane must be any, m5-ultra, m5-max or m5-any" ;;
esac
case "$STAGE" in
    all|parity|benches) ;;
    *) die "--stage must be all, parity or benches" ;;
esac
# M5 lanes own tensor units: opt the A3B NAX device tests in so the suite's
# skip guard does not abort the run before the Flash-Next parity arms. Other
# lanes leave the parent opt-out (NAX tests skip on non-NAX hardware; run_swift
# records skips instead of failing for non-M5 lanes).
NAX_ENV=()
case "$LANE" in
    m5-*) NAX_ENV=(DARKBLOOM_QWEN4_NAX_DEVICE_TESTS=1) ;;
esac
[[ "$LAYERS" =~ ^[0-9]+$ ]] && (( LAYERS >= 4 && LAYERS % 4 == 0 )) \
    || die "--layers must be a multiple of 4 and at least 4"
[[ "$VERIFY_PROMPT" =~ ^[0-9]+$ ]] && (( VERIFY_PROMPT > 0 )) \
    || die "--verify-prompt must be a positive integer"
[[ "$VERIFY_TOKENS" =~ ^[0-9]+$ ]] && (( VERIFY_TOKENS > 0 )) \
    || die "--verify-tokens must be a positive integer"
[[ "$RUNS" =~ ^[0-9]+$ ]] && (( RUNS >= 2 && RUNS % 2 == 0 )) \
    || die "--runs must be an even integer at least 2 (A-B-B-A order)"

cd "$REPO_ROOT"
[[ -f Package.swift ]] || die "not inside the mlx-swift-lm package root: $REPO_ROOT"

if [[ -z "$OUTDIR" ]]; then
    OUTDIR="$REPO_ROOT/benchmarks/reports/qwen4-phase1-${STAMP}"
elif [[ "$OUTDIR" != /* ]]; then
    OUTDIR="$REPO_ROOT/$OUTDIR"
fi

HEAD_SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)
BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
DIRTY_COUNT=$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')
CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)

if [[ -n "$PIN" && "$HEAD_SHA" != "$PIN" ]]; then
    die "HEAD $HEAD_SHA does not match --pin $PIN"
fi

lane_matches_chip() {
    case "$LANE" in
        any) return 0 ;;
        m5-ultra) [[ "$CHIP" == *"M5 Ultra"* ]] ;;
        m5-max) [[ "$CHIP" == *"M5 Max"* ]] ;;
        m5-any) [[ "$CHIP" == "Apple M5"* ]] ;;
    esac
}

quote_cmd() {
    local out="" arg piece
    for arg in "$@"; do
        if [[ -n "$out" ]]; then out+=" "; fi
        printf -v piece '%q' "$arg"
        out+="$piece"
    done
    printf '%s\n' "$out"
}

# Prints (dry) or runs (run) one Swift test filter with the pinned environment.
# Extra arguments are VAR=value assignments placed after the fixed pins.
run_swift() {
    local label="$1"
    local filter="$2"
    shift 2
    local -a envs=(
        MLX_ENABLE_TF32=0
        DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1
        "$@"
    )
    local -a cmd=(
        env "${envs[@]}"
        taskpolicy -b nice -n 19
        swift test --build-system native --jobs 4 --disable-automatic-resolution
        --filter "$filter"
    )
    echo
    echo "### ${label}"
    echo "# filter: ${filter}"
    quote_cmd "${cmd[@]}"
    if [[ "$MODE" != run ]]; then
        return 0
    fi
    local log="$OUTDIR/${label}.log"
    local cmdlog="$OUTDIR/${label}.cmd.txt"
    quote_cmd "${cmd[@]}" > "$cmdlog"
    "${cmd[@]}" 2>&1 | tee "$log"
    if ! grep -qE 'Test run with [1-9][0-9]* test|Executed [1-9][0-9]* test' "$log"; then
        die "${label}: filter executed zero tests (see ${log})"
    fi
    # Match XCTest's per-test skip line / summary and Swift Testing's skipped
    # test line, not arbitrary occurrences of the word in unusual log text.
    if grep -qE "^Test Case '.*' skipped \(|with [1-9][0-9]* tests? skipped|^[^A-Za-z0-9]*Test .+ skipped( |:|$)|skipped [1-9][0-9]* test" "$log"; then
        if [[ "$LANE" == m5-* ]]; then
            die "${label}: one or more tests skipped on an M5 lane (see ${log})"
        fi
        echo "# note: ${label}: tests skipped on lane ${LANE} (recorded for exploratory runs; see ${log})" >&2
    fi
    echo "# log: ${log}"
}

# A-B-B-A sequence; RUNS is the number of runs per cell (even).
run_abba() {
    local name="$1"
    local filter="$2"
    local base_raw="$3"
    local arm_a_raw="$4"
    local arm_b_raw="$5"
    local -a order=(A B B A)
    local -a env_args=()
    local i=0 arm idx raw combined
    for ((idx = 0; idx < RUNS / 2; idx++)); do
        for arm in "${order[@]}"; do
            i=$((i + 1))
            if [[ "$arm" == A ]]; then raw="$arm_a_raw"; else raw="$arm_b_raw"; fi
            combined="$base_raw $raw"
            env_args=()
            if [[ -n "$combined" ]]; then
                read -r -a env_args <<< "$combined"
            fi
            echo "# ABBA arm ${arm} (${i}): ${raw:-<defaults>}"
            if [[ ${#env_args[@]} -gt 0 ]]; then
                run_swift "${name}-${STAMP}-${i}${arm}" "$filter" \
                    ${env_args[@]+"${env_args[@]}"}
            else
                run_swift "${name}-${STAMP}-${i}${arm}" "$filter"
            fi
        done
    done
}

record_environment() {
    local mem_gb macos macos_build swiftv
    mem_gb=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
    macos=$(sw_vers -productVersion 2>/dev/null || echo unknown)
    macos_build=$(sw_vers -buildVersion 2>/dev/null || echo unknown)
    swiftv=$(swift --version 2>/dev/null | head -1 || echo unknown)
    {
        echo "timestamp_utc=${STAMP}"
        echo "repo_root=${REPO_ROOT}"
        echo "branch=${BRANCH}"
        echo "head=${HEAD_SHA}"
        echo "pin=${PIN:-<none>}"
        echo "dirty_file_count=${DIRTY_COUNT}"
        echo "chip=${CHIP}"
        echo "lane=${LANE}"
        echo "memory_gb=${mem_gb}"
        echo "macos=${macos} (${macos_build})"
        echo "swift=${swiftv}"
        echo "layers=${LAYERS} verify_prompt=${VERIFY_PROMPT} verify_tokens=${VERIFY_TOKENS} runs_per_cell=${RUNS}"
        echo "env_pins=MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1"
        echo "weights=synthetic (SDK synthetic benches read no checkpoint)"
        echo "provider_traffic=none (Swift test filters only; no mlx-server/darkbloom/oMLX)"
    }
}

echo "Qwen4 Phase 1 parity + synthetic bench plan"
echo "mode=${MODE} stage=${STAGE} lane=${LANE} chip=${CHIP}"
echo "repo=${REPO_ROOT}"
echo "head=${HEAD_SHA} branch=${BRANCH} dirty_files=${DIRTY_COUNT} pin=${PIN:-<none>}"
echo "layers=${LAYERS} verify_prompt=${VERIFY_PROMPT} verify_tokens=${VERIFY_TOKENS} runs_per_cell=${RUNS}"
echo "output=${OUTDIR}"
echo "# custody: pgrep -fl \"darkbloom|omlx\" must be empty before --run"
echo "# one suite at a time; taskpolicy -b nice -n 19; MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1"
echo "# no provider/oMLX traffic is started or sent"

if [[ "$MODE" == run ]]; then
    if ! lane_matches_chip; then
        die "--lane ${LANE} does not match chip '${CHIP}'; refusing to label or run this lane here"
    fi
    if [[ "$DIRTY_COUNT" -gt 0 && "$ALLOW_DIRTY" -ne 1 ]]; then
        die "worktree has ${DIRTY_COUNT} dirty file(s); commit or pass --allow-dirty (recorded in environment log)"
    fi
    if pgrep -fl "darkbloom|omlx" >/dev/null 2>&1; then
        echo "REFUSING TO RUN: darkbloom/omlx process detected:" >&2
        pgrep -fl "darkbloom|omlx" >&2 || true
        exit 3
    fi
    mkdir -p "$OUTDIR"
    record_environment | tee "$OUTDIR/environment.txt"
    echo "# raw logs: ${OUTDIR}"
else
    if ! lane_matches_chip; then
        echo "# note: --lane ${LANE} would refuse on this chip (${CHIP}) with --run"
    fi
    echo "# dry run: nothing executed, no logs written; pass --run to execute"
fi

if [[ "$STAGE" == all || "$STAGE" == parity ]]; then
    echo
    echo "## Parity suites (sequential, one filter at a time)"
    run_swift parity-selector-forwarding "Qwen4SelectorForwardingParityTests"
    run_swift parity-selector-forwarding-env "Qwen4SelectorForwardingParityTests" \
        DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1
    run_swift parity-selector-kernel "Qwen4ExpDecodeSelectorTests"
    run_swift parity-selector-crossover "Qwen4ExpQSACrossoverTests"
    run_swift parity-selector-qsa "Qwen4ExpQSATests"
    run_swift parity-prefill-mirror "Qwen4PrefillMirrorTests"
    run_swift parity-layer-submission "Qwen4LayerSubmissionTests"
    run_swift parity-prefill-layer-submit-tokens "Qwen4MultirowEngineTests.testPrefillLayerSubmitKeepsTokens"
    run_swift parity-moe-folds "Qwen4DecodeMoEGDNTests" \
        ${NAX_ENV[@]+"${NAX_ENV[@]}"}
    run_swift parity-moe-folds-flashnext "Qwen4FlashNextFoldParityTests"
    run_swift parity-moe-folds-flashnext-env "Qwen4FlashNextFoldParityTests" \
        DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1
fi

if [[ "$STAGE" == all || "$STAGE" == benches ]]; then
    echo
    echo "## P1.1 synthetic benches - A3B selector ABBA (A: parent/off, B: DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1)"
    echo "# On M5 Ultra B forwards both resolved selector flags; on M5 Max decodeSelector only."
    echo "# Optional cross-check arm: QSA_SELECTOR_V2=0 (legacy narrow scoring/top-k)."
    run_abba "bench-a3b-verify-selector" "Qwen4A3BSyntheticVerifyBench" \
        "DARKBLOOM_QWEN4_A3B_VERIFY_BENCH=${LAYERS} DARKBLOOM_QWEN4_A3B_VERIFY_DEPTHS=0,1,2,3,4,5,6 DARKBLOOM_QWEN4_A3B_VERIFY_TOKENS=${VERIFY_TOKENS} DARKBLOOM_QWEN4_A3B_VERIFY_PROMPT=${VERIFY_PROMPT}" \
        "" \
        "DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1"
    run_abba "bench-a3b-decode-selector" "Qwen4A3BSyntheticDecodeBench" \
        "DARKBLOOM_QWEN4_A3B_SYNTH_BENCH=${LAYERS}" \
        "" \
        "DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1"
    run_swift bench-a3b-verify-kernel "Qwen4A3BVerifyKernelBench" \
        DARKBLOOM_QWEN4_A3B_KERNEL_BENCH=1

    echo
    echo "## P1.4 Flash-Next folds - parity arms and handoff note"
    echo "# Bitwise parity is covered by parity-moe-folds-flashnext (default env) and"
    echo "# parity-moe-folds-flashnext-env (DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1);"
    echo "# run both with --stage all or --stage parity."
    echo "# SDK synthetic benches on this base build A3B geometry, not Flash-Next, so there is"
    echo "# no SDK Flash-Next ms/step bench in this script. Flash-Next throughput ABBA needs the"
    echo "# qualified artifact and M5 hardware through the provider harness (handoff only: never"
    echo "# run or send provider traffic from this script). Arms: A = unset (parent, off),"
    echo "# B = exact DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1, two runs per cell A-B-B-A."
fi

if [[ "$MODE" == run ]]; then
    echo
    echo "Raw logs written to ${OUTDIR}."
    echo "Record measured lines from the logs and hardware/HEAD pins from environment.txt."
else
    echo
    echo "Dry run complete. Pass --run on the assigned M5 Mac after checking the process guard."
fi
