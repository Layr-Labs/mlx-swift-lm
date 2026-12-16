#!/usr/bin/env bash
# gemma4-mtp-bench.sh
#
# Gemma 4 CBv2 MTP tuning benchmark path. BenchCBv2 does not install a Gemma 4
# assistant drafter (its campaign MTP path is Qwen35-only), so the decode
# matrix alone cannot exercise the MTP arms. This companion runs the synthetic
# Gemma 4 MTP engine benchmark in Tests/MLXLMTests/Gemma4MTPColumnsAsRowsTests
# (`mtpRectangularRoundTimingProbe`) once per arm in a fresh process, with the
# same env allowlist, one-GPU-job lock and M5/non-M5 labelling rules as
# gemma4-cb-tuning-matrix.sh. It is a lab/smoke path on the synthetic fixture,
# not production-model throughput; pass --allow-non-m5 for a labelled
# non-M5 run.
#
# Arms:
#   off              no T3-CB/O1-CB switches
#   columns_as_rows  DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1
#   parallel_argmax  DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1
#   mtp_row_widths   DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS=1 (standalone only; not in all)
#   all              qualified switches including columns_as_rows/parallel_argmax/
#                    idle_wake/hotpath/paged_scratch/batch_decode; omits MTP_ROW_WIDTHS
#
# Usage:
#   benchmarks/gemma4-mtp-bench.sh --repo . --allow-non-m5 --repeats 1 \
#       --arms off,columns_as_rows --out-dir out/mtp-off-on

set -euo pipefail

usage() {
    cat <<'USAGE'
usage: gemma4-mtp-bench.sh [options]

  --repo <dir>             mlx-swift-lm checkout (default script parent or $MLX_REPO)
  --out-dir <dir>          output directory (default ./gemma4-mtp-bench-<UTC>)
  --deployment lab|production  label recorded in pins (default lab)
  --arms <list>            comma list (default off,columns_as_rows,
                            parallel_argmax,all; mtp_row_widths is standalone
                            and requires --batches 1)
  --batches <list>         comma list 1..4, default 1,2,4
  --repeats <n>            repeats per arm/batch, default 3
  --steps <n>              generated tokens per stream, default 64
  --gpu-lock-dir <dir>     single-GPU-job lock (default /tmp/darkbloom-gpu-single-job.lock)
  --gpu-lock-owner <name>  owner string recorded in lock/pins
  --skip-build             require the built test bundle instead of building
  --allow-non-m5           allow a non-M5 host (labelled non-M5; not an M5 claim)
  --list-arms              print arm names and exit
  -h, --help

The process runs under env -i (PATH/HOME/TMPDIR) plus declared switches;
ambient DARKBLOOM_* or MLX_* variables are refused and recorded in pins.
USAGE
}

die() { echo "error: $*" >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${MLX_REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
OUT_DIR=""
DEPLOYMENT="lab"
ARMS_RAW="off,columns_as_rows,parallel_argmax,all"
BATCHES="1,2,4"
REPEATS=3
STEPS=64
GPU_LOCK_DIR="/tmp/darkbloom-gpu-single-job.lock"
GPU_LOCK_OWNER="gemma4-mtp-bench/$(hostname 2>/dev/null || echo host)/pid$$"
ALLOW_NON_M5=0
SKIP_BUILD=0
LIST_ARMS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) [[ $# -ge 2 ]] || die "missing value for $1"; REPO_ROOT="$2"; shift 2 ;;
        --out-dir) [[ $# -ge 2 ]] || die "missing value for $1"; OUT_DIR="$2"; shift 2 ;;
        --deployment) [[ $# -ge 2 ]] || die "missing value for $1"; DEPLOYMENT="$2"; shift 2 ;;
        --arms) [[ $# -ge 2 ]] || die "missing value for $1"; ARMS_RAW="$2"; shift 2 ;;
        --batches) [[ $# -ge 2 ]] || die "missing value for $1"; BATCHES="$2"; shift 2 ;;
        --repeats) [[ $# -ge 2 ]] || die "missing value for $1"; REPEATS="$2"; shift 2 ;;
        --steps) [[ $# -ge 2 ]] || die "missing value for $1"; STEPS="$2"; shift 2 ;;
        --gpu-lock-dir) [[ $# -ge 2 ]] || die "missing value for $1"; GPU_LOCK_DIR="$2"; shift 2 ;;
        --gpu-lock-owner) [[ $# -ge 2 ]] || die "missing value for $1"; GPU_LOCK_OWNER="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --allow-non-m5) ALLOW_NON_M5=1; shift ;;
        --list-arms) LIST_ARMS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ "$LIST_ARMS" -eq 1 ]]; then
    echo "off columns_as_rows parallel_argmax mtp_row_widths all"
    exit 0
fi

case "$DEPLOYMENT" in lab|production) ;; *) die "--deployment must be lab or production" ;; esac
[[ -f "$REPO_ROOT/Package.swift" ]] || die "not an mlx-swift-lm checkout: $REPO_ROOT"
is_positive_int() { [[ "$1" =~ ^[0-9]+$ ]] && (( 10#$1 >= 1 )); }
is_positive_int "$REPEATS" || die "--repeats must be a positive integer"
is_positive_int "$STEPS" || die "--steps must be a positive integer"

valid_arm() {
    case "$1" in
        off|columns_as_rows|parallel_argmax|mtp_row_widths|all) return 0 ;;
        *) return 1 ;;
    esac
}
IFS=',' read -r -a ARMS <<< "$ARMS_RAW"
[[ ${#ARMS[@]} -gt 0 ]] || die "--arms must list at least one arm"
for arm in "${ARMS[@]}"; do
    valid_arm "$arm" || die "unknown arm '$arm' (see --list-arms)"
done
IFS=',' read -r -a BATCH_ARRAY <<< "$BATCHES"
for batch in "${BATCH_ARRAY[@]}"; do
    is_positive_int "$batch" || die "invalid batch size '$batch'"
    (( 10#$batch >= 1 && 10#$batch <= 4 )) || die "batch size must be 1..4"
done
if [[ " ${ARMS[*]} " == *" mtp_row_widths "* ]]; then
    for batch in "${BATCH_ARRAY[@]}"; do
        if (( 10#$batch > 1 )); then
            die "mtp_row_widths is unqualified at batch>1 (docs/qwen4-kill-switches.md); pass --batches 1 or remove the arm"
        fi
    done
fi

AMBIENT_SWITCH_KEYS=()
while IFS='=' read -r env_key _; do
    case "$env_key" in
        DARKBLOOM_*|MLX_*)
            case "$env_key" in
                MLX_ENABLE_TF32|MLX_REPO) ;;
                *) AMBIENT_SWITCH_KEYS+=("$env_key") ;;
            esac
            ;;
    esac
done < <(env)
if [[ ${#AMBIENT_SWITCH_KEYS[@]} -gt 0 ]]; then
    die "ambient switch variables are refused (unset them): ${AMBIENT_SWITCH_KEYS[*]}"
fi

CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
IS_M5=0
case "$CHIP" in *M5*) IS_M5=1 ;; esac
if [[ "$IS_M5" -ne 1 && "$ALLOW_NON_M5" -ne 1 ]]; then
    die "this path targets M5 qualification (found: $CHIP); pass --allow-non-m5 for a labelled non-M5 run"
fi
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="./gemma4-mtp-bench-$(date -u +%Y%m%dT%H%M%SZ)"
fi
mkdir -p "$OUT_DIR"

if ! mkdir "$GPU_LOCK_DIR" 2>/dev/null; then
    echo "error: GPU job lock already held: $GPU_LOCK_DIR" >&2
    exit 5
fi
LOCK_HELD=1
{
    echo "pid=$$"
    echo "host=$(hostname)"
    echo "owner=$GPU_LOCK_OWNER"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "out_dir=$OUT_DIR"
} > "$GPU_LOCK_DIR/owner"
cleanup() {
    if [[ "${LOCK_HELD:-0}" -eq 1 && -d "$GPU_LOCK_DIR" && -f "$GPU_LOCK_DIR/owner" ]]; then
        if grep -q "^pid=$$$" "$GPU_LOCK_DIR/owner"; then
            rm -f "$GPU_LOCK_DIR/owner"
            rmdir "$GPU_LOCK_DIR" 2>/dev/null || true
        fi
    fi
}
trap cleanup EXIT INT TERM

SWIFT_BIN="$(command -v swift)"
BIN_PATH="$(cd "$REPO_ROOT" && /usr/bin/swift build --build-system native --show-bin-path 2>/dev/null | tail -1)"
if [[ "$SKIP_BUILD" -ne 1 ]]; then
    (cd "$REPO_ROOT" && nice -n 19 /usr/bin/swift build --build-system native --build-tests \
        --jobs 4 --disable-automatic-resolution --skip-update >&2)
fi
[[ -d "$BIN_PATH/mlx-swift-lmPackageTests.xctest" ]] || die "test bundle missing; run without --skip-build"

GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
GIT_STATUS_SHA="$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null | shasum -a 256 | awk '{print $1}')"
PINS_FILE="$OUT_DIR/pins.txt"
{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "deployment=$DEPLOYMENT"
    echo "is_m5=$IS_M5"
    echo "chip=$CHIP"
    echo "host=$(hostname)"
    echo "repo=$REPO_ROOT"
    echo "git_head=$GIT_HEAD"
    echo "git_branch=$GIT_BRANCH"
    echo "git_status_sha256=$GIT_STATUS_SHA"
    echo "env_cleared=1"
    echo "env_allowlist=PATH,HOME,TMPDIR"
    echo "ambient_switch_keys=none"
    echo "arms=$ARMS_RAW batches=$BATCHES repeats=$REPEATS steps=$STEPS"
    echo "workload=synthetic-gemma4-mtp-engine (not production model throughput)"
} > "$PINS_FILE"
cat "$PINS_FILE"

arm_env() {
    local arm="$1"
    ARM_ENV=()
    case "$arm" in
        off) ;;
        columns_as_rows) ARM_ENV+=("DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1") ;;
        parallel_argmax) ARM_ENV+=("DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1") ;;
        mtp_row_widths) ARM_ENV+=("DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS=1") ;;
        all)
            ARM_ENV+=("DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE=1")
            ARM_ENV+=("DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1")
            ARM_ENV+=("DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1")
            ARM_ENV+=("DARKBLOOM_GEMMA4_IDLE_WAKE=1")
            ARM_ENV+=("DARKBLOOM_GEMMA4_IDLE_WAKE_LONG_BACKOFF=1")
            ARM_ENV+=("DARKBLOOM_GEMMA4_IDLE_WAKE_COALESCE=1")
            ARM_ENV+=("DARKBLOOM_CBV2_STEP_HOTPATH=1")
            ARM_ENV+=("DARKBLOOM_CBV2_PAGED_SCRATCH_REUSE=1")
            ;;
    esac
}

{
    for arm in "${ARMS[@]}"; do
        arm_env "$arm"
        printf 'arm_env[%s]=%s\n' "$arm" "${ARM_ENV[*]:-none}"
    done
} >> "$PINS_FILE"

SUMMARY="$OUT_DIR/summary.tsv"
printf 'deployment\tarm\tbatch\trepeat\tline\n' > "$SUMMARY"
for repeat in $(seq 1 "$REPEATS"); do
    for arm in "${ARMS[@]}"; do
        for batch in "${BATCH_ARRAY[@]}"; do
            arm_env "$arm"
            run_dir="$OUT_DIR/arms/$arm/repeat-$repeat"
            mkdir -p "$run_dir"
            out_file="$run_dir/batch-$batch.txt"
            log_file="$run_dir/batch-$batch.log"
            env_file="$run_dir/batch-$batch.env"
            rm -f "$out_file"
            {
                echo "MLX_ENABLE_TF32=0"
                echo "DARKBLOOM_RUN_MTP_BENCH=1"
                echo "DARKBLOOM_MTP_BENCH_ARM=$arm"
                echo "DARKBLOOM_MTP_BENCH_BATCH=$batch"
                echo "DARKBLOOM_MTP_BENCH_STEPS=$STEPS"
                echo "DARKBLOOM_MTP_BENCH_OUT=$out_file"
                printf '%s\n' "${ARM_ENV[@]:-}"
            } > "$env_file"
            echo "== running arm=$arm batch=$batch repeat=$repeat/$REPEATS =="
            if ! env -i PATH="$PATH" HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" \
                MLX_ENABLE_TF32=0 DARKBLOOM_RUN_MTP_BENCH=1 \
                DARKBLOOM_MTP_BENCH_ARM="$arm" DARKBLOOM_MTP_BENCH_BATCH="$batch" \
                DARKBLOOM_MTP_BENCH_STEPS="$STEPS" DARKBLOOM_MTP_BENCH_OUT="$out_file" \
                ${ARM_ENV[@]+"${ARM_ENV[@]}"} \
                "$SWIFT_BIN" test --package-path "$REPO_ROOT" --build-system native \
                --skip-build --jobs 4 --disable-automatic-resolution \
                --filter mtpRectangularRoundTimingProbe >"$log_file" 2>&1; then
                tail -30 "$log_file" >&2 || true
                die "MTP benchmark failed (arm=$arm batch=$batch repeat=$repeat); see $log_file"
            fi
            [[ -s "$out_file" ]] || {
                tail -30 "$log_file" >&2 || true
                die "MTP benchmark wrote no line (arm=$arm batch=$batch repeat=$repeat)"
            }
            line="$(tr '\n' ' ' < "$out_file")"
            printf '%s\t%s\t%s\t%s\t%s\n' "$DEPLOYMENT" "$arm" "$batch" "$repeat" "$line" >> "$SUMMARY"
            echo "$line"
        done
    done
done
echo "summary: $SUMMARY"
echo "pins:    $PINS_FILE"
