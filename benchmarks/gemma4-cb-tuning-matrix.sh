#!/usr/bin/env bash
# gemma4-cb-tuning-matrix.sh
#
# M5 lab/production reproducible matrix for Gemma 4 CBv2 decode scaling. It
# extends scripts/bench-gemma4-concurrent.sh across B=1..8, all opt-in switches
# in separate processes (the SDK reads each switch once per process), and
# repeated, order-balanced runs. Prints rows (B), total tokens and tokens/s.
#
# Usage:
#   benchmarks/gemma4-cb-tuning-matrix.sh --model /path/to/gemma4 \
#       --deployment lab --repeats 3 --out-dir out/matrix-lab
#
# Rules enforced by this harness:
#   - one GPU job per Mac: an atomic lock directory plus refusal while
#     BenchCBv2/swift-test or darkbloom/omlx is running on this host;
#   - pins and hashes: git HEAD/dirty diff, Package.swift/Package.resolved
#     pins (or the mlx-swift checkout pin), BenchCBv2 build stamp + binary
#     sha256, and a SHA-256 model tree manifest (full content by default,
#     metadata-only with --hash-mode metadata, always labelled);
#   - deployment class: --deployment lab (default) or --deployment production
#     is written into every manifest and summary; non-M5 hosts are refused
#     unless --allow-non-m5, and any such run is labelled non-M5;
#   - no numbers are invented: every row is parsed and validated from the
#     actual BenchCBv2 report; missing cells or failed streams fail the run.
#
# Arms (each runs in its own process; --arms takes a comma list):
#   off             no T3-CB switches
#   batch_decode    DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE=1
#   parallel_argmax DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1
#   idle_wake       DARKBLOOM_GEMMA4_IDLE_WAKE=1
#   idle_wake_ext   idle wake + LONG_BACKOFF=1 + COALESCE=1
#   hotpath         DARKBLOOM_CBV2_STEP_HOTPATH=1
#   paged_scratch   DARKBLOOM_CBV2_PAGED_SCRATCH_REUSE=1
#   mtp_row_widths  DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS=1 (accepted; needs an MTP
#                   drafter: use benchmarks/gemma4-mtp-bench.sh, not this matrix;
#                   omitted from `all` until M5-qualified)
#   mtp_columns_as_rows  DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1 (needs an MTP
#                   drafter; also available in benchmarks/gemma4-mtp-bench.sh)
#   all             every qualified T3-CB/O1-CB switch = 1 (omits MTP_ROW_WIDTHS)
# Default arms: off,batch_decode,parallel_argmax,idle_wake,hotpath,paged_scratch,all.
# This matrix runs BenchCBv2 decode workloads (no Gemma MTP drafter installed);
# MTP arms are refused here and the companion MTP path is
# benchmarks/gemma4-mtp-bench.sh. The process environment is launched with
# env -i (PATH/HOME/TMPDIR only) plus the declared per-arm switches; ambient
# DARKBLOOM_* or MLX_* variables are refused and recorded in pins.
#
# Needs a local Gemma 4 checkpoint and python3; not run in CI.

set -euo pipefail

usage() {
    cat <<'USAGE'
usage: gemma4-cb-tuning-matrix.sh --model <local-gemma4-dir> [options]

  --model <dir>             local Gemma 4 text checkpoint (or GEMMA4_MODEL)
  --out-dir <dir>           output directory (default ./gemma4-cb-tuning-<UTC>)
  --deployment lab|production  deployment class recorded in manifests (default lab)
  --label <tag>             optional label prefix for BenchCBv2 --label
  --arms <list>             comma list of arms (default off,batch_decode,
                            parallel_argmax,idle_wake,hotpath,paged_scratch,all)
  --batches <list>          comma list, default 1,2,3,4,5,6,7,8
  --engines <list>          comma list, default v2,v2-paged
  --repeats <n>             repeats per arm, default 3 (even repeats reverse arm order)
  --steps <n>               generated tokens per stream, default 128
  --prompt-length <n>       synthetic prompt tokens per stream, default 500
  --kv-gb <n>               KV capacity GiB, default 16
  --prefill-chunk <n>       prefill chunk, default 512
  --extra-env KEY=VALUE     extra env applied to every arm (repeatable; alias --env)
  --hash-mode full|metadata model hash mode (default full; metadata labels sizes)
  --gpu-lock-dir <dir>      single-GPU-job lock (default /tmp/darkbloom-gpu-single-job.lock)
  --gpu-lock-owner <name>   owner string recorded in lock/manifests
  --skip-build              fail if BenchCBv2 is missing instead of building
  --repo <dir>              mlx-swift-lm checkout (default script parent or $MLX_REPO)
  --bench-bin <path>        prebuilt BenchCBv2 executable
  --allow-contended         override the darkbloom/omlx and other-job preflight
  --allow-non-m5            allow a non-M5 host (recorded as non-M5; not an M5 claim)
  --list-arms               print arm names and exit
  -h, --help

Environment:
  MLX_ENABLE_TF32           default 0; set 1 explicitly for serving posture.
  GEMMA4_MODEL              alternative to --model.
  MLX_REPO                  alternative to --repo.
  Full process environment is never copied into outputs; only the switches
  listed in the manifests are recorded. The benchmark process runs with
  env -i (PATH/HOME/TMPDIR) plus declared switches; ambient DARKBLOOM_* or
  MLX_* variables are refused. MTP arms require benchmarks/gemma4-mtp-bench.sh.
USAGE
}

die() { echo "error: $*" >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${MLX_REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODEL="${GEMMA4_MODEL:-}"
OUT_DIR=""
DEPLOYMENT="lab"
LABEL=""
ARMS_RAW="off,batch_decode,parallel_argmax,idle_wake,hotpath,paged_scratch,all"
BATCHES="1,2,3,4,5,6,7,8"
ENGINES="v2,v2-paged"
REPEATS=3
STEPS=128
PROMPT_LENGTH=500
KV_GB=16
PREFILL_CHUNK=512
HASH_MODE="full"
GPU_LOCK_DIR="/tmp/darkbloom-gpu-single-job.lock"
GPU_LOCK_OWNER="gemma4-cb-matrix/$(hostname 2>/dev/null || echo host)/pid$$"
ALLOW_CONTENDED=0
ALLOW_NON_M5=0
SKIP_BUILD=0
BENCH_BIN="${BENCH_BIN:-}"
EXTRA_ENV=()
LIST_ARMS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) [[ $# -ge 2 ]] || die "missing value for $1"; MODEL="$2"; shift 2 ;;
        --out-dir) [[ $# -ge 2 ]] || die "missing value for $1"; OUT_DIR="$2"; shift 2 ;;
        --deployment) [[ $# -ge 2 ]] || die "missing value for $1"; DEPLOYMENT="$2"; shift 2 ;;
        --label) [[ $# -ge 2 ]] || die "missing value for $1"; LABEL="$2"; shift 2 ;;
        --arms) [[ $# -ge 2 ]] || die "missing value for $1"; ARMS_RAW="$2"; shift 2 ;;
        --batches) [[ $# -ge 2 ]] || die "missing value for $1"; BATCHES="$2"; shift 2 ;;
        --engines) [[ $# -ge 2 ]] || die "missing value for $1"; ENGINES="$2"; shift 2 ;;
        --repeats) [[ $# -ge 2 ]] || die "missing value for $1"; REPEATS="$2"; shift 2 ;;
        --steps) [[ $# -ge 2 ]] || die "missing value for $1"; STEPS="$2"; shift 2 ;;
        --prompt-length) [[ $# -ge 2 ]] || die "missing value for $1"; PROMPT_LENGTH="$2"; shift 2 ;;
        --kv-gb) [[ $# -ge 2 ]] || die "missing value for $1"; KV_GB="$2"; shift 2 ;;
        --prefill-chunk) [[ $# -ge 2 ]] || die "missing value for $1"; PREFILL_CHUNK="$2"; shift 2 ;;
        --extra-env|--env)
            [[ $# -ge 2 ]] || die "missing value for $1"
            [[ "$2" == *=* ]] || die "$1 expects KEY=VALUE, got '$2'"
            [[ "$2" != =* ]] || die "$1 requires a non-empty key"
            EXTRA_ENV+=("$2"); shift 2 ;;
        --hash-mode) [[ $# -ge 2 ]] || die "missing value for $1"; HASH_MODE="$2"; shift 2 ;;
        --gpu-lock-dir) [[ $# -ge 2 ]] || die "missing value for $1"; GPU_LOCK_DIR="$2"; shift 2 ;;
        --gpu-lock-owner) [[ $# -ge 2 ]] || die "missing value for $1"; GPU_LOCK_OWNER="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --repo) [[ $# -ge 2 ]] || die "missing value for $1"; REPO_ROOT="$2"; shift 2 ;;
        --bench-bin) [[ $# -ge 2 ]] || die "missing value for $1"; BENCH_BIN="$2"; shift 2 ;;
        --allow-contended) ALLOW_CONTENDED=1; shift ;;
        --allow-non-m5) ALLOW_NON_M5=1; shift ;;
        --list-arms) LIST_ARMS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ "$LIST_ARMS" -eq 1 ]]; then
    echo "off batch_decode parallel_argmax idle_wake idle_wake_ext hotpath paged_scratch all"
    exit 0
fi

case "$DEPLOYMENT" in lab|production) ;; *) die "--deployment must be lab or production, got '$DEPLOYMENT'" ;; esac
case "$HASH_MODE" in full|metadata) ;; *) die "--hash-mode must be full or metadata, got '$HASH_MODE'" ;; esac
[[ -n "$MODEL" ]] || die "--model or GEMMA4_MODEL is required"
[[ -d "$MODEL" ]] || die "model directory does not exist: $MODEL"
[[ -f "$REPO_ROOT/Package.swift" ]] || die "not an mlx-swift-lm checkout: $REPO_ROOT"
[[ -n "$ENGINES" ]] || die "--engines must not be empty"

is_positive_int() {
    [[ "$1" =~ ^[0-9]+$ ]] && (( 10#$1 >= 1 ))
}
is_positive_int "$REPEATS" || die "--repeats must be a positive integer"
is_positive_int "$STEPS" || die "--steps must be a positive integer"
is_positive_int "$PROMPT_LENGTH" || die "--prompt-length must be a positive integer"
is_positive_int "$PREFILL_CHUNK" || die "--prefill-chunk must be a positive integer"
[[ "$KV_GB" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--kv-gb must be a positive number"

valid_arm() {
    case "$1" in
        off|batch_decode|parallel_argmax|idle_wake|idle_wake_ext|hotpath|paged_scratch|mtp_row_widths|mtp_columns_as_rows|all)
            return 0 ;;
        *) return 1 ;;
    esac
}
IFS=',' read -r -a ARMS <<< "$ARMS_RAW"
[[ ${#ARMS[@]} -gt 0 ]] || die "--arms must list at least one arm"
for arm in "${ARMS[@]}"; do
    valid_arm "$arm" || die "unknown arm '$arm' (see --list-arms)"
    case "$arm" in
        mtp_row_widths|mtp_columns_as_rows)
            die "arm '$arm' needs a Gemma 4 MTP drafter; use benchmarks/gemma4-mtp-bench.sh (this matrix runs BenchCBv2 without an MTP drafter)" ;;
    esac
done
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
    die "ambient switch variables are refused (pass deliberate ones with --extra-env or unset them): ${AMBIENT_SWITCH_KEYS[*]}"
fi
IFS=',' read -r -a BATCH_ARRAY <<< "$BATCHES"
[[ ${#BATCH_ARRAY[@]} -gt 0 ]] || die "--batches must list at least one batch size"
for batch in "${BATCH_ARRAY[@]}"; do
    is_positive_int "$batch" || die "invalid batch size '$batch'"
done

CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
IS_M5=0
case "$CHIP" in *M5*) IS_M5=1 ;; esac
if [[ "$IS_M5" -ne 1 && "$ALLOW_NON_M5" -ne 1 ]]; then
    die "this matrix is for M5 qualification (found: $CHIP); pass --allow-non-m5 for a labelled non-M5 sanity run"
fi
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="./gemma4-cb-tuning-$(date -u +%Y%m%dT%H%M%SZ)"
fi

# One GPU job per Mac: atomic lock directory, removed only by its owner.
if ! mkdir "$GPU_LOCK_DIR" 2>/dev/null; then
    echo "error: GPU job lock already held: $GPU_LOCK_DIR" >&2
    if [[ -f "$GPU_LOCK_DIR/owner" ]]; then sed 's/^/  /' "$GPU_LOCK_DIR/owner" >&2; fi
    echo "error: wait for that job or remove a stale lock after confirming no GPU job runs" >&2
    exit 5
fi
LOCK_HELD=1
{
    echo "pid=$$"
    echo "host=$(hostname)"
    echo "owner=$GPU_LOCK_OWNER"
    echo "deployment=$DEPLOYMENT"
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

filter_self() {
    grep -v -E "^($$|$PPID) " || true
}
if [[ "$ALLOW_CONTENDED" -ne 1 ]]; then
    if command -v pgrep >/dev/null 2>&1; then
        LIVE="$(pgrep -fl 'darkbloom|omlx|oMLX' 2>/dev/null || true)"
        LIVE="$(printf '%s\n' "$LIVE" | filter_self)"
        if [[ -n "$LIVE" ]]; then
            echo "error: darkbloom/omlx is running on this host; refusing to benchmark" >&2
            printf '%s\n' "$LIVE" >&2
            exit 3
        fi
        BUSY="$(pgrep -x BenchCBv2 2>/dev/null || true)"
        if [[ -n "$BUSY" ]]; then
            echo "error: another BenchCBv2 is running (pids: $BUSY); one GPU job per Mac" >&2
            exit 5
        fi
        TESTS="$(pgrep -fl 'swift-test' 2>/dev/null || true)"
        TESTS="$(printf '%s\n' "$TESTS" | filter_self)"
        if [[ -n "$TESTS" ]]; then
            echo "error: a swift-test suite is running; refusing a concurrent GPU job" >&2
            printf '%s\n' "$TESTS" >&2
            exit 5
        fi
    fi
fi

if [[ -z "$BENCH_BIN" ]]; then
    BIN_DIR="$(cd "$REPO_ROOT" && swift build -c release --build-system native --show-bin-path)"
    BENCH_BIN="$BIN_DIR/BenchCBv2"
fi
if [[ ! -x "$BENCH_BIN" ]]; then
    if [[ "$SKIP_BUILD" -eq 1 ]]; then
        echo "error: BenchCBv2 not found at $BENCH_BIN (--skip-build)" >&2
        exit 4
    fi
    echo "== building BenchCBv2 (release) =="
    BUILD=(swift build --build-system native -c release --product BenchCBv2 --jobs 4 --disable-automatic-resolution)
    if command -v taskpolicy >/dev/null 2>&1; then
        (cd "$REPO_ROOT" && taskpolicy -b nice -n 19 "${BUILD[@]}")
    else
        (cd "$REPO_ROOT" && "${BUILD[@]}")
    fi
    BIN_DIR="$(cd "$REPO_ROOT" && swift build -c release --build-system native --show-bin-path)"
    BENCH_BIN="$BIN_DIR/BenchCBv2"
fi
[[ -x "$BENCH_BIN" ]] || { echo "error: BenchCBv2 is not executable: $BENCH_BIN" >&2; exit 4; }

mkdir -p "$OUT_DIR"
PINS_FILE="$OUT_DIR/pins.txt"
MANIFEST="$OUT_DIR/env.txt"
MODEL_HASH_FILE="$OUT_DIR/model.sha256"
GLOBAL_TSV="$OUT_DIR/summary_all_runs.tsv"
parse_py="$OUT_DIR/_parse_report.py"
summary_py="$OUT_DIR/_aggregate_matrix.py"

# Model tree hash: full content by default; metadata mode is explicitly labelled.
MODEL_HASH_LINE="$(python3 - "$MODEL" "$HASH_MODE" "$MODEL_HASH_FILE" <<'PY'
import hashlib
import os
import sys

model, mode, manifest = sys.argv[1:4]
rows = []
count = 0
total = 0
for root, dirs, files in os.walk(model):
    dirs[:] = sorted(d for d in dirs if d != ".git")
    for name in sorted(files):
        path = os.path.join(root, name)
        rel = os.path.relpath(path, model)
        if os.path.islink(path):
            rows.append("symlink %s  %s" % (os.readlink(path), rel))
            continue
        if not os.path.isfile(path):
            continue
        size = os.path.getsize(path)
        count += 1
        total += size
        lower = rel.lower()
        full = (
            mode == "full"
            or size <= 16 * 1024 * 1024
            or any(tok in lower for tok in ("config.json", "tokenizer", "chat_template", "vocab"))
        )
        if full:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            rows.append("%s  %s" % (h.hexdigest(), rel))
        else:
            rows.append("size=%d  %s" % (size, rel))
data = ("\n".join(rows) + "\n").encode()
with open(manifest, "wb") as f:
    f.write(data)
print("%s %d %d" % (hashlib.sha256(data).hexdigest(), count, total))
PY
)" || { echo "error: model hashing failed" >&2; exit 4; }
MODEL_AGGREGATE="${MODEL_HASH_LINE%% *}"
REST="${MODEL_HASH_LINE#* }"
MODEL_FILE_COUNT="${REST%% *}"
MODEL_BYTES="${REST#* }"

RUN_ENV=("MLX_ENABLE_TF32=${MLX_ENABLE_TF32:-0}")
if [[ ${#EXTRA_ENV[@]} -gt 0 ]]; then
    for extra in "${EXTRA_ENV[@]}"; do RUN_ENV+=("$extra"); done
fi

BENCH_REVISION="$("$BENCH_BIN" --print-revision 2>/dev/null | tr '\n' ' ' || echo unknown)"
BENCH_SHA="$(shasum -a 256 "$BENCH_BIN" | awk '{print $1}')"
SCRIPT_SHA="$(shasum -a 256 "$0" | awk '{print $1}')"
GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
GIT_STATUS_SHA="$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null | shasum -a 256 | awk '{print $1}')"
GIT_DIFF_SHA="$(git -C "$REPO_ROOT" diff 2>/dev/null | shasum -a 256 | awk '{print $1}')"
PACKAGE_SHA="$(shasum -a 256 "$REPO_ROOT/Package.swift" | awk '{print $1}')"
PACKAGE_RESOLVED_SHA="absent"
PACKAGE_PINS="none"
if [[ -f "$REPO_ROOT/Package.resolved" ]]; then
    PACKAGE_RESOLVED_SHA="$(shasum -a 256 "$REPO_ROOT/Package.resolved" | awk '{print $1}')"
    PACKAGE_PINS="$(python3 - "$REPO_ROOT/Package.resolved" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    data = json.load(f)
parts = []
for pin in data.get("pins", []):
    state = pin.get("state", {})
    parts.append("%s=%s" % (pin.get("identity", "?"), state.get("revision") or state.get("version") or "?"))
print(",".join(parts) if parts else "none")
PY
)"
fi
MLX_CHECKOUT_HEAD="absent"
if [[ -d "$REPO_ROOT/.build/checkouts/mlx-swift/.git" || -f "$REPO_ROOT/.build/checkouts/mlx-swift/.git" ]]; then
    MLX_CHECKOUT_HEAD="$(git -C "$REPO_ROOT/.build/checkouts/mlx-swift" rev-parse HEAD 2>/dev/null || echo unknown)"
fi
HOST_LOAD_START="$(sysctl -n vm.loadavg 2>/dev/null || uptime)"

{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "deployment=$DEPLOYMENT"
    echo "is_m5=$IS_M5"
    echo "chip=$CHIP"
    echo "host=$(hostname)"
    echo "memory_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo unknown)"
    echo "os=$(sw_vers -productVersion 2>/dev/null || uname -a)"
    echo "swift=$(swift --version 2>&1 | sed -n '1p' || echo unknown)"
    echo "host_loadavg_at_start=$HOST_LOAD_START"
    echo "allow_contended=$ALLOW_CONTENDED allow_non_m5=$ALLOW_NON_M5"
    echo "env_cleared=1"
    echo "env_allowlist=PATH,HOME,TMPDIR"
    echo "ambient_switch_keys=none"
    echo "env_extra_count=${#EXTRA_ENV[@]}"
    echo "repo=$REPO_ROOT"
    echo "git_head=$GIT_HEAD"
    echo "git_branch=$GIT_BRANCH"
    echo "git_status_sha256=$GIT_STATUS_SHA"
    echo "git_diff_sha256=$GIT_DIFF_SHA"
    echo "package_swift_sha256=$PACKAGE_SHA"
    echo "package_resolved_sha256=$PACKAGE_RESOLVED_SHA"
    echo "package_resolved_pins=$PACKAGE_PINS"
    echo "mlx_swift_checkout_head=$MLX_CHECKOUT_HEAD"
    echo "bench_bin=$BENCH_BIN"
    echo "bench_bin_sha256=$BENCH_SHA"
    echo "bench_build_revision=$BENCH_REVISION"
    echo "script_sha256=$SCRIPT_SHA"
    echo "model=$MODEL"
    echo "model_hash_mode=$HASH_MODE"
    echo "model_hash_manifest=$MODEL_HASH_FILE"
    echo "model_aggregate_sha256=$MODEL_AGGREGATE"
    echo "model_file_count=$MODEL_FILE_COUNT"
    echo "model_bytes=$MODEL_BYTES"
    echo "gpu_lock_owner=$GPU_LOCK_OWNER"
    echo "arms=$ARMS_RAW batches=$BATCHES engines=$ENGINES repeats=$REPEATS steps=$STEPS prompt_length=$PROMPT_LENGTH"
    echo "kv_gb=$KV_GB prefill_chunk=$PREFILL_CHUNK label=$LABEL"
    printf 'env=%s\n' "${RUN_ENV[@]}"
} > "$PINS_FILE"
cat "$PINS_FILE"

{
    echo "deployment=$DEPLOYMENT"
    echo "chip=$CHIP"
    echo "git_head=$GIT_HEAD"
    echo "model_aggregate_sha256=$MODEL_AGGREGATE"
    echo "bench_build_revision=$BENCH_REVISION"
    echo "arms=$ARMS_RAW batches=$BATCHES engines=$ENGINES repeats=$REPEATS"
    echo "steps=$STEPS prompt_length=$PROMPT_LENGTH kv_gb=$KV_GB prefill_chunk=$PREFILL_CHUNK"
    printf 'env=%s\n' "${RUN_ENV[@]}"
} > "$MANIFEST"

printf 'deployment\tlabel\tarm\trepeat\tengine\tbatch\tprompt_len\trows\ttokens_per_stream\ttotal_tokens\tstreams_ok\tmean_stream_tok_s\tmin_stream_tok_s\tmax_stream_tok_s\taggregate_tok_s\tttft_p50_ms\titl_p50_ms\n' > "$GLOBAL_TSV"

cat > "$parse_py" <<'PY'
import re
import sys
from pathlib import Path

(
    report_path, run_tsv, run_md, global_tsv, engines_raw, batches_raw, steps_raw,
    plen_raw, deployment, label, arm, repeat_raw, hash_mode, model_hash,
) = sys.argv[1:15]
steps = int(steps_raw)
prompt_len = int(plen_raw)
repeat = int(repeat_raw)
engines = [e.strip() for e in engines_raw.split(",") if e.strip()]
batches = [int(b) for b in batches_raw.split(",") if b.strip()]
text = Path(report_path).read_text()
lines = text.splitlines()

table = {}
for line in lines:
    m = re.match(
        r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([^|]*)\|\s*([0-9.]+)\|\s*([0-9.]+)\|\s*([0-9.]+)\|\s*([0-9.]+)\|$",
        line,
    )
    if m:
        table[(m.group(1).strip(), int(m.group(2)))] = {
            "prompts": m.group(3).strip(),
            "decode_tps_req": float(m.group(4)),
            "agg_tps": float(m.group(5)),
            "ttft_p50": float(m.group(6)),
            "itl_p50": float(m.group(7)),
        }

detail = {}
current = None
for line in lines:
    head = re.match(r"^\s{2}(\S+) B=(\d+):\s*$", line)
    if head:
        current = (head.group(1), int(head.group(2)))
        detail.setdefault(current, [])
        continue
    req = re.match(
        r"^\s*req (\d+): prompt=(\d+) tokens=(\d+) ttft=(\d+)ms decodeTPS=([0-9.]+) finish=(\S+)",
        line,
    )
    if req and current:
        detail[current].append({
            "req": int(req.group(1)),
            "prompt": int(req.group(2)),
            "tokens": int(req.group(3)),
            "ttft": int(req.group(4)),
            "decode_tps": float(req.group(5)),
            "finish": req.group(6),
        })

errors = []
rows = []
for e in engines:
    if re.search(r"^\|\s*" + re.escape(e) + r"\s*\|[^|]*\|\s*-", text, re.M):
        errors.append("%s: refusal row in report" % e)
    for b in batches:
        cell = table.get((e, b))
        if not cell:
            errors.append("%s B=%d: no measured table row" % (e, b))
            continue
        streams = detail.get((e, b), [])
        if len(streams) != b:
            errors.append("%s B=%d: expected %d per-stream lines, saw %d" % (e, b, b, len(streams)))
        for s in streams:
            if s["tokens"] != steps:
                errors.append("%s B=%d req %d: tokens=%d != %d" % (e, b, s["req"], s["tokens"], steps))
            if s["finish"] == "?":
                errors.append("%s B=%d req %d: failed stream (finish=?)" % (e, b, s["req"]))
            if s["decode_tps"] <= 0:
                errors.append("%s B=%d req %d: decodeTPS <= 0" % (e, b, s["req"]))
            if s["prompt"] != prompt_len:
                errors.append("%s B=%d req %d: prompt=%d != %d" % (e, b, s["req"], s["prompt"], prompt_len))
        tps = [s["decode_tps"] for s in streams] or [cell["decode_tps_req"]]
        total_tokens = sum(s["tokens"] for s in streams)
        if streams and total_tokens != b * steps:
            errors.append("%s B=%d: total tokens=%d != %d" % (e, b, total_tokens, b * steps))
        rows.append({
            "deployment": deployment,
            "label": label,
            "arm": arm,
            "repeat": repeat,
            "engine": e,
            "batch": b,
            "prompt_len": prompt_len,
            "rows": b,
            "tokens_per_stream": steps,
            "total_tokens": total_tokens,
            "streams_ok": len(streams),
            "mean_stream_tok_s": cell["decode_tps_req"],
            "min_stream_tok_s": min(tps),
            "max_stream_tok_s": max(tps),
            "aggregate_tok_s": cell["agg_tps"],
            "ttft_p50_ms": cell["ttft_p50"],
            "itl_p50_ms": cell["itl_p50"],
        })

header = [
    "deployment", "label", "arm", "repeat", "engine", "batch", "prompt_len", "rows",
    "tokens_per_stream", "total_tokens", "streams_ok", "mean_stream_tok_s",
    "min_stream_tok_s", "max_stream_tok_s", "aggregate_tok_s", "ttft_p50_ms", "itl_p50_ms",
]
with open(run_tsv, "w") as f:
    f.write("\t".join(header) + "\n")
    for r in rows:
        f.write("\t".join(str(r[k]) for k in header) + "\n")
with open(global_tsv, "a") as f:
    for r in rows:
        f.write("\t".join(str(r[k]) for k in header) + "\n")

md = [
    "# Gemma 4 CBv2 tuning run: %s" % label,
    "",
    "- Deployment: `%s`; arm: `%s`; repeat: %s/%s" % (deployment, arm, repeat, repeat_raw),
    "- Model tree hash (%s): `%s`" % (hash_mode, model_hash),
    "- rows = batch size; tokens = generated tokens across streams; tok/s = mean per-stream decode tok/s (excludes first token) and aggregate tokens/s (includes prefill/tail).",
    "",
    "| arm | repeat | engine | rows | tokens | mean stream tok/s | min | max | aggregate tok/s | TTFT p50 ms | ITL p50 ms |",
    "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    md.append(
        "| %s | %d | %s | %d | %d | %.1f | %.1f | %.1f | %.1f | %.0f | %.1f |"
        % (
            r["arm"], r["repeat"], r["engine"], r["rows"], r["total_tokens"],
            r["mean_stream_tok_s"], r["min_stream_tok_s"], r["max_stream_tok_s"],
            r["aggregate_tok_s"], r["ttft_p50_ms"], r["itl_p50_ms"],
        )
    )
Path(run_md).write_text("\n".join(md) + "\n")
print("\n".join(md))

if errors:
    print("\nVALIDATION FAILED:", file=sys.stderr)
    for e in errors:
        print("  - %s" % e, file=sys.stderr)
    sys.exit(1)
if not rows:
    print("VALIDATION FAILED: no measured rows", file=sys.stderr)
    sys.exit(1)
PY

cat > "$summary_py" <<'PY'
import statistics
import sys
from collections import defaultdict
from pathlib import Path

(
    global_tsv, out_tsv, out_md, deployment, model_hash, git_head, bench_revision, hash_mode,
) = sys.argv[1:9]

rows = []
with open(global_tsv) as f:
    header = f.readline().rstrip("\n").split("\t")
    for line in f:
        line = line.rstrip("\n")
        if not line:
            continue
        values = line.split("\t")
        rows.append({k: values[i] for i, k in enumerate(header)})

if not rows:
    print("VALIDATION FAILED: no rows to aggregate", file=sys.stderr)
    sys.exit(1)

groups = defaultdict(list)
for r in rows:
    groups[(r["arm"], r["engine"], int(r["batch"]))].append(r)

off = {}
for (arm, engine, batch), items in groups.items():
    if arm == "off":
        off[(engine, batch)] = statistics.mean(float(i["aggregate_tok_s"]) for i in items)

out_header = [
    "deployment", "arm", "engine", "batch", "repeats", "rows_per_run", "tokens_per_run",
    "total_tokens_all_repeats", "mean_stream_tok_s", "min_stream_tok_s", "max_stream_tok_s",
    "aggregate_tok_s", "ttft_p50_ms", "itl_p50_ms", "stream_delta_vs_off_pct", "agg_delta_vs_off_pct",
]
out_rows = []
for (arm, engine, batch), items in sorted(groups.items()):
    stream_values = [float(i["mean_stream_tok_s"]) for i in items]
    agg_values = [float(i["aggregate_tok_s"]) for i in items]
    mean_stream = statistics.mean(stream_values)
    mean_agg = statistics.mean(agg_values)
    off_agg = off.get((engine, batch))
    if off_agg and off:
        off_items = groups.get(("off", engine, batch), [])
        off_stream = statistics.mean(float(i["mean_stream_tok_s"]) for i in off_items)
        stream_delta = ((mean_stream / off_stream) - 1.0) * 100.0 if off_stream else float("nan")
        agg_delta = ((mean_agg / off_agg) - 1.0) * 100.0 if off_agg else float("nan")
    else:
        stream_delta = float("nan")
        agg_delta = float("nan")
    out_rows.append({
        "deployment": items[0]["deployment"],
        "arm": arm,
        "engine": engine,
        "batch": batch,
        "repeats": len(items),
        "rows_per_run": batch,
        "tokens_per_run": int(items[0]["total_tokens"]),
        "total_tokens_all_repeats": sum(int(i["total_tokens"]) for i in items),
        "mean_stream_tok_s": mean_stream,
        "min_stream_tok_s": min(float(i["min_stream_tok_s"]) for i in items),
        "max_stream_tok_s": max(float(i["max_stream_tok_s"]) for i in items),
        "aggregate_tok_s": mean_agg,
        "ttft_p50_ms": statistics.mean(float(i["ttft_p50_ms"]) for i in items),
        "itl_p50_ms": statistics.mean(float(i["itl_p50_ms"]) for i in items),
        "stream_delta_vs_off_pct": stream_delta,
        "agg_delta_vs_off_pct": agg_delta,
    })

def fmt_delta(value):
    if value != value:
        return "n/a"
    return "%+.1f%%" % value

with open(out_tsv, "w") as f:
    f.write("\t".join(out_header) + "\n")
    for r in out_rows:
        fields = []
        for k in out_header:
            v = r[k]
            fields.append("%.2f" % v if isinstance(v, float) else str(v))
        f.write("\t".join(fields) + "\n")

md = [
    "# Gemma 4 CBv2 tuning matrix summary",
    "",
    "- Deployment: `%s`" % deployment,
    "- Git head: `%s`; BenchCBv2 build: `%s`" % (git_head, bench_revision),
    "- Model tree hash (%s): `%s`" % (hash_mode, model_hash),
    "- Percent deltas compare mean per-stream and aggregate tok/s against arm `off` at the same engine and B (n/a when off is absent).",
    "",
    "| deployment | arm | engine | B (rows) | repeats | tokens/run | total tokens | mean stream tok/s | min | max | aggregate tok/s | d stream vs off | d agg vs off | TTFT p50 ms | ITL p50 ms |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in out_rows:
    md.append(
        "| %s | %s | %s | %d | %d | %d | %d | %.1f | %.1f | %.1f | %.1f | %s | %s | %.0f | %.1f |"
        % (
            r["deployment"], r["arm"], r["engine"], r["batch"], r["repeats"],
            r["tokens_per_run"], r["total_tokens_all_repeats"],
            r["mean_stream_tok_s"], r["min_stream_tok_s"], r["max_stream_tok_s"],
            r["aggregate_tok_s"], fmt_delta(r["stream_delta_vs_off_pct"]),
            fmt_delta(r["agg_delta_vs_off_pct"]), r["ttft_p50_ms"], r["itl_p50_ms"],
        )
    )
Path(out_md).write_text("\n".join(md) + "\n")
print("\n".join(md))
PY

ARM_ENV=()
build_arm_env() {
    local arm="$1"
    ARM_ENV=()
    case "$arm" in
        off) ;;
        batch_decode) ARM_ENV+=("DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE=1") ;;
        parallel_argmax) ARM_ENV+=("DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1") ;;
        idle_wake) ARM_ENV+=("DARKBLOOM_GEMMA4_IDLE_WAKE=1") ;;
        idle_wake_ext)
            ARM_ENV+=("DARKBLOOM_GEMMA4_IDLE_WAKE=1")
            ARM_ENV+=("DARKBLOOM_GEMMA4_IDLE_WAKE_LONG_BACKOFF=1")
            ARM_ENV+=("DARKBLOOM_GEMMA4_IDLE_WAKE_COALESCE=1")
            ;;
        hotpath) ARM_ENV+=("DARKBLOOM_CBV2_STEP_HOTPATH=1") ;;
        paged_scratch) ARM_ENV+=("DARKBLOOM_CBV2_PAGED_SCRATCH_REUSE=1") ;;
        mtp_row_widths) ARM_ENV+=("DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS=1") ;;
        mtp_columns_as_rows) ARM_ENV+=("DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1") ;;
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
    if [[ ${#EXTRA_ENV[@]} -gt 0 ]]; then
        local extra
        for extra in "${EXTRA_ENV[@]}"; do ARM_ENV+=("$extra"); done
    fi
}

{
    for arm in "${ARMS[@]}"; do
        build_arm_env "$arm"
        printf 'arm_env[%s]=%s\n' "$arm" "${ARM_ENV[*]:-none}"
    done
} >> "$PINS_FILE"

run_arm() {
    local arm="$1" repeat="$2"
    build_arm_env "$arm"
    local arm_dir="$OUT_DIR/arms/$arm/repeat-$repeat"
    mkdir -p "$arm_dir"
    local report="$arm_dir/report.md"
    local log="$arm_dir/run.log"
    local run_env_file="$arm_dir/env.txt"
    local run_tsv="$arm_dir/summary.tsv"
    local run_md="$arm_dir/summary.md"
    local run_label="$DEPLOYMENT"
    if [[ -n "$LABEL" ]]; then run_label="${run_label}-${LABEL}"; fi
    run_label="${run_label}-${arm}-r${repeat}"

    local cmd_env=("${RUN_ENV[@]}")
    if [[ ${#ARM_ENV[@]} -gt 0 ]]; then
        local e
        for e in "${ARM_ENV[@]}"; do cmd_env+=("$e"); done
    fi
    {
        echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "host=$(hostname)"
        echo "host_loadavg=$(sysctl -n vm.loadavg 2>/dev/null || uptime)"
        echo "deployment=$DEPLOYMENT"
        echo "arm=$arm"
        echo "repeat=$repeat"
        echo "label=$run_label"
        echo "batches=$BATCHES engines=$ENGINES steps=$STEPS prompt_length=$PROMPT_LENGTH kv_gb=$KV_GB prefill_chunk=$PREFILL_CHUNK"
        printf 'env=%s\n' "${RUN_ENV[@]}"
        if [[ ${#ARM_ENV[@]} -gt 0 ]]; then printf 'env=%s\n' "${ARM_ENV[@]}"; fi
        echo "run_dir=$arm_dir"
    } > "$run_env_file"
    cat "$run_env_file"

    local args=(--model "$MODEL" --mode perf --engines "$ENGINES" --batches "$BATCHES"
        --steps "$STEPS" --prompt-lengths "$PROMPT_LENGTH" --kv-gb "$KV_GB"
        --prefill-chunk "$PREFILL_CHUNK" --out "$report" --label "$run_label")
    echo "== running arm=$arm repeat=$repeat/${REPEATS} deployment=$DEPLOYMENT =="
    if ! env -i PATH="$PATH" HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" \
        "${cmd_env[@]}" "$BENCH_BIN" "${args[@]}" 2>&1 | tee "$log"; then
        echo "error: BenchCBv2 failed (arm=$arm repeat=$repeat); see $log" >&2
        exit 6
    fi
    python3 "$parse_py" "$report" "$run_tsv" "$run_md" "$GLOBAL_TSV" "$ENGINES" "$BATCHES" \
        "$STEPS" "$PROMPT_LENGTH" "$DEPLOYMENT" "$run_label" "$arm" "$repeat" \
        "$HASH_MODE" "$MODEL_AGGREGATE" || {
        echo "error: report validation failed (arm=$arm repeat=$repeat); see $report" >&2
        exit 7
    }
}

repeat=1
while (( repeat <= REPEATS )); do
    if (( repeat % 2 == 0 )); then
        idx=$(( ${#ARMS[@]} - 1 ))
        while (( idx >= 0 )); do
            run_arm "${ARMS[$idx]}" "$repeat"
            idx=$(( idx - 1 ))
        done
    else
        for arm in "${ARMS[@]}"; do
            run_arm "$arm" "$repeat"
        done
    fi
    repeat=$(( repeat + 1 ))
done

echo "== aggregating matrix =="
python3 "$summary_py" "$GLOBAL_TSV" "$OUT_DIR/matrix_summary.tsv" "$OUT_DIR/matrix_summary.md" \
    "$DEPLOYMENT" "$MODEL_AGGREGATE" "$GIT_HEAD" "$BENCH_REVISION" "$HASH_MODE"

echo "summary: $OUT_DIR/matrix_summary.md"
echo "pins:    $PINS_FILE"
