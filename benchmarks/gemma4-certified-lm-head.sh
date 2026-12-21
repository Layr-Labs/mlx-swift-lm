#!/usr/bin/env bash
# Gemma 4 certified LM-head single-stream decode benchmark and token-equality harness.
#
# Requires a checkpoint whose tied head the v1 certified head supports: an
# affine 8-bit group-64 bf16 QuantizedEmbedding (e.g. gemma-4-26b-8bit). A
# 4-bit checkpoint such as the production catalog gemma-4-26b-qat-4bit is
# explicitly unsupported: gate-on cells stay on the unchanged full projection
# (certified_support=false, zero certified steps) and the script exits with a
# clear error instead of writing a report.
#
# Loads a LOCAL Gemma 4 model directory in-process through the opt-in GPU test
# `Gemma4CertifiedHeadRealModelTests/testRealModelABBAReceipt` (no provider,
# server or network process is started). Each cell is a fresh test process so
# the process-once feature switches are read cleanly:
#
#   baseline    DARKBLOOM_GEMMA4_CERTIFIED_HEAD=0
#   certified   DARKBLOOM_GEMMA4_CERTIFIED_HEAD=1
#   fallback    DARKBLOOM_GEMMA4_CERTIFIED_HEAD=1
#               DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=1
#
# Cells run in a mirrored ABBA order (baseline, certified, fallback, fallback,
# certified, baseline) for each repetition on the same host, weights and
# prompt. The script records the host chip (M5 numbers only from M5 hardware),
# model path, weights manifest hash, decode TPS, peak memory and certified
# step / row telemetry, and fails if the greedy or fixed-seed sampled outputs
# differ between any two cells.
#
# Usage:
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=/path/to/gemma-4-26b-a4b-it-8bit \
#     benchmarks/gemma4-certified-lm-head.sh [--steps 128] [--prompt-tokens 64]
#       [--repeats 1] [--out benchmarks/reports/gemma4-certified-lm-head-<UTC>.md]
#       [-- --extra swift test args]
#
# Environment:
#   DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL   local model directory (required)
#   DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1   required GPU-lane assertion by the test
#   DARKBLOOM_BENCH_ALLOW_BUSY=1            allow running while a provider process is visible
#
# Requires a release test build of the package (`swift test -c release`).

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

MODEL_DIR=${DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL:-}
if [[ -z "$MODEL_DIR" ]]; then
    echo "error: set DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL to a local Gemma 4 model directory" >&2
    exit 2
fi
if [[ ! -d "$MODEL_DIR" ]]; then
    echo "error: model directory not found: $MODEL_DIR" >&2
    exit 2
fi
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)

if [[ "${DARKBLOOM_BENCH_ALLOW_BUSY:-0}" != "1" ]]; then
    if pgrep -fl 'darkbloom|omlx' >/dev/null 2>&1; then
        echo "error: a darkbloom/omlx provider process is running; refusing to measure GPU while it serves." >&2
        echo "       stop it (or run on an idle machine) before benchmarking." >&2
        exit 2
    fi
fi

STEPS=128
PROMPT_TOKENS=64
REPEATS=1
OUT=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps)        STEPS="$2"; shift 2 ;;
        --prompt-tokens) PROMPT_TOKENS="$2"; shift 2 ;;
        --repeats)      REPEATS="$2"; shift 2 ;;
        --out)          OUT="$2"; shift 2 ;;
        --)             shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "error: unknown argument: $1" >&2; exit 2 ;;
    esac
done

TIMESTAMP=$(date -u +"%Y%m%dT%H%M%SZ")
if [[ -z "$OUT" ]]; then
    mkdir -p benchmarks/reports
    OUT="benchmarks/reports/gemma4-certified-lm-head-${TIMESTAMP}.md"
fi
mkdir -p "$(dirname "$OUT")"
TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/gemma4-cert-head-bench.XXXXXX")
trap 'rm -rf "$TMPDIR"' EXIT

CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "unknown")
GPU_CORES=$(system_profiler SPDisplaysDataType 2>/dev/null | awk '/Total Number of Cores/{print $NF; exit}' || echo "unknown")
RAM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1024 / 1024 / 1024 ))
MACOS=$(sw_vers -productName 2>/dev/null || echo macOS) # e.g. macOS
MACOS_VERSION=$(sw_vers -productVersion 2>/dev/null || echo "unknown")
MACOS_BUILD=$(sw_vers -buildVersion 2>/dev/null || echo "unknown")
SWIFT_VERSION=$(swift --version 2>/dev/null | head -1 || echo "unknown")
GIT_REV=$(git rev-parse HEAD 2>/dev/null || echo "unknown")
GIT_DIRTY=$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')
LOAD=$(uptime 2>/dev/null || echo "unknown")

if [[ "$CHIP" != *M5* ]]; then
    echo "note: this host is '$CHIP' (not M5). Report will label it as such; do not cite these as M5 numbers." >&2
fi

# Weights identity: hash the local config and every safetensors shard's bytes.
# The model directory is read only (the test never writes to it).
echo "hashing model weights under $MODEL_DIR ..." >&2
WEIGHTS_MANIFEST="$TMPDIR/weights.manifest"
(
    cd "$MODEL_DIR"
    find . -maxdepth 1 -type f \( -name 'config.json' -o -name 'model.safetensors*' -o -name '*.index.json' \) -print0 \
        | sort -z | xargs -0 shasum -a 256
) > "$WEIGHTS_MANIFEST"
WEIGHTS_HASH=$(shasum -a 256 "$WEIGHTS_MANIFEST" | awk '{print $1}')
WEIGHTS_FILES=$(wc -l < "$WEIGHTS_MANIFEST" | tr -d ' ')

# One cell = one fresh test process. `mode` names the cell in the receipt.
run_cell() {
    local mode="$1" label="$2" order="$3" rep="$4"
    local log="$TMPDIR/${rep}-${order}-${mode}.log"
    local env_args=()
    case "$mode" in
        baseline)
            env_args=(
                DARKBLOOM_GEMMA4_CERTIFIED_HEAD=0
                DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=0
                DARKBLOOM_CERTIFIED_TOKENS=1)
            ;;
        certified)
            env_args=(
                DARKBLOOM_GEMMA4_CERTIFIED_HEAD=1
                DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=0
                DARKBLOOM_CERTIFIED_TOKENS=1)
            ;;
        fallback)
            env_args=(
                DARKBLOOM_GEMMA4_CERTIFIED_HEAD=1
                DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=1
                DARKBLOOM_CERTIFIED_TOKENS=1)
            ;;
        *)
            echo "internal error: unknown mode $mode" >&2
            exit 2
            ;;
    esac

    echo "  [rep $rep order $order] $label" >&2
    local cmd=(env "${env_args[@]}"
        DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL="$MODEL_DIR"
        DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_STEPS="$STEPS"
        DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_PROMPT_TOKENS="$PROMPT_TOKENS"
        DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MODE="$mode"
        DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1
        swift test -c release --build-system native --jobs 4 --disable-automatic-resolution
        --filter 'Gemma4CertifiedHeadRealModelTests/testRealModelABBAReceipt')
    if ! "${cmd[@]}" "${EXTRA_ARGS[@]}" >"$log" 2>&1; then
        echo "error: cell $mode failed; log follows:" >&2
        tail -80 "$log" >&2
        exit 1
    fi
    if ! grep -q '^GEMMA4_CERTIFIED_HEAD_RECEIPT ' "$log"; then
        echo "error: cell $mode produced no receipt line; log follows:" >&2
        tail -80 "$log" >&2
        exit 1
    fi
    grep '^GEMMA4_CERTIFIED_HEAD_RECEIPT ' "$log" | tail -1 \
        | sed 's/^GEMMA4_CERTIFIED_HEAD_RECEIPT //' \
        | python3 -c "import json,sys; r=json.load(sys.stdin); r['mode']='$mode'; r['label']='$label'; r['order']=$order; r['repetition']=$rep; print(json.dumps(r, sort_keys=True))" \
        >> "$TMPDIR/results.jsonl"
}

rm -f "$TMPDIR/results.jsonl"
: > "$TMPDIR/results.jsonl"

for rep in $(seq 1 "$REPEATS"); do
    run_cell baseline  "baseline"                 1 "$rep"
    run_cell certified "certified"                2 "$rep"
    run_cell fallback  "force-fallback"           3 "$rep"
    run_cell fallback  "force-fallback"           4 "$rep"
    run_cell certified "certified"                5 "$rep"
    run_cell baseline  "baseline"                 6 "$rep"
done

python3 - "$TMPDIR/results.jsonl" "$OUT" \
    "$CHIP" "$GPU_CORES" "$RAM_GB" "$MACOS $MACOS_VERSION ($MACOS_BUILD)" \
    "$SWIFT_VERSION" "$GIT_REV" "$GIT_DIRTY" "$LOAD" "$MODEL_DIR" \
    "$WEIGHTS_HASH" "$WEIGHTS_FILES" "$STEPS" "$PROMPT_TOKENS" "$TIMESTAMP" \
    "$REPEATS" <<'PY'
import json, sys, statistics
(
    results_path, out_path, chip, gpu_cores, ram_gb, os_version,
    swift_version, git_rev, git_dirty, load, model_dir,
    weights_hash, weights_files, steps, prompt_tokens, timestamp, repeats,
) = sys.argv[1:]

rows = [json.loads(line) for line in open(results_path) if line.strip()]
assert rows, "no results"

unsupported = [r for r in rows if not r.get("head_geometry_supported", False)]
if unsupported:
    bits = sorted({r.get("embedding_bits", 0) for r in rows})
    raise SystemExit(
        "error: checkpoint tied head geometry is not supported by the Gemma 4 certified "
        f"head v1 (embedding bits={bits}; requires affine 8-bit group-64 tied embedding). "
        "Gate-on cells stayed on the unchanged full projection; no report written. "
        "Supply an 8-bit checkpoint such as gemma-4-26b-8bit."
    )

modes = ["baseline", "certified", "fallback"]
by_mode = {m: [r for r in rows if r["mode"] == m] for m in modes}
for m in modes:
    assert by_mode[m], f"missing cell {m}"

# Token equality between every pair of cells (greedy + fixed-seed sampled).
def token_key(r, kind):
    return tuple(r[f"{kind}_tokens"])

mismatches = []
reference = by_mode["baseline"][0]
for kind in ("greedy", "sampled"):
    ref = token_key(reference, kind)
    for r in rows:
        got = token_key(r, kind)
        if got != ref:
            mismatches.append((r["repetition"], r["order"], r["mode"], kind, len(ref), len(got)))

certified_rows = by_mode["certified"]
assert all(r["certified_steps"] > 0 for r in certified_rows), \
    "certified cells did not take the certified-token seam"

lines = []
lines.append("# Gemma 4 certified LM-head single-stream decode benchmark")
lines.append("")
lines.append("| | |")
lines.append("|---|---|")
lines.append(f"| Date | {timestamp} |")
lines.append(f"| Chip | {chip} |")
lines.append(f"| GPU cores | {gpu_cores} |")
lines.append(f"| RAM | {ram_gb} GB |")
lines.append(f"| OS | {os_version} |")
lines.append(f"| Swift | {swift_version} |")
lines.append(f"| Commit | `{git_rev}` ({git_dirty} dirty file(s)) |")
lines.append(f"| Load | {load} |")
lines.append(f"| Model path | `{model_dir}` |")
lines.append(f"| Weights manifest SHA-256 | `{weights_hash}` ({weights_files} files) |")
lines.append(f"| Decode steps / prompt tokens | {steps} / {prompt_tokens} |")
lines.append(f"| Repeats (ABBA cells each) | {repeats} |")
lines.append("")
if "M5" not in chip:
    lines.append(f"> **Not an M5 measurement.** Host chip is `{chip}`. Label these numbers with this chip; M5 numbers must be measured on M5 Ultra hardware.")
    lines.append("")
lines.append("## Equality")
lines.append("")
if mismatches:
    lines.append("**FAIL — token mismatch between cells:**")
    for m in mismatches:
        lines.append(f"- rep {m[0]} order {m[1]} mode {m[2]}: {m[3]} differs (reference {m[4]} tokens, got {m[5]})")
else:
    lines.append(
        f"**PASS** — greedy and fixed-seed sampled outputs are token-identical across all "
        f"{len(rows)} cells ({len(by_mode['baseline'])} baseline, {len(by_mode['certified'])} certified, "
        f"{len(by_mode['fallback'])} force-fallback).")
lines.append("")
lines.append("## Results")
lines.append("")
lines.append("| rep | order | mode | decode TPS | peak memory (GiB) | certified steps | certified rows | candidate rows (last/sum) | greedy tokens | sampled tokens |")
lines.append("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    lines.append(
        f"| {r['repetition']} | {r['order']} | {r['mode']} | {r['decode_tps']:.2f} | "
        f"{r['mlx_peak_memory_bytes'] / (1 << 30):.2f} | {r['certified_steps']} | "
        f"{r['certified_rows']} | {r.get('candidate_rows_last', 0)}/{r.get('candidate_rows_sum', 0)} | "
        f"{r['greedy_token_count']} | {r['sampled_token_count']} |")
lines.append("")
lines.append("## Medians by mode")
lines.append("")
lines.append("| mode | median decode TPS | median peak memory (GiB) | certified steps |")
lines.append("|---|---:|---:|---:|")
for m in modes:
    tps = statistics.median(r["decode_tps"] for r in by_mode[m])
    mem = statistics.median(r["mlx_peak_memory_bytes"] for r in by_mode[m]) / (1 << 30)
    cs = min(r["certified_steps"] for r in by_mode[m])
    lines.append(f"| {m} | {tps:.2f} | {mem:.2f} | {cs} |")
lines.append("")
lines.append("`candidate_rows_last` / `candidate_rows_sum` come from the certified head's per-step")
lines.append("candidate telemetry; `certified_steps` / `certified_rows` are EngineV2's own counters.")
lines.append("")
open(out_path, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
if mismatches:
    sys.exit(1)
PY

echo "wrote $OUT" >&2
