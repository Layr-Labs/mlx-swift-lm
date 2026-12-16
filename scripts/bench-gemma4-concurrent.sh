#!/usr/bin/env bash
# bench-gemma4-concurrent.sh
#
# Measures 1/2/4/8 concurrent Gemma 4 streams through the existing BenchCBv2
# perf matrix (Sources/BenchCBv2Core/BenchCBv2RealModel.swift). Each `--batches`
# cell creates a fresh EngineV2 with `maxConcurrentRequests = batch` and submits
# `batch` requests in one TaskGroup; per-stream decode TPS excludes the first
# token (prefill) and aggregate TPS is total tokens / (last finish - first
# submit), so it includes prefill and tail (see `summarize` in that file).
#
# Switch values are read once per process (static let / snapshot) in the SDK,
# so run each arm in a separate invocation:
#   scripts/bench-gemma4-concurrent.sh --model "$MODEL" --out-dir out/off --label off
#   scripts/bench-gemma4-concurrent.sh --model "$MODEL" --out-dir out/on --label on \
#       --switch DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE=1
# Other T3-CB switches: DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS,
# DARKBLOOM_GEMMA4_PARALLEL_ARGMAX, DARKBLOOM_GEMMA4_IDLE_WAKE,
# DARKBLOOM_CBV2_STEP_HOTPATH.
#
# Needs a local Gemma 4 checkpoint; not run in this repo's CI.

set -euo pipefail

usage() {
    cat <<'EOF'
usage: bench-gemma4-concurrent.sh --model <local-gemma4-dir> [options]

  --model <dir>          local text LLM checkpoint directory (or GEMMA4_MODEL)
  --out-dir <dir>        report directory (default: ./gemma4-concurrent-<UTC stamp>)
  --label <tag>          run label written into BenchCBv2 --label (e.g. off, on)
  --batches <list>       comma list, default 1,2,4,8
  --engines <list>       comma list, default v2,v2-paged
  --steps <n>            generated tokens per stream, default 128
  --prompt-length <n>    synthetic prompt tokens per stream, default 500
  --kv-gb <n>            paged/contiguous KV capacity GiB, default 16
  --prefill-chunk <n>    prefill chunk size, default 512
  --switch <KEY=VALUE>   extra env var (repeatable); alias: --env KEY=VALUE
  --allow-contended      run even if darkbloom/omlx is alive or host is busy
  --skip-build           do not build BenchCBv2 even if the binary is missing
  --repo <dir>           mlx-swift-lm checkout (default: $MLX_REPO or $PWD)
  --bench-bin <path>     prebuilt BenchCBv2 executable (default: .build/release)
  -h, --help

Environment:
  MLX_ENABLE_TF32        default 0 (matches .github/workflows/fork-tests.yml);
                         export MLX_ENABLE_TF32=1 explicitly for serving posture.
EOF
}

REPO_ROOT="${MLX_REPO:-$PWD}"
MODEL="${GEMMA4_MODEL:-}"
OUT_DIR=""
LABEL=""
BATCHES="1,2,4,8"
ENGINES="v2,v2-paged"
STEPS=128
PROMPT_LENGTH=500
KV_GB=16
PREFILL_CHUNK=512
ALLOW_CONTENDED=0
SKIP_BUILD=0
BENCH_BIN="${BENCH_BIN:-}"
EXTRA_ENV=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --label) LABEL="$2"; shift 2 ;;
        --batches) BATCHES="$2"; shift 2 ;;
        --engines) ENGINES="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --prompt-length) PROMPT_LENGTH="$2"; shift 2 ;;
        --kv-gb) KV_GB="$2"; shift 2 ;;
        --prefill-chunk) PREFILL_CHUNK="$2"; shift 2 ;;
        --switch|--env)
            [[ "$2" == *=* ]] || { echo "error: $1 expects KEY=VALUE, got '$2'" >&2; exit 2; }
            EXTRA_ENV+=("$2"); shift 2 ;;
        --allow-contended) ALLOW_CONTENDED=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --repo) REPO_ROOT="$2"; shift 2 ;;
        --bench-bin) BENCH_BIN="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$MODEL" ]] || { echo "error: --model or GEMMA4_MODEL is required" >&2; exit 2; }
[[ -d "$MODEL" ]] || { echo "error: model directory does not exist: $MODEL" >&2; exit 2; }
[[ -f "$REPO_ROOT/Package.swift" ]] || { echo "error: not an mlx-swift-lm checkout: $REPO_ROOT" >&2; exit 2; }
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="./gemma4-concurrent-$(date -u +%Y%m%dT%H%M%SZ)"
fi

# Serial-GPU preflight: never benchmark beside a live provider/runner.
if [[ "$ALLOW_CONTENDED" -ne 1 ]]; then
    for proc in darkbloom omlx oMLX; do
        if /usr/bin/pgrep -x "$proc" >/dev/null 2>&1; then
            echo "error: process '$proc' is running; stop or pass --allow-contended" >&2
            exit 3
        fi
    done
fi

if [[ -z "$BENCH_BIN" ]]; then
    BIN_DIR="$(cd "$REPO_ROOT" && swift build -c release --build-system native --show-bin-path)"
    BENCH_BIN="$BIN_DIR/BenchCBv2"
fi
if [[ ! -x "$BENCH_BIN" ]]; then
    if [[ "$SKIP_BUILD" -eq 1 ]]; then
        echo "error: BenchCBv2 binary not found at $BENCH_BIN (--skip-build)" >&2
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
REPORT="$OUT_DIR/report.md"
LOG="$OUT_DIR/run.log"
SUMMARY_TSV="$OUT_DIR/summary.tsv"
SUMMARY_MD="$OUT_DIR/summary.md"
ENV_MANIFEST="$OUT_DIR/env.txt"

RUN_ENV=("MLX_ENABLE_TF32=${MLX_ENABLE_TF32:-0}")
RUN_ENV+=("${EXTRA_ENV[@]}")

{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host=$(hostname)"
    echo "chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
    echo "memory_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo unknown)"
    echo "os=$(sw_vers -productVersion 2>/dev/null || uname -a)"
    echo "loadavg=$(sysctl -n vm.loadavg 2>/dev/null || uptime)"
    echo "repo=$REPO_ROOT"
    echo "git_head=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "bench_bin=$BENCH_BIN"
    echo "bench_build_revision=$("$BENCH_BIN" --print-revision 2>/dev/null || echo unknown)"
    echo "model=$MODEL"
    echo "batches=$BATCHES engines=$ENGINES steps=$STEPS prompt_length=$PROMPT_LENGTH"
    echo "kv_gb=$KV_GB prefill_chunk=$PREFILL_CHUNK label=$LABEL"
    printf 'env=%s\n' "${RUN_ENV[@]}"
} > "$ENV_MANIFEST"
cat "$ENV_MANIFEST"

ARGS=(
    --model "$MODEL"
    --mode perf
    --engines "$ENGINES"
    --batches "$BATCHES"
    --steps "$STEPS"
    --prompt-lengths "$PROMPT_LENGTH"
    --kv-gb "$KV_GB"
    --prefill-chunk "$PREFILL_CHUNK"
    --out "$REPORT"
)
if [[ -n "$LABEL" ]]; then
    ARGS+=(--label "$LABEL")
fi

echo "== running BenchCBv2 =="
env "${RUN_ENV[@]}" "$BENCH_BIN" "${ARGS[@]}" 2>&1 | tee "$LOG"

echo "== validating report and writing summary =="
python3 - "$REPORT" "$SUMMARY_TSV" "$SUMMARY_MD" "$ENGINES" "$BATCHES" "$STEPS" "$PROMPT_LENGTH" "$LABEL" <<'PY'
import re
import sys
from pathlib import Path

report_path, tsv_path, md_path, engines_raw, batches_raw, steps_raw, plen_raw, label = sys.argv[1:]
steps = int(steps_raw)
prompt_len = int(plen_raw)
engines = [e.strip() for e in engines_raw.split(",") if e.strip()]
batches = [int(b) for b in batches_raw.split(",") if b.strip()]
text = Path(report_path).read_text()
lines = text.splitlines()

table = {}
for line in lines:
    m = re.match(r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([^|]*)\|\s*([0-9.]+)\|\s*([0-9.]+)\|\s*([0-9.]+)\|\s*([0-9.]+)\|$", line)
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
        errors.append(f"{e}: refusal row in report")
    for b in batches:
        cell = table.get((e, b))
        if not cell:
            errors.append(f"{e} B={b}: no measured table row")
            continue
        streams = detail.get((e, b), [])
        if len(streams) != b:
            errors.append(f"{e} B={b}: expected {b} per-stream lines, saw {len(streams)}")
        for s in streams:
            if s["tokens"] != steps:
                errors.append(f"{e} B={b} req {s['req']}: tokens={s['tokens']} != {steps}")
            if s["finish"] == "?":
                errors.append(f"{e} B={b} req {s['req']}: failed stream (finish=?)")
            if s["decode_tps"] <= 0:
                errors.append(f"{e} B={b} req {s['req']}: decodeTPS <= 0")
            if s["prompt"] != prompt_len:
                errors.append(f"{e} B={b} req {s['req']}: prompt={s['prompt']} != {prompt_len}")
        tps = [s["decode_tps"] for s in streams] or [cell["decode_tps_req"]]
        rows.append({
            "label": label or "run",
            "engine": e,
            "batch": b,
            "prompt_len": prompt_len,
            "streams_ok": len(streams),
            "mean_stream_tps": cell["decode_tps_req"],
            "min_stream_tps": min(tps),
            "max_stream_tps": max(tps),
            "aggregate_tps": cell["agg_tps"],
            "ttft_p50_ms": cell["ttft_p50"],
            "itl_p50_ms": cell["itl_p50"],
        })

with open(tsv_path, "w") as f:
    header = ["label", "engine", "batch", "prompt_len", "streams_ok",
              "mean_stream_decode_tps", "min_stream_decode_tps", "max_stream_decode_tps",
              "aggregate_tps", "ttft_p50_ms", "itl_p50_ms"]
    f.write("\t".join(header) + "\n")
    for r in rows:
        f.write("\t".join(str(r[k]) for k in header) + "\n")

md = [
    "# Gemma 4 concurrent-stream summary",
    "",
    f"- Report: `{report_path}`",
    "- Per-stream decode TPS excludes the first token; aggregate TPS is total tokens / (last finish - first submit), including prefill and tail.",
    "",
    "| run | engine | B | prompt | streams ok | stream TPS mean | min | max | agg TPS | TTFT p50 ms | ITL p50 ms |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    md.append(
        f"| {r['label']} | {r['engine']} | {r['batch']} | {r['prompt_len']} | {r['streams_ok']} | "
        f"{r['mean_stream_tps']:.1f} | {r['min_stream_tps']:.1f} | {r['max_stream_tps']:.1f} | "
        f"{r['aggregate_tps']:.1f} | {r['ttft_p50_ms']:.0f} | {r['itl_p50_ms']:.1f} |"
    )
Path(md_path).write_text("\n".join(md) + "\n")
print("\n".join(md))

if errors:
    print("\nVALIDATION FAILED:", file=sys.stderr)
    for e in errors:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)
if not rows:
    print("VALIDATION FAILED: no measured rows", file=sys.stderr)
    sys.exit(1)
PY

echo "summary: $SUMMARY_MD"
