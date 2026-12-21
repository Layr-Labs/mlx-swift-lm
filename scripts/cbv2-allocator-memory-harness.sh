#!/bin/bash
# CBv2 allocator pressure governor memory harness (W2-77).
#
# Runs the churn workload twice in separate processes, default-off and
# governor-on, then verifies token parity and writes one combined JSON receipt.
# Uses xcodebuild test per AGENTS.md (shaders compile; no direct swift test).
# GPU-only: run on an assigned hardware lane and acknowledge it explicitly.
set -euo pipefail

if [ "${DARKBLOOM_CBV2_HARNESS_ACK_LANE:-}" != "1" ]; then
  echo "refusing to run: GPU work needs an assigned lane; set DARKBLOOM_CBV2_HARNESS_ACK_LANE=1" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$PWD/cbv2-allocator-governor-receipt.json}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/cbv2-allocator-governor.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
BRANCH="$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)"

run_arm() {
  local arm="$1" receipt="$2" switch="$3"
  local prefix=()
  if command -v taskpolicy >/dev/null 2>&1; then
    prefix=(taskpolicy -b nice -n 19)
  fi
  (
    cd "$ROOT"
    env \
      MLX_ENABLE_TF32=0 \
      DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
      DARKBLOOM_CBV2_ALLOCATOR_HARNESS=1 \
      DARKBLOOM_CBV2_ALLOCATOR_HARNESS_ARM="$arm" \
      DARKBLOOM_CBV2_ALLOCATOR_HARNESS_OUT="$receipt" \
      DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR="$switch" \
      DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_CACHE_HIGH_MB=1 \
      DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_RESOURCE_HIGH_PERCENT=80 \
      DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_COOLDOWN_MS=0 \
      "${prefix[@]}" xcodebuild test \
      -scheme mlx-swift-lm-Package \
      -destination 'platform=macOS' \
      -skipPackagePluginValidation \
      -only-testing:MLXLMTests/CBv2AllocatorGovernorMemoryHarnessTests
  )
}

run_arm off "$TMP/off.json" 0
run_arm on "$TMP/on.json" 1

python3 - "$TMP/off.json" "$TMP/on.json" "$OUT" "$COMMIT" "$BRANCH" <<'PY'
import json
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

off_path, on_path, out_path, commit, branch = sys.argv[1:6]
off = json.loads(Path(off_path).read_text())
on = json.loads(Path(on_path).read_text())

if off["tokens"] != on["tokens"]:
    raise SystemExit("token parity failed: governor off/on outputs differ")
if off.get("governor") is not None:
    raise SystemExit("off arm unexpectedly created a governor")
on_stats = on.get("governor")
if not isinstance(on_stats, dict) or on_stats.get("reclaimCount", 0) <= 0:
    raise SystemExit("on arm governor did not reclaim under churn")

def peak_sample(arm, key):
    return max([s[key] for s in arm["samples"]] + [arm["final"][key], arm["start"][key]])

comparison = {
    "tokensEqual": True,
    "tokenCount": len(on["tokens"]),
    "offFinalCacheBytes": off["final"]["cacheBytes"],
    "onFinalCacheBytes": on["final"]["cacheBytes"],
    "finalCacheSavedBytes": off["final"]["cacheBytes"] - on["final"]["cacheBytes"],
    "offPeakSampledCacheBytes": peak_sample(off, "cacheBytes"),
    "onPeakSampledCacheBytes": peak_sample(on, "cacheBytes"),
    "offFinalNumResources": off["final"]["numResources"],
    "onFinalNumResources": on["final"]["numResources"],
    "offPeakActiveBytes": peak_sample(off, "activeBytes"),
    "onPeakActiveBytes": peak_sample(on, "activeBytes"),
    "onGovernorReclaims": on_stats["reclaimCount"],
    "onGovernorCacheReclaims": on_stats.get("cacheReclaimCount", 0),
    "onGovernorResourceReclaims": on_stats.get("resourceReclaimCount", 0),
}
receipt = {
    "harness": "cbv2-allocator-memory-harness",
    "unit": "W2-77",
    "metadata": {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "branch": branch,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    },
    "comparison": comparison,
    "arms": {"off": off, "on": on},
}
Path(out_path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(json.dumps(comparison, indent=2, sort_keys=True))
PY
echo "wrote $OUT"
