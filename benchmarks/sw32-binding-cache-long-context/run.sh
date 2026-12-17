#!/usr/bin/env bash
# SW-32 long-context proof harness driver.
#
# host:     Compiles the production PagedSegmentBindingCache.swift unchanged
#           against a host-only MLXArray shim, models PagedKVSegmentLayout
#           size classes + 17-segment binding batches, and emits a JSON receipt
#           of cache occupancy and host lookup vs fresh-construction timings.
#           No MLX/Metal/GPU work; safe on CPU.
# hardware: Runs the Swift long-context test suite through SwiftPM for one or
#           more token lengths (separate processes). Requires a normal SwiftPM
#           build with Metal and an assigned hardware lane/CI; do not run on a
#           running provider or without a lane.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
dir="$root/benchmarks/sw32-binding-cache-long-context"
mode=${1:-host}
shift || true

output=""
if [[ ${1:-} == "--output" ]]; then
    output=${2:?--output needs a path}
    shift 2
fi

case "$mode" in
host)
    build=$(mktemp -d "${TMPDIR:-/tmp}/sw32-harness.XXXXXX")
    trap 'rm -rf "$build"' EXIT
    xcrun swiftc -emit-module -emit-library -module-name MLX -parse-as-library \
        -emit-module-path "$build/MLX.swiftmodule" -o "$build/libMLX.dylib" \
        "$dir/MLXShim.swift"
    xcrun swiftc -O -parse-as-library -I "$build" -L "$build" -lMLX \
        -Xlinker -rpath -Xlinker "$build" \
        -o "$build/sw32-long-context-host" \
        "$dir/Harness.swift" \
        "$root/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedSegmentBindingCache.swift"
    revision=$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)
    if [[ -n "$output" ]]; then
        "$build/sw32-long-context-host" --revision "$revision" --output "$output"
        echo "host receipt: $output"
    else
        "$build/sw32-long-context-host" --revision "$revision"
    fi
    ;;
hardware)
    contexts=("$@")
    if [[ ${#contexts[@]} -eq 0 ]]; then
        contexts=(131072 262144 524288)
    fi
    mkdir -p "${output:-.}"
    for tokens in "${contexts[@]}"; do
        log="${output:-.}/sw32-long-context-${tokens}.log"
        echo "hardware proof: tokens=$tokens log=$log"
        (
            cd "$root"
            env MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
                DARKBLOOM_SW32_LONG_CONTEXT_TOKENS="$tokens" \
                swift test --build-system native --jobs 4 --disable-automatic-resolution \
                --filter CBv2PagedSegmentBindingCacheLongContextTests
        ) 2>&1 | tee "$log"
    done
    ;;
*)
    echo "usage: $0 host [--output receipt.json] | hardware [--output log-dir] [tokens ...]" >&2
    exit 2
    ;;
esac
