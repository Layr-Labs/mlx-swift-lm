#!/usr/bin/env bash
# Compile and run the deterministic CBv2 allocator cache/graph memory proof.
# CPU-only: it compiles the production proof module with Foundation and runs no
# MLX/Metal work. GPU-lane live receipts come from the XCTest suite instead.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output_path="${1:-}"
verify_path=""
if [[ "${1:-}" == "--verify" ]]; then
    verify_path="${2:-}"
    output_path=""
fi

if command -v swiftc >/dev/null 2>&1; then
    swiftc_bin="$(command -v swiftc)"
else
    swiftc_bin="$(xcrun --find swiftc)"
fi

scratch="$(mktemp -d "${TMPDIR:-/tmp}/cbv2-allocator-graph-proof.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT

"$swiftc_bin" -O -o "$scratch/allocator-graph-memory-proof" \
    "$root/Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2AllocatorGraphMemoryProof.swift" \
    "$root/benchmarks/allocator-graph-memory-proof/main.swift"

if [[ -n "$verify_path" ]]; then
    "$scratch/allocator-graph-memory-proof" --verify "$verify_path"
elif [[ -n "$output_path" ]]; then
    "$scratch/allocator-graph-memory-proof" --output "$output_path"
else
    "$scratch/allocator-graph-memory-proof"
fi
