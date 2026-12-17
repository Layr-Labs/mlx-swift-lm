#!/usr/bin/env bash
# Compile and run the deterministic CBv2 allocator cache/graph memory proof.
# CPU-only: it compiles the production proof module with Foundation and runs no
# MLX/Metal work. GPU-lane live receipts come from the XCTest suite instead.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
usage() {
    echo "usage: run.sh [<receipt.json> | --output <receipt.json> | --verify <receipt.json>]" >&2
    exit 64
}

mode="stdout"
output_path=""
verify_path=""
if [[ $# -eq 0 ]]; then
    mode="stdout"
elif [[ $# -eq 1 && "$1" != --* ]]; then
    mode="output"
    output_path="$1"
elif [[ $# -eq 2 && "$1" == "--output" && -n "$2" && "$2" != --* ]]; then
    mode="output"
    output_path="$2"
elif [[ $# -eq 2 && "$1" == "--verify" && -n "$2" && "$2" != --* ]]; then
    mode="verify"
    verify_path="$2"
elif [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    usage
else
    usage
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

case "$mode" in
stdout)
    "$scratch/allocator-graph-memory-proof"
    ;;
output)
    "$scratch/allocator-graph-memory-proof" --output "$output_path"
    ;;
verify)
    "$scratch/allocator-graph-memory-proof" --verify "$verify_path"
    ;;
*)
    usage
    ;;
esac
