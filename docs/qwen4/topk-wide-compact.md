# Qwen4 wide compact legacy top-512 (opt-in)

Last updated: 2026-12-16.

`DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT=1` lets
`Qwen4ExpNativeIndexer.topKIndices` (`v2: false`, the parent/legacy selector
order used by Qwen4 prompt chunks and non-V2 decode/verify selection) run
`Qwen4ExpTopKWideCompact.kernel` for rows up to 8,192 blocks (32K tokens at
compression ratio 4). The kernel runs the existing 1,024-thread coalesced
stride-1 3-pass 11-bit radix top-512 source shared with the decode selector
(`qwen4WideAscendingTopKSource`), caches keys in registers for at most eight
blocks per thread (one score-row read instead of the parent compact kernel's
four), and runs the existing in-threadgroup ascending bitonic sort. Its output
store reverses the sorted array to preserve the parent kernel's strictly
descending uint32 block order.

## Exactness and scope

- Selected set: identical threshold, candidate gather, and `(key desc, index
  desc)` tie rule as `qwen4LegacyTopKCompactKernel` and the canonical
  `qwen4LegacyTopKKernel`. Output arrays are bit-identical, including order.
- Dispatch: `Qwen4ExpTopKWideCompact.applies(columns:v2:compact:)` requires
  exact `1`, `v2 == false`, `compactTopKEnabled()` and
  `columns <= 8,192`. V2 selection, canonical/compact-off rollback, and wider
  rows keep their parent kernels; `Qwen4ExpTopKWideCompact.kernel` is lazily
  initialized only when the opt-in arm is taken.
- No numeric change: no new arithmetic or reduction order. Tokens are
  identical.
- No cache/checkpoint identity change. No provider source change; the key is
  SDK-only and must not be forwarded until qualified.

## Rollback

Unset `DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT` (or set anything other than
exact `1`): `applies` returns false, `topKIndices` takes its parent dispatch
byte for byte, and no wide kernel call is made. `Qwen4ExpTopKWideCompactInvocation`
stays zero. `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0` keeps the canonical parent.

## Verification

- Unit/parity test file: `Tests/MLXLMTests/Qwen4TopKWideCompactTests.swift`.
- CPU switch test: `Qwen4TopKWideCompactTests.switchIsExactOneOptIn`.
- GPU parity (needs `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` on the device):
  parent vs wide raw uint32 arrays, host-order oracle, strictly descending
  order, flag-off/compact-off/V2 counter checks, decode-selection parity.
- Opt-in bench: set `DARKBLOOM_QWEN4_TOPK_BENCH=1` (optionally
  `DARKBLOOM_QWEN4_TOPK_BATCH=64`) and run the bench test; it prints
  `[qwen4-topk-wide-compact] arm=... rows=... columns=... ms_per_call=...`.
- M5 Ultra / M5 Max hardware parity, ABBA, and qualification are **UNRUN** on
  this M3 Ultra host; M3/M-series local results are lab evidence only and
  must not be reported as M5 numbers. One GPU job at a time; stage a
  source-matched `mlx.metallib` for SwiftPM test runs.
