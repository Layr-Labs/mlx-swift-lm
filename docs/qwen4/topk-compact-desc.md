# Qwen4 compact descending legacy top-512 (opt-in)

Last updated: 2026-12-16.

`DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC=1` lets
`Qwen4ExpNativeIndexer.topKIndices` (`v2: false`, the parent/legacy selector
order used by Qwen4 prompt chunks and non-V2 decode/verify selection) run
`Qwen4ExpTopKCompactDesc.kernel` for any row of at least 512 blocks. The
kernel shares the 256-thread coalesced stride-1 3-pass 11-bit radix source of
the V2 compact selector (`Qwen4ExpIndexerTopKSources.compactV2`), including its
candidate cache and tie-split gather fallback, so the common path reads each
score row 3 times instead of the parent compact kernel's 4. Its output store
reverses the ascending bitonic-sorted block IDs, preserving the parent
kernel's strictly descending uint32 order.

## Exactness and scope

- Selected set: identical threshold, candidate gather, and `(key desc, index
  desc)` tie rule as `qwen4LegacyTopKCompactKernel` and the canonical
  `qwen4LegacyTopKKernel`. Output arrays are bit-identical, including order.
- Dispatch: `Qwen4ExpTopKCompactDesc.applies(columns:v2:compact:)` requires
  exact `1`, `v2 == false`, `compactTopKEnabled()` and `columns >= 512`. V2
  selection, canonical/compact-off rollback, and shorter rows keep their
  parent kernels; `Qwen4ExpTopKCompactDesc.kernel` is lazily initialized only
  when the opt-in arm is taken.
- No numeric change: no new arithmetic or reduction order. Tokens are
  identical.
- No cache/checkpoint identity change. No provider source change; the key is
  SDK-only and must not be forwarded until qualified.

## Rollback

Unset `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC` (or set anything other than
exact `1`): `applies` returns false, `topKIndices` takes its parent dispatch
byte for byte, and no new kernel call is made.
`Qwen4ExpTopKCompactDescInvocation` stays zero.
`DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0` keeps the canonical parent.

## Verification

- Unit/parity test file: `Tests/MLXLMTests/Qwen4TopKCompactDescTests.swift`.
- CPU switch test: `Qwen4TopKCompactDescTests.switchIsExactOneOptIn`.
- GPU parity (needs `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` on the device):
  parent vs compact-desc raw uint32 arrays, host-order oracle, strictly
  descending order, flag-off/compact-off/V2 counter checks, decode-selection
  parity, over rows of 512 through 32,768 blocks including ties, constants,
  specials, masked rows, and odd tails.
- Opt-in bench: set `DARKBLOOM_QWEN4_TOPK_BENCH=1` (optionally
  `DARKBLOOM_QWEN4_TOPK_BATCH=64`) and run the bench test; it prints
  `[qwen4-topk-compact-desc] arm=... rows=... columns=... ms_per_call=...`.
- M5 Ultra / M5 Max hardware parity, ABBA, and qualification are **UNRUN** on
  this M3 Ultra host; M3/M-series local results are lab evidence only and
  must not be reported as M5 numbers. One GPU job at a time; stage a
  source-matched `mlx.metallib` for SwiftPM test runs.

## Lab evidence (M3 Ultra, Python MLX 0.32.0.dev)

Python MLX fast-kernel extraction of the exact parent compact source and the
reversed-output transform validated on the M3 Ultra GPU on 2026-12-16:
45/45 parity cases matched the parent byte for byte (random, all-zero,
few-integer, top-tie, and end-tie rows at 512 through 32,768 columns; rows 4)
and both outputs were strictly descending. Median timing over 6 alternating
trials of 150 launches per arm:

| rows | columns | parent ms | compact-desc ms | parent/desc |
|---:|---:|---:|---:|---:|
| 1 | 2,048 | 0.0086 | 0.0073 | 1.18x |
| 1 | 8,192 | 0.0067 | 0.0078 | 0.87x |
| 8 | 16,384 | 0.0116 | 0.0088 | 1.32x |
| 8 | 32,768 | 0.0156 | 0.0124 | 1.25x |
| 64 | 8,192 | 0.0214 | 0.0163 | 1.31x |
| 64 | 16,384 | 0.0275 | 0.0213 | 1.29x |
| 64 | 32,768 | 0.0480 | 0.0344 | 1.39x |

Timings are microsecond-scale and noisy; single-row decode cells were mixed
and prefill-sized rows favoured the compact-desc arm. This is lab evidence on
M3 Ultra only, not a production throughput claim. Swift unit/GPU tests and M5
qualification remain UNRUN.
