# Qwen4 Flash-Next grouped MoE prefill

`DARKBLOOM_QWEN4_MOE_PREFILL_GROUPED=1` (trimmed, lowercased, exact `1`) is an
SDK-only, default-off opt-in for Qwen4 Flash-Next (`qwen4_exp` / `qwen4_exp_text`,
512 experts, top-10, hidden 2560, expert width 640) prompt windows of 205 or more
tokens. With the switch unset or any other value, `apply` returns nil immediately
after the switch check (a TaskLocal override or the one-time environment snapshot):
no route group, tile kernel, header build, precheck or self-check runs, and the
shared `Qwen35SparseMoeBlock` MLX graph is unchanged byte for byte.

## Dispatch and geometry

`Qwen4ExpMoEGroupedPrefill.apply` is placed after the A3B-only
`Qwen4ExpSparseMoePrefill.apply` at both Qwen4 decoder-layer MoE call sites
(`Qwen4ExpDecoderLayer.callAsFunction` and `routedMLP`). It returns nil unless:

- `x` is `[1, T, 2560]` BF16 with `T * 10 >= 2048` (T >= 205), the
  `Qwen4ExpGatherQMM` tile floor;
- the block is the qualified Flash-Next geometry (`numExperts == 512`,
  `topK == 10`, `normTopkProb`, fused gate/up, fused 4-bit g64 affine expert
  banks `gate_up [512, 1280, 2560/8]` and `down [512, 2560, 640/8]`, BF16
  scales and biases);
- the default device is the GPU, `Qwen4ExpGatherQMM`, `Qwen4WeightedExpertUnsort`,
  `Qwen4ExpFusions` and the exact shared gate are enabled, no
  `SwitchGLUSortScope` override is active, and `Qwen35BatchDecodeProjection`
  does not apply.

Everything else (decode, MTP verify windows, batch/cohort rows, other models,
A3B geometry, other Flash-Next geometries, non-GPU devices or devices that fail
the GPU/fusion/compiled-decode checks, or any of the parent kill switches off)
takes the parent path unchanged. There is no explicit chip-family allowlist;
the guard checks GPU default device plus the parent fusion/compiled-decode
conditions, so adding a chip allowlist before ON qualification is still open.

## Pipeline

1. `moe.router`: `block.gate(x)` BF16 dense projection, precise softmax and the
   stock top-10 normalized route (`qwen35A3BStockRoute`), the parent's ids and
   scores.
2. `moe.route_group`: one launch (`GLM5NextMoEPrefillKernel.route` with E=512,
   K=10, BM=32, no shared rows) stable counting-sorts the `[T, 10]` assignments
   by expert (the order MLX's stable argsort gives), writes the inverse
   permutation and one height-32 `(first, expert, count, 0)` tile list shared
   by gate/up and down. No replicated `[T * K, 2560]` activation rows are
   materialized.
3. `moe.gateup`: the Qwen4 4-bit g64 affine steel tile kernel
   (`qwen4_moe_grouped_tiles_rowmap`, `BlockMMA` with the same
   `qwen4_qmm_t_i32` arithmetic and one BF16 rounding as
   `Qwen4ExpGatherQMM`'s expert tiles) reads each sorted tile row's token row
   through `order[sorted_row] / 10` directly from `x`.
4. `moe.swiglu`: `compiledSiluProduct(gate, up)`, the parent activation.
5. `moe.down`: the same grouped tile kernel on contiguous sorted activation
   rows (`qwen4_moe_grouped_tiles_contiguous`), reusing the route's tile list.
6. `moe.combine`: `weightedExpertUnsort` with the route's inverse permutation.
7. `moe.shared` / `moe.sgate` / `moe.mix`: the parent shared expert
   (`qwen4AffinePrefill`), `Qwen4ExpAffineQMM.apply` shared gate and
   `Qwen4ExpFusions.sharedExpertCombine`.

The grouped tile kernels are written to keep the parent arithmetic per
assignment, but GPU bit-exact parity against the parent `Qwen4ExpGatherQMM` path
is **UNRUN**. Until the device lane records it, treat this as a numeric opt-in:
do not mix ON and OFF in one serving canary and do not restore cache/checkpoint
state produced under one switch value with the other. This switch is not yet
wired into any cache/checkpoint identity key; that remains part of ON
qualification.

## Rollback

Unset `DARKBLOOM_QWEN4_MOE_PREFILL_GROUPED` (or set any value other than `1`)
to restore the parent path; there are no warm-ups, load-time prechecks or
self-checks under this switch, and no kernel source or header is built while it
is off. The parent `Qwen4ExpGatherQMM` kernels and all other Qwen4 switches are
unchanged.

## Qualification status

Code, Swift tests and a CPU probe are in the SDK. The CPU probe is a Swift/Python
self-consistency simulation of route groups and row-map indexing, not a Metal
oracle. GPU device tests (`DARKBLOOM_QWEN4_MOE_GROUPED_DEVICE_TESTS=1`, including
the production-geometry parent-tile parity and full-block parity tests) are
skipped in ordinary CI unless that test-only environment variable is set; the
device lane, small-geometry kernel tests, real-model/M5 ABBA qualification, and
full Swift build/typecheck are **UNRUN** until an assigned hardware lane runs
them. Keep the switch off until the lane records parent bit-exact parity,
rollback and speed evidence. Provider forwarding is not wired yet.
