# Qwen4 prompt-window router fusion (opt-in)

Last updated: 2026-12-16.

`DARKBLOOM_QWEN4_ROUTER_PREFILL=1` extends the existing exact
`Qwen4ExpFusedRouter` kernel (`qwen4_a3b_softmax_top8_bf16_exact`) to
prompt-window rows wider than its 16-row decode lane at the A3B E256/K8
router geometry. The parent prompt-window router runs
`MLX.softmax(gate(x), axis: -1, precise: true)` followed by the stock
`argPartition` / slice / `takeAlong` / sum / divide route
(`qwen35A3BStockRoute`). The opt-in takes the fused precise softmax and
row-owned top-8 finalizer in one launch instead.

## Dispatch sites and scope

- `Qwen4ExpPrefillRouter.route(_:)` in
  `Libraries/MLXLLM/Models/Qwen4ExpDecodeRouting.swift` is the prompt-window
  entry. It calls `Qwen4ExpFusedRouter.applyPrefill`, which requires the
  main `DARKBLOOM_QWEN4_FUSED_ROUTER` switch on, `DARKBLOOM_QWEN4_ROUTER_PREFILL`
  set to `1` after trimming whitespace and lowercasing, and a single-request
  BF16 shape `[1, rows, 256]` with `rows > 16`; otherwise it returns nil and
  the parent precise softmax plus stock route runs byte for byte.
- `Qwen4ExpSparseMoePrefill.apply` (A3B prompt windows, `T > 32` on the
  default path) calls `Qwen4ExpPrefillRouter.route(block.gate(x))` for its
  `moe.router` substage, so the default A3B prefill router takes the opt-in.
- `Qwen35SparseMoeBlock.forwardBody` already calls
  `Qwen4ExpFusedRouter.apply(gates)` for Qwen4 E256/K8 blocks. With the
  opt-in on, `apply` accepts single-request prompt windows `[1, rows, 256]`
  wider than 16 as well, so wider prefill windows that do not take
  `Qwen4ExpSparseMoePrefill` (for example rows 17...32 or fallback dispatch)
  also use the fused launch. Decode, batched decode, MTP verify and
  multi-row cohort-verify windows (`[B > 1, S, 256]`, including `B * S > 16`),
  Flash-Next E512/K10, non-BF16 rows and non-Qwen4 models keep the parent
  path.

## Exactness

The kernel source is unchanged. It reproduces the stock route per row:

- `block_softmax_precise` over a 256-wide row (64 threads, four values a
  lane in float, `fast::exp`, two SIMD reductions, BF16 rounding and
  `1 / sum`), written to threadgroup memory;
- top-8 selection by `(probability desc, expert id desc)` (MLX
  `argPartition` stable order), BF16 denominator summed from the lowest to
  the highest ranked probability, and BF16 normalized scores;
- ids and scores are bit-identical; ids are uint32 from the kernel (MLX
  routing accepts uint32) and scores are BF16. Tokens are identical.

No arithmetic, reduction order, dtype of stored state or cache/checkpoint
identity changes. The switch is not part of cache identity.

## Rollback

Unset `DARKBLOOM_QWEN4_ROUTER_PREFILL` (or set any value whose trimmed,
lowercased form is not `1`): `prefillEnabled` is false, `applyPrefill`
returns nil before any kernel launch, `apply` rejects wide single-request
rows, and
`Qwen4ExpPrefillRouter.route` builds the parent `softmax` and
`qwen35A3BStockRoute` ops. `DARKBLOOM_QWEN4_FUSED_ROUTER=0` also keeps the
parent route. `Qwen4ExpFusedRouter.prefillCallCount()` stays zero with the
switch off.

## Verification and measurement plan

- Swift Testing suite: `Tests/MLXLMTests/Qwen4PrefillRouterTests.swift`
  (GPU; needs the staged Metal library and a GPU-capable runner).
  - switch parsing (trimmed, lowercased `1` only; other case/whitespace
    variants stay off);
  - default-off parent parity, `apply` wide-row nil and zero feature-ran
    counter;
  - wide-row parity through 4,096 rows: quarter-grid tie logits at
    magnitudes 0.05/1/4/30, constant rows, boundary ties, shape and
    counter checks through `Qwen4ExpPrefillRouter.route`;
  - multi-row shapes `[B > 1, S, 256]`, non-BF16 and wrong-last-dim inputs
    keep the parent path under the opt-in;
  - decode-lane waterlines 1...16 unchanged and prefill flag does not count
    them; main kill switch restores the parent route;
  - source dispatch guard for `Qwen4ExpSparseMoePrefill` and
    `Qwen35SparseMoeBlock`.
- Qualification (unrun; requires assigned M5 hardware and GPU custody):
  run the suite plus `Qwen4KillSwitchDocTests` on M5 Ultra/M5 Max with
  `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`; exactness: greedy and sampled
  fixed-seed prompts, plain vs MTP, B=1...4, delayed arrivals, restored
  prefixes, 256K, default off vs `DARKBLOOM_QWEN4_ROUTER_PREFILL=1` must
  reproduce parent tokens; assert `Qwen4ExpFusedRouter.prefillCallCount()`
  > 0 on the opt-in arm.
- Speed plan (unrun): ABBA/interleaved same host and weights, at least two
  runs per cell, prefill 4K to 300K with taper and peak memory, 2,048-token
  prompt chunks on M5 Ultra; measure total prefill ms and isolate the
  `moe.router` substage with `DARKBLOOM_QWEN4_PREFILL_PROFILE=1`. Expected
  win is bounded to the router substage (one launch vs softmax plus stock
  route per MoE layer per chunk); attention/indexer and expert GEMM compute
  are unchanged. Do not claim a model-level throughput gain until the M5
  ABBA run passes.
- Provider forwarding: the key is SDK-only and unwired; `d-inference`
  LaunchAgent forwarding is a follow-up after qualification.

## Lab evidence (M3 Ultra, Python MLX 0.32.0.dev)

Python MLX `fast.metal_kernel` extraction of the exact kernel source from
`Qwen4ExpDecodeRouting.swift` validated on the M3 Ultra GPU on 2026-12-16:
67/67 parity cases matched `mx.softmax(..., precise=True)` plus
`argpartition` / `take_along_axis` / sum / divide (ids equal, BF16 score bits
equal). Rows 1, 16, 17, 18, 31, 32, 33, 64, 128, 257, 512, 1,024, 2,048 at
magnitudes 0.05/1/4/30, plus constant, boundary-tie and one-hot rows. Rough
single-host median timing (20 trials, synchronized; noisy, lab only, not a
qualification or model-level claim):

| rows | fused ms | stock ms | stock/fused |
|---:|---:|---:|---:|
| 32 | 0.7214 | 0.8539 | 1.18x |
| 64 | 0.4508 | 0.5486 | 1.22x |
| 128 | 0.4489 | 0.5364 | 1.20x |
| 512 | 0.4496 | 0.4773 | 1.06x |
| 1,024 | 0.4707 | 0.5330 | 1.13x |

Swift build/tests, staged metallib, real-model parity, M5 Ultra/Max ABBA and
provider forwarding remain **UNRUN** on this device.
