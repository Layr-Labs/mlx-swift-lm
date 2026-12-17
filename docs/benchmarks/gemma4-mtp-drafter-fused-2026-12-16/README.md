# Gemma 4 MTP drafter fused norm chains

The Gemma 4 MTP assistant drafter's dense shared-KV layers ran through the
legacy decoder layer path, which never entered `Gemma4FusedNorms`. With exact
`DARKBLOOM_GEMMA4_MTP_DRAFTER_FUSED=1`, `Gemma4MTPDrafterFused` runs those
layers through `forwardFusedNorms` and folds `model.norm` into the last layer's
`feedforwardTail(next)`. Attention, the dense MLP, shared KV and masks keep
their original expressions. Unset, `0` or any value other than `1` leaves the
parent loop unchanged and runs no new check or warm-up.

| Path | Norm-chain launches per four-layer draft step |
|---|---:|
| Parent loop | 29 |
| Fused drafter path | 8 |

The 29 parent launches are the four input norms (one per layer), four
post-attention norms, eight residual adds, four pre-feed-forward norms, four
post-feed-forward norms, four layer-scalar multiplies and the final norm. The
fused path replaces each layer's tail with `attentionTailOne` and
`feedforwardTailDenseNext`; the final norm is folded into the fourth layer's
tail.

## Synthetic lab parity and timing

`scripts/gemma4_mtp_drafter_fused_lab.py` mirrors the production drafter's
geometry: hidden 256, intermediate 2048, 4 heads, 1 KV head, shared KV length
512, three sliding layers (`head_dim` 256) and one full layer (`head_dim` 512),
layer scalars, and the same attention/MLP/shared-KV inputs on both paths. It
ports the two dense kernels' source from `Gemma4FusedNorms` and runs the same
parent and fused tails through Python MLX.

| dtype | batch | exact output bytes (parent vs fused) |
|---|---:|---|
| float32 | 1 | 1/1 |
| float32 | 2 | 1/1 |
| float32 | 4 | 1/1 |
| float16 | 1 | 1/1 |
| float16 | 2 | 1/1 |
| float16 | 4 | 1/1 |
| bfloat16 | 1 | 1/1 |
| bfloat16 | 2 | 1/1 |
| bfloat16 | 4 | 1/1 |

Width 256 is a power of two, where both measured mean forms coincide; the
lab runs with `MEAN_FORM=0`. The Swift path still requires
`RMSNormMeanForm.measured` and `Gemma4FusedNorms.Readiness`'s per-width/dtype
byte check on GPU family 17.

The lab also timed one synthetic draft step in ABBA order (20 iterations per
arm). Python wall time includes host graph construction and the machine was
under heavy shared load, so those ratios were noisy and **no speedup is claimed
from this run**. The receipt is in [receipt.json](receipt.json). Swift GPU
tests, M5 hardware timing and real drafter/checkpoint model measurements remain
unrun for this revision.

## Guards and rollback

Eligibility requires: no training mode; final norm is a plain `RMSNorm` with
the config epsilon and activation dtype; non-empty layers with matching
`layerTypes`; rows `[B, L, H]` with `B > 0` and `1 <= L <= 16`; every layer
`full_attention` or `sliding_attention`, dense (`!isMoE`), using shared KV,
passing `supportsFusedNorms`; and width at most 4096 on GPU family 17 with a
measured mean form and passing readiness. Any decline returns to the unchanged
parent loop. `Gemma4MTPDrafterFusedTests` covers the exact-`1` switch,
switch-off/no-new-code, CPU fallback, guard declines and exact output bytes.
