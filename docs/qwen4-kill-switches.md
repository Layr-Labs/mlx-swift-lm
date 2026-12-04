# Qwen4 kill switches

Every behaviour change for Qwen4-35B-A3B (`qwen4_moe`, `qwen4_moe_text`)
has a process environment switch, apart from the two listed under "Changes
without a switch". This page lists the switches, together with the
switches added alongside them that also reach Flash-Next (`qwen4_exp`) or
other models. Switches that predate the A3B work (the Flash-Next stack's
`DARKBLOOM_QWEN4_QSA_*`, `_GATHER_QMM`, `_AFFINE_QMV`, `_HC_HYBRID`, ...)
are not repeated here; they govern the A3B path in the same way.

How the switches are read:

- Once per process, at first use, through `Qwen4ExpEnvironment.snapshot` or
  a `static let`. Set them in the provider process's environment before the
  first model load. The exceptions are `DARKBLOOM_QWEN4_PLE_RESIDENCY`,
  which is read at each model load, and the provider's
  `DARKBLOOM_QWEN4_VIDEO_BUDGET`, which is read per request.
- A provider must carry the variable into its serving process. An installed
  service writes only an allowlist of variables into its launchd plist, and
  a provider may treat any `DARKBLOOM_QWEN4_*` / `DARKBLOOM_CBV2_*` variable
  as a runtime override that disables its reviewed serving profiles. See the
  provider's configuration reference.
- Release builds honour every switch here except the ones marked
  **DEBUG-only** and the non-exact opt-ins (`QSA_NAX`, `QSA_INDEXER_NAX`,
  `GDN_PIPELINED`). Release builds refuse those unless compiled with
  `-DDARKBLOOM_QWEN4_ALLOW_INEXACT`, and log one line per refused flag.

Accepted values (the **Accepts** column):

| code | meaning |
|---|---|
| `off` | `0`, `false`, `no`, `off` (trimmed, any case) turn it off; anything else keeps the default |
| **`exact 0`** | only the exact string `0` turns it off; **`false`, `off` and `no` leave it on** |
| `on` | `1`, `true`, `yes`, `on` (trimmed, any case) turn it on |
| `exact 1` | only the exact string `1` turns it on |
| `tri` | an `on` word forces it on and an `off` word forces it off, for every Qwen4 target; anything else keeps the model's default |

**Reach**: `A3B` = only `qwen4_moe` targets, or only their geometry (E256/K8,
hidden 2048) or exact multirow. `Qwen4` = every Qwen4 model whose shapes pass
the eligibility guards, Flash-Next included. Every `Qwen4` kernel switch
below claims the bits of the launches it replaces, pinned by kernel tests;
the Flash-Next exactness gate (plain == MTP == reference) is their
end-to-end check.

## Exact multirow and batching

| switch | default | turning it off restores | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_MULTIROW` | on for `qwen4_moe`, off otherwise | one row per step for every Qwen4 target | `off` | A3B |
| `DARKBLOOM_QWEN4_MULTIROW_BANK` | on | dense rows attend row by row through their views | `off` | A3B multirow |
| `DARKBLOOM_QWEN4_MULTIROW_DENSE` | on | per-row rotary and index-query math | `off` | A3B multirow |
| `DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC` | on | multirow steps evaluated once at the end | **`exact 0`** | A3B multirow |
| `DARKBLOOM_QWEN4_COMPANY_INVARIANT_PREFILL` | on | the earlier prompt partition (a lone request's 2,048-token solo stripe, plain chunks beside others) | `off` | A3B multirow |
| `DARKBLOOM_QWEN4_ROUTER_WIDE` | on | one router projection per row vector | `off` | multirow (A3B; Flash-Next only with `DARKBLOOM_QWEN4_BATCHED_QSA=1`) |
| `DARKBLOOM_QWEN4_QMV_INTERLEAVE` | on | multirow QMV on the row-major grid | `off` | multirow |
| `DARKBLOOM_QWEN4_GDN_ROW_BATCH` | on | each step concatenates the rows' recurrent states | `off` | Qwen4 GDN with several rows |
| `DARKBLOOM_CBV2_PAGED_SHARED_ROW_TRANSFERS` | on | one K/V write and one gather per row (decode and cohort verify) | `off` | generic CBv2 paged layer; today only Qwen4 sparse-attention rows qualify |

## MTP

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_MTP_COHORTS` | on (exact multirow) | off: one speculating row; multirow plans decode target-only | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_ROW_WIDTHS` | on | off: one common committed width | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS` | on | off: drafts row by row | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY` | on (exact multirow) | off: seed steps instead of chained depth-zero decode | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY` | on for `qwen4_moe`, off for Flash-Next | forces copied-context drafts on or off | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES` | off | `1`: copied-draft rounds count as depth-cost samples again (the behaviour before they were excluded) | `on` | Qwen4 targets with context copy |
| `DARKBLOOM_QWEN4_MTP_D3_BUMP` | off for `qwen4_moe` (a fully accepted two-draft round does not raise the third draft's estimate), on for Flash-Next | `1` restores the bump; `0` removes it | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_COST_REFRESH` | on for `qwen4_moe`, off for Flash-Next | forces cost refresh; tokens unaffected | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_PRIME_TOKENS` | 4,096 for `qwen4_moe`, whole history for Flash-Next | `n` ≥ 0 trusted pairs; `0` = the whole history | integer | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB` | a tiered head prefix for `qwen4_moe`, off for Flash-Next | `off`: the whole head; `n` ≥ 1024: one prefix (drafts only) | `off` or integer | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL` | on for `qwen4_moe` | off: a round's first draft step scores the whole head | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN_MTP_MAX_DRAFT` | 3 for `qwen4_moe`, 4 for Flash-Next | `1...5` draft tokens | integer | **also the Qwen 3.5/3.6 MTP** |
| `DARKBLOOM_QWEN4_MTP_CB_OPS` | 400 dispatches per command buffer | `0` or less: MLX's defaults | integer | Qwen4 |
| `DARKBLOOM_QWEN4_MTP_ROUND_LOG` | off | `1`: one stderr line per round with its token ids. **DEBUG-only**: a release build refuses it with one stderr line | `exact 1` | diagnostic |
| `DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE` (`_WARMUP` 8, `_INTERVAL` 16) | off | `1`: draft-step timing; `stages`: also synchronized per-stage samples | `1` / `stages` | diagnostic |

## Decode and verify kernels

Each fold or kernel reproduces the bits of the launches it replaces. Turning
it off restores those launches.

| switch | default | accepts | reach |
|---|---|---|---|
| `DARKBLOOM_QWEN4_DECODE_CB_OPS` | 400 dispatches per command buffer (`0` or less: MLX's defaults) | integer | Qwen4 |
| `DARKBLOOM_QWEN4_ROW_OWNED_ROUTER` | on | `off` | A3B (E256/K8) |
| `DARKBLOOM_QWEN4_FUSED_ROUTER` | on | `off` | A3B (E256/K8) |
| `DARKBLOOM_QWEN4_ROUTER_GEMV` | on | **`exact 0`** | Qwen4 (dense BF16 routers under 4,096 outputs) |
| `DARKBLOOM_QWEN4_MOE_DECODE_FOLDS` | on (all MoE folds) | `off` | A3B bank, 1-7 rows |
| `DARKBLOOM_QWEN4_MOE_FOLD_FRONT`, `_COMBINE`, `_TAIL`, `_ROUTED`, `_ROUTER` | on | **`exact 0`** | A3B |
| `DARKBLOOM_QWEN4_MOE_FRONT_SPLIT` | on | **`exact 0`** | A3B |
| `DARKBLOOM_QWEN4_MOE_TAIL_PARALLEL` | on | **`exact 0`** | A3B |
| `DARKBLOOM_QWEN4_SHARED_SWIGLU` | on | `off` | Qwen4 (every Qwen4 MLP) |
| `DARKBLOOM_QWEN4_COMPILED_MOE` | on where compiled decode is supported | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_COMPILED_GDN` | on where compiled decode is supported | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_FUSED_CONV` | on | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_FUSED_QK` | on | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_FUSED_NORM` | on (verified GPU families) | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_FUSED_GATES` | on | **`exact 0`** | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_FUSED_STEP` | on (decode and verify) | **`exact 0`** | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_FUSED_VERIFY` | on (verify windows) | **`exact 0`** | Qwen4 |
| `DARKBLOOM_QWEN4_RMSNORM_KERNEL` | on | **`exact 0`** | Qwen4 |
| `DARKBLOOM_QWEN4_QSA_QK_KERNEL` | on | **`exact 0`** | Qwen4 |
| `DARKBLOOM_QWEN4_INDEX_QUERY_KERNEL` | on | **`exact 0`** | Qwen4 |
| `DARKBLOOM_QWEN4_QSA_PROJECTION_FOLD` | on | **`exact 0`** | Qwen4 |
| `DARKBLOOM_QWEN4_VERIFY_CAUSAL_SDPA` | on (verify windows under 1,024 keys) | `off` | Qwen4 sparse-attention layers (generic paged code) |
| `DARKBLOOM_QWEN4_QMV_KSPLIT` | on | **`exact 0`** | Qwen4 rows of K 4096 (8-bit) / 8192 (4-bit) |
| `DARKBLOOM_QWEN4_QMV_TOKEN_MINOR` | on | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_QMV_TOKEN_GROUPED` | on | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_QMV_MULTI_TOKEN` | **off** (experimental) | `on` | opt-in |
| `DARKBLOOM_QWEN4_HC_FUSED` | on | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_HC_TWO_LAUNCH` | on | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_HC_TOKEN_GROUPED` | on | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_HC_FUSE_RESIDUAL` | on (attention fold and deferred MLP injection) | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY` | 1 (unchanged) | integer ≥ 1 | Qwen4 |
| `DARKBLOOM_QWEN4_STAGE_REPEAT` | unset (bench diagnostic: `<stage>:<k>` repeats a stage) | `stage:k`, k ≥ 2 | diagnostic |
| `DARKBLOOM_QWEN4_DECODE_PROFILE_MAX_ROWS` | 1 | integer ≥ 1 | diagnostic |

## Prefill

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_HC_PREFILL` | on | off: canonical prefill mixer | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_HC_PREFILL_NAX` | on (GPUs with Neural Accelerators) | off: canonical up projection | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_QSA_PREFILL_STRIDED_KV` | on | off: each tile copies the packed KV | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR` | auto (armed while one layer's mirror fits 1/80 of memory) | an `on` word: always; an `off` word: never | `on` / `off` | Qwen4 |
| `DARKBLOOM_QWEN4_A3B_PREFILL_TILES` | **off** | **inverted polarity: `1` restores** the earlier expert tiles for A3B prefill | `exact 1` | A3B |
| `DARKBLOOM_QWEN4_GDN_VALUE_BLOCK` | 32 | `8` / `16` value rows per threadgroup (the same bits) | `8`, `16` | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_PREFILL_FOLD` | on | off: prompt windows keep the separate conv/SiLU and L2 q/k/gates launches | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_QSA_ONE_WARP` | on | off: GQA 8 prefill tiles on more than one simdgroup | `off` | Qwen4 (GQA 8) |
| `DARKBLOOM_QWEN4_GDN_DEFER_Y` | **off** | `on`: each step's y reduction runs during the next step (the same bits) | `on` | opt-in |
| `DARKBLOOM_QWEN4_QSA_NAX` | **off** | `on`: tensor-unit sparse attention. **Not bit-exact** (last BF16 bit). **Refused by release builds** unless they are compiled with `-DDARKBLOOM_QWEN4_ALLOW_INEXACT` | `on` | opt-in |
| `DARKBLOOM_QWEN4_QSA_INDEXER_NAX` | **off** | `on`: tensor-unit indexer scores for prefill tiles. **Not bit-exact**; refused by release builds as above | `on` | opt-in |
| `DARKBLOOM_QWEN4_GDN_PIPELINED` | **off** | `on`: oMLX's software-pipelined GDN prefill kernel. **Not bit-exact** (fp32 summation order); refused by release builds as above | `on` | opt-in |
| `DARKBLOOM_QWEN4_PREFILL_PROFILE` | off | `1`: synchronized per-stage samples | `exact 1` | diagnostic |

## PLE, logits, server

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_PLE_RESIDENCY` | `qwen4_moe` memory, Flash-Next SSD | the n-gram table's residency for every Qwen4 type (wins over `DARKBLOOM_QWEN4_PLE_SSD_OFFLOAD`) | `memory`/`resident`, `ssd`/`mmap` | Qwen4 (read at each load) |
| `DARKBLOOM_QWEN4_PLE_GPU_GATHER` | on | off: the resident gather reads the n-gram ids on the host | `off` | resident tables |
| `DARKBLOOM_QWEN4_PLE_MADVISE` | on | off: no `MADV_RANDOM` / `MADV_WILLNEED` on SSD rows | `off` | SSD tables (Flash-Next's default) |
| `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK` | on | off: the reserved slots are not masked | `off` | A3B (vocabulary 248,320) |
| `DARKBLOOM_RESPONSES_TEXT_FORMAT` | on | off: Responses `text.format` is ignored | `off` | **every model** (MLXLMServer) |

## Shared with the Qwen 3.5/3.6 family

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN_GDN_FROZEN_TREE_WALK` | off | `on`: the fused GDN input projection's frozen check walks the layer's trainable parameters again, instead of reading each projection's `noGrad` set | `on` | **every Qwen 3.5/3.6 and Qwen4 GDN layer** |
| `DARKBLOOM_QWEN_MTP_MAX_DRAFT`, `_SERIAL`, `_DOUBLE_FORWARD`, `_SHORTLIST` | per family | read by both the Qwen 3.5/3.6 and the Qwen4 MTP assistants | integer / `on` | both families |

## Changes without a switch

Accepted as they are:

- `bf6a2bdf` (PLE): the resident n-gram table is evaluated once at bind, and
  the VLM keeps one initializer. This is load-time work; outputs are the
  same.
- Provider: `qwen4_moe` templates always use Transformers' filters. The
  model has no earlier behaviour to restore.

Qwen4-35B-A3B support itself (the native kernels serving the A3B geometry,
qualification, the tokenizer and template) is new behaviour. Each kernel
family stays under its earlier Flash-Next switch.

## Follow-ups

- **One parser for every switch.** Make `0`, `false`, `no` and `off` turn
  every kill switch off, and give the opt-ins the matching `1`, `true`,
  `yes` and `on`. Today the 17 SDK switches marked **`exact 0`** above (and
  the provider's `DARKBLOOM_QWEN4_VIDEO_BUDGET`) ignore `false` and `off`.
  `A3B_PREFILL_TILES`, `MTP_ROUND_LOG` and `PREFILL_PROFILE` accept only an
  exact `1`. `A3B_PREFILL_TILES` should also get the kill-switch polarity.
- **Test overrides for the static switches.** These are fixed at first read,
  and no test exercises their off path: `MTP_COHORTS`, `MTP_ROW_WIDTHS`,
  `MTP_COHORT_DRAFTS`, `MTP_ORDINARY_HISTORY`, `MTP_COPY_ROUNDS_AS_SAMPLES`,
  `MULTIROW_BANK`, `MULTIROW_DENSE`, `CBV2_PAGED_SHARED_ROW_TRANSFERS`,
  `A3B_PREFILL_TILES`, the `MTP_CONTEXT_COPY` override and
  `RESPONSES_TEXT_FORMAT`. Each needs a task-local override (as the kernel
  folds have) and a test of the off path.
- **Names.** The Qwen 3.5 `DARKBLOOM_QWEN_MTP_COHORT_DRAFTS` / `_ROW_WIDTHS` /
  `_MAX_BATCH` sit next to Qwen4's `DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS` /
  `_ROW_WIDTHS` / `_COHORTS`. The first family does not reach Qwen4, while
  `DARKBLOOM_QWEN_MTP_MAX_DRAFT` / `_SERIAL` / `_DOUBLE_FORWARD` /
  `_SHORTLIST` reach both. Two more mismatches:
  `DARKBLOOM_CBV2_PAGED_SHARED_ROW_TRANSFERS` serves a Qwen4 path, and
  `DARKBLOOM_QWEN4_VERIFY_CAUSAL_SDPA` lives in generic paged code.
