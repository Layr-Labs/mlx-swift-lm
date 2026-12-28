# Qwen4 kill switches

> Last updated: 2026-12-22

Every behaviour change for Qwen4-35B-A3B (`qwen4_moe`, `qwen4_moe_text`)
has a process environment switch, apart from the two listed under "Changes
without a switch". This page lists the switches, together with the
switches added alongside them that also reach Flash-Next (`qwen4_exp`) or
other models. Switches that predate the A3B work (the Flash-Next stack's
`DARKBLOOM_QWEN4_QSA_*`, `_GATHER_QMM`, `_AFFINE_QMV`, `_HC_HYBRID`, ...)
govern the A3B path in the same way; they are listed under "More switches
the SDK reads", with the lab arms and diagnostics. `Qwen4KillSwitchDocTests`
fails when a `DARKBLOOM_QWEN4_*` key quoted under `Libraries/` is missing
from this page.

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
  **DEBUG-only**. `QSA_NAX`, `QSA_INDEXER_NAX` and `GDN_PIPELINED` are on by
  default only for A3B on M5-family GPUs. An on value cannot widen that scope.
  Changed reductions can alter selected blocks, recurrent state and generated
  tokens even though decode and verification use their original arithmetic.
  Disable each with `0`/`false`/`no`/`off`.
- Paged gather tracks segment counts in expected O(1) per changed page and
  sorts IDs when membership changes. Rewind reuses a synchronized prefix;
  extension and copy-on-write still upload the entire page table.

Accepted values (the **Accepts** column):

| code | meaning |
|---|---|
| `off` | `0`, `false`, `no`, `off` (trimmed, any case) turn it off; anything else keeps the default |
| **`exact 0`** | only the exact string `0` turns it off; **`false`, `off` and `no` leave it on** |
| `on` | `1`, `true`, `yes`, `on` (trimmed, any case) turn it on |
| `exact 1` | only the exact string `1` turns it on |
| `tri` | an `on` word forces it on and an `off` word forces it off, for every Qwen4 target; anything else keeps the model's default |
| **`only 1`** | on by default; **any value but the exact string `1` turns it off** |
| **`only on`** | on by default; any value that is not an `on` word turns it off |

**Reach**: `A3B` = only `qwen4_moe` targets, or only their geometry (E256/K8,
hidden 2048) or exact multirow. `Qwen4` = every Qwen4 model whose shapes pass
the eligibility guards, Flash-Next included. Every `Qwen4` kernel switch
below claims the bits of the launches it replaces, pinned by kernel tests;
the Flash-Next exactness gate (plain == MTP == reference) is their
end-to-end check.

## CBv2 storage rollbacks

These controls operate on already configured caches. For the first three, exact `1` opts
in on any family, exact `0` rolls back, and other values use the default. Only loaded
`qwen4_moe` and `qwen4_moe_text` models on Apple M5, Pro, Max or Ultra default on.
Unknown models, standalone banks and other devices default off. The loaded model supplies
the family, never a provider cache ID or an imported manifest.

| switch | default | exact `=0` rollback |
|---|---|---|
| `DARKBLOOM_CBV2_AUX_VM_PAGES` | A3B/M5 host-zeroed paged imports with loaded QSA geometry; still requires aligned allocations | copied host zeros for auxiliary arrays; segment fills retain their separate policy |
| `DARKBLOOM_CBV2_LEAF_FIRST` | A3B/M5 hybrid banks; changes which unpinned entries survive | ordinary unpinned LRU |
| `DARKBLOOM_CBV2_MANIFEST_BOUNDS` | A3B/M5 complete stores with loaded QSA geometry; exact encoding on uncertainty | encode every candidate to measure it |
| `DARKBLOOM_CBV2_RETAIN_CACHED_PREFIX` | off; exact `1` opts indexed segmented pools into keeping idle cached pages committed within the existing shared budget and grant | invalidate idle cached pages; ordinary free backing can still park |

Only the loose unpacked manifest bound is constant in token count. Packed and tight
unpacked bounds scan all prefix tokens. Leaf-first insertion compares each same-scope
entry once (worst case entries × prefix length); victim selection scans entries once
per eviction. Removal walks the radix index to update ancestors. Shrinking a full bank
can still take quadratic total victim-selection work under the lock.

## Idle segment sizing

With retention enabled, providers call `PagedKVPoolConfig.retentionAllowance(admittedGrantBytes:segmentBytes:modelType:)`
with the SDK-selected target. `DARKBLOOM_QWEN4_RETAIN_SEGMENT_MIB` (default `512`, range `1`–`512`)
raises the per-pool allowance only for qualified A3B/M5 512 MiB pools, to at most the smaller
of this target and one quarter of the grant. `=0` or invalid restores `min(2 GiB, grant/8)`;
larger baseline allowances are never reduced. At 2 GiB a full 512 MiB fits; below that only
smaller actual allocations fit. The uplift is at most 256 MiB per pool. Explicit SDK budgets
still default to zero. Provider `DARKBLOOM_TTFT_SEGMENT_RETENTION=0` disables parking entirely.
Parked bytes remain allocator-active until reuse, idle expiry or the next pressure hook.

## Exact multirow and batching

| switch | default | turning it off restores | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_MULTIROW` | on for `qwen4_moe`, off otherwise | one row per step for every Qwen4 target | `off` | A3B |
| `DARKBLOOM_QWEN4_MULTIROW_BANK` | on | dense rows attend row by row through their views | `off` | A3B multirow |
| `DARKBLOOM_QWEN4_MULTIROW_DENSE` | on | per-row rotary and index-query math | `off` | A3B multirow |
| `DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC` | on | multirow steps evaluated once at the end | **`exact 0`** | A3B multirow |
| `DARKBLOOM_QWEN4_MULTIROW_POSITIONS` | on for an M5 Ultra, off for every other chip | off: rows with their own positions (requests with images) attend alone, a step that holds one is submitted once at the end, and a request with images drafts only while no other request runs | `tri` | A3B multirow |
| `DARKBLOOM_QWEN4_COMPANY_INVARIANT_PREFILL` | on | the earlier prompt partition (a lone request's 2,048-token solo stripe, plain chunks beside others) | `off` | A3B multirow |
| `DARKBLOOM_QWEN4_ROUTER_WIDE` | on | one router projection per row vector | `off` | multirow (A3B; Flash-Next only with `DARKBLOOM_QWEN4_BATCHED_QSA=1`) |
| `DARKBLOOM_QWEN4_QMV_INTERLEAVE` | on | multirow QMV on the row-major grid | `off` | multirow |
| `DARKBLOOM_QWEN4_GDN_ROW_BATCH` | on | each step concatenates the rows' recurrent states | `off` | Qwen4 GDN with several rows |
| `DARKBLOOM_CBV2_PAGED_SHARED_ROW_TRANSFERS` | on | one K/V write and one gather per row (decode and cohort verify) | `off` | generic CBv2 paged layer; today only Qwen4 sparse-attention rows qualify |

## MTP

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS` | off | `1`: submit every chained draft step of a stateless drafter as soon as it is built (not only step zero), overlapping the draft with target graph construction; draft graphs and emitted tokens are unchanged, only submission timing | `on` | CBv2 stateless drafters that declare `supportsEarlyDraftSubmission` (Gemma 4); stateful drafters keep their own `submitsEveryDraftStepEarly` |
| `DARKBLOOM_CBV2_MTP_WIDTH_LEARNING` | off | `1`: key adaptive/marginal depth-controller costs, conditional acceptance, committed baselines and marginal raw cost estimates by exact planned decode rows (including non-drafting neighbor rows) instead of the power-of-two bucket, so widths sharing a bucket keep separate curves; emitted tokens unchanged, fixed-depth plans unaffected | `on` | every CBv2 adaptive/marginal MTP drafter |
| `DARKBLOOM_QWEN4_MTP_COHORTS` | on (exact multirow) | off: one speculating row; multirow plans decode target-only | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_ROW_WIDTHS` | on | off: one common committed width; a cohort then folds no verify window ahead (`DARKBLOOM_QWEN4_MTP_PREFOLD` stays one-row) | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS` | on | off: drafts row by row, and a cohort folds no verify window ahead (`prefoldVerifyWindows`) | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY` | on (exact multirow) | off: seed steps instead of chained depth-zero decode | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_IMAGE_REQUESTS` | on for an M5 Ultra (exact multirow), off for every other chip | off: a request with images never drafts, and neither does any request decoding beside one | `tri` | A3B |
| `DARKBLOOM_QWEN4_MTP_IMAGE_ALONE` | off | `1`: a request with images drafts only while no other request runs, and requests beside it don't draft | `on` | A3B |
| `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY` | on for `qwen4_moe`, off for Flash-Next | forces copied-context drafts on or off | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES` | off | `1`: copied-draft rounds count as depth-cost samples again (the behaviour before they were excluded) | `on` | Qwen4 targets with context copy |
| `DARKBLOOM_QWEN4_MTP_D3_BUMP` | off for `qwen4_moe` (a fully accepted two-draft round does not raise the third draft's estimate), on for Flash-Next | `1` restores the bump; `0` removes it | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_COST_REFRESH` | on for `qwen4_moe`, off for Flash-Next | forces cost refresh; tokens unaffected | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_CHECKPOINT_GRID` | on for company-invariant A3B on M5 | `0`: parent untagged manifests and ordinary recurrent capture | `off` | A3B |
| `DARKBLOOM_QWEN4_NEAR_END_CHECKPOINT` | off | `1` plus a configured demand floor ends the crossing cell at the near-end boundary. A cut grants no grid proof: off-grid donors are not stored under authenticated capture. `0` restores whole cells. | `off` | A3B |
| `DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL` | off | `1` reads long prompts, those with more than 16,384 uncached tokens left, one after another in the order they reach the engine; `1024`...`131072` sets that size. Shorter prompts go ahead of them if the memory they need is free. A long prompt goes next after that many short tokens and keeps the last request slot. Grid cuts are unchanged; the first-token projection declines while a long prompt competes. `0` restores side-by-side reading. | `on` or integer | company-invariant grid |
| `DARKBLOOM_CBV2_ARRIVAL_ORDER_LEDGER_ROOM` | on | Asks the memory ledger what a shorter prompt really needs (`CBv2StepCapacity.canReserve`) before it goes ahead of a long one. `0`, `false`, `no` or `off` asks for the largest growth step per token instead (`hasHeadroom`), so only very small prompts of Qwen4-35B-A3B go ahead. Grid cuts are unchanged. | off word | with `DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL` |
| `DARKBLOOM_CBV2_ARRIVAL_ORDER_FIRST_TURNS` | on (`8`) | While a long prompt is read under arrival order, an answer with fewer than 64 tokens gets up to 8 decode-only steps after each prompt chunk instead of the usual one or two, so a short answer is finished early. A long prompt pays for at most one added step per 4,096 of its tokens, and the added steps end as soon as another short prompt waits. `0`, `false`, `no` or `off` turns it off, `2`...`32` sets the steps. Prompts are cut at the same places. Read once per process. | off word | with `DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL` |
| `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST` | off | `1` (or `true`, `yes`, `on`) lets a text answer write its first 200 tokens while image jobs beside it wait; `16`...`2048` sets the tokens. A job waits only after its own first 64 tokens, at most 1.5 s at a stretch, and then writes at least three times as long as it waited, so it never gives up more than a quarter of its time. It keeps its slot, memory and state, and every row computes what it computes alone. Read once per process. | off word | with `DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL` |
| `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS` | 80 ms, only with the switch above | How often waiting image jobs take part in one common step, so that their streams never stand still for longer; `50`...`1000` sets the milliseconds. Read once per process. | `0`: they wait without a break | with `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST` |
| `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_JOB_SHARE` | off | `1`...`25`: an image job waits for short answers at most this many percent of its writing time, counted since its first token. While one job has no room left, no job waits; everybody writes together as with short answers first off. Read once per process. | unset | with `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST` |
| `DARKBLOOM_CBV2_FINISHING_PROMPT_LANE_ON_GRID` | off | `1` permits a whole-cell claim, including a warm remainder that survives its reuse clamp. Claims pay reuse bytes and projected verify work. `0` restores ordinary queue order. | `off` | company-invariant grid |
| `DARKBLOOM_QWEN4_CHECKPOINT_DUAL_TIER` | on for A3B on M5 | `0`: durable-only capture and lookup when both banks exist | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_RESTORE_HOST` | on for A3B on M5 | `0`: parent empty host vocabulary and context-copy history at adoption | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_SHORT_PRIME` | on for A3B on M5 | `0`: parent 4,096 default; explicit prime count still wins | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_TAIL_V2` | on for A3B on M5 | `0`: v1 full history codec and no live trim | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_TRIM_BACKLOG` | on with v2 | `0`: retain full cold backlog until capture or replay | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_PRIME_TOKENS` | 512 for qualified A3B, 4,096 for other MoE, whole history for Flash-Next | `n` ≥ 0 trusted pairs; `0` = the whole history | integer | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB` | a tiered head prefix for `qwen4_moe`, off for Flash-Next | `off`: the whole head; `n` ≥ 1024: one prefix (drafts only) | `off` or integer | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL` | on for `qwen4_moe` | off: a round's first draft step scores the whole head | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_LIST_IDS` | 4,096 (64 with `DARKBLOOM_QWEN4_MTP_LIST_PRUNE`) | `64`: the one-block list, so a request with more committed ids past the 49,152 leading rows drafts from the head-row prefix; `n`: that cap (drafts only) | multiple of 64, at least 64 | `qwen4_moe` |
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
| `DARKBLOOM_QWEN4_HC_PREFILL_NAX` | off | `1` opts into the fused NAX up projection and tail on eligible GPUs and shapes. The affine tile retains priority. Unset or any other value keeps the canonical up projection. | `1` after trimming whitespace | Qwen4 |
| `DARKBLOOM_QWEN4_QSA_PREFILL_STRIDED_KV` | on | off: each tile copies the packed KV | `off` | Qwen4 |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR` | auto (armed while one layer's mirror fits 1/80 of memory) | an `on` word: always; an `off` word: never | `on` / `off` | Qwen4 |
| `DARKBLOOM_QWEN4_A3B_PREFILL_TILES` | **off** | **inverted polarity: `1` restores** the earlier expert tiles for A3B prefill | `exact 1` | A3B |
| `DARKBLOOM_QWEN4_GDN_VALUE_BLOCK` | 32 | `8` / `16` value rows per threadgroup (the same bits) | `8`, `16` | Qwen4 |
| `DARKBLOOM_QWEN4_GDN_PREFILL_FOLD` | not in the SDK (dropped before merge) | no SDK code reads it; setting it changes nothing (the provider's forwarding pin lists it as inert) | — | Qwen4 |
| `DARKBLOOM_QWEN4_QSA_ONE_WARP` | not in the SDK (dropped before merge) | no SDK code reads it; setting it changes nothing (the provider's forwarding pin lists it as inert) | — | Qwen4 (GQA 8) |
| `DARKBLOOM_QWEN4_GDN_DEFER_Y` | **off** | `on`: each step's y reduction runs during the next step (the same bits) | `on` | opt-in |
| `DARKBLOOM_QWEN4_QSA_NAX` | on (M5 NAX, >16 rows, two KV heads, compression 4) | off: legacy sparse attention | `off` | A3B |
| `DARKBLOOM_QWEN4_QSA_INDEXER_NAX` | on (M5 NAX, ≥32 rows, ratio 4) | off: legacy MMA indexer | `off` | A3B |
| `DARKBLOOM_QWEN4_GDN_PIPELINED` | on (M5, unmasked T ≥64) | off: packed/blocked Kahan GDN | `off` | A3B |
| `DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB` | 512 only for unquantized M5 A3B pools passing `modelType` to `segmented`, nominal length ≥32,768 and grant ≥512 MiB; otherwise 64 | 64 restores smaller segments; 512 cannot bypass eligibility. Larger segments can retain more memory after turnover. | 64 or 512 | A3B |
| `DARKBLOOM_QWEN4_HC_PREFILL_DOWN_WIDE` | on on an M5 Ultra; other M5 chips: `1` | off: the mixer's down and injection run as two launches at 449 to 480 and 513 to 2,048 rows (the same bits) | `off` | A3B |
| `DARKBLOOM_QWEN4_SHARED_GATE_UP_WIDE` | on on an M5 Ultra; other M5 chips: `1` | off: the shared expert's gate, up and SwiGLU run separately at 513 to 1,024 rows (the same bits) | `off` | A3B |
| `DARKBLOOM_QWEN4_GDN_WIDE_GATED_NORM` | on on an M5 Ultra; other M5 chips: `1` | off: the GDN's output norm and its gate run as two launches at 481 to 2,048 rows (the same bits) | `off` | A3B |
| `DARKBLOOM_QWEN4_PREFILL_PROFILE` | off | `1`: synchronized per-stage samples | `exact 1` | diagnostic |

## PLE, logits, server

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_PLE_RESIDENCY` | `qwen4_moe` memory, Flash-Next SSD | the n-gram table's residency for every Qwen4 type (wins over `DARKBLOOM_QWEN4_PLE_SSD_OFFLOAD`) | `memory`/`resident`, `ssd`/`mmap` | Qwen4 (read at each load) |
| `DARKBLOOM_QWEN4_PLE_GPU_GATHER` | on | off: the resident gather reads the n-gram ids on the host | `off` | resident tables |
| `DARKBLOOM_QWEN4_PLE_MADVISE` | on | off: no `MADV_RANDOM` / `MADV_WILLNEED` on SSD rows | `off` | SSD tables (Flash-Next's default) |
| `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK` | on | off: the reserved slots are not masked | `off` | A3B (vocabulary 248,320) |
| `DARKBLOOM_RESPONSES_TEXT_FORMAT` | on | off: Responses `text.format` is ignored | `off` | **every model** (MLXLMServer) |
| `DARKBLOOM_TOOL_ARGUMENT_ORDER` | on | off: tool-call arguments leave key-sorted, not in generation order (Qwen XML; JSON calls with the parser fixes on) | `off` | **every Qwen XML and JSON tool call** (Qwen 3.5 and later, Qwen4, Nemotron, recovery, `JSONToolCallParser` formats) |
| `DARKBLOOM_TOOL_PARSER_FIXES` | on | off: the earlier tool-call parsing: a held start-tag prefix hides the next chunk's frame, names with spaces are malformed, a repeated parameter keeps its last value (`.qwen35` streams fail, Nemotron refuses), text before an open frame is dropped (Nemotron, xmlFunction, JSON, Gemma, LFM2, GLM-4, MiniMax-M2, ATEM, gpt-oss, Kimi-K2), the framing LF after a CR stays, a leading U+FEFF in JSON values is dropped, JSON calls are key-sorted, a parameter value ending in a prepend mark (U+0600…) swallows the next parameter, a frame after a prepend mark or a close tag followed by a combining mark is missed, a call cut inside its end tag (`</function>\n</tool_`) at the end of generation is lost, a reasoning marker next to a prepend or combining mark is missed (the answer stays in the reasoning), Gemma/GLM-5/Flint/GLM-4/MiniMax-M2/ATEM/LFM2 markers next to such a mark are missed (an argument swallowed or the call lost) | `off` | **every Qwen XML and JSON tool call** (Qwen 3.5 and later, Qwen4, Nemotron, Qwen3-Next, `JSONToolCallParser` formats) |

## More switches the SDK reads

Read from source at integration `8d4d121f`. "Setting it" is the value that
restores the earlier behaviour, or for opt-ins and diagnostics what the
value does.

### On by default on the A3B path

| switch | default | setting it | accepts |
|---|---|---|---|
| `DARKBLOOM_QWEN4_EXACT_SHARED_GATE` | on | Unset is on for every reader (`Qwen4ExpExactSharedGate`), as the A3B/Ultra profile sets it. `0`: the shared-expert gate takes the stock projection and the decode MoE skips the shared-gate folds; the expert front/tail and the MTP assistant route-once front are not prepared at load; B3 gate/up reuse declines; A3B prefill keeps the shared block (`Qwen4ExpSparseMoePrefill`) | **`exact 0`** |
| `DARKBLOOM_QWEN4_HC_SPLIT` | the model's (32 for `qwen4_moe` one-token calls, 16 otherwise) | `16`: the 16-way wide launch for every call (the kill switch); `32`: 32-way for every call | `16`, `32` |
| `DARKBLOOM_QWEN4_HC_RPT8` | on for `qwen4_moe*`, off for other Qwen4 models | The folded HC launch can use 8 down rows per threadgroup for windows of at least 3 tokens. It requires eligible 8-bit down geometry, enough staging space and a bit-exact `[qwen4-hc-rpt8]` load-time self-check for that kernel configuration. Split 32 and missing or failed checks keep the smaller launch. `0` disables RPT8; unset and unrecognized values use the model default. | `on`, `off` |
| `DARKBLOOM_QWEN4_HC_WIDE_SPLIT` | on | `0`: the four-way split (8 rows a threadgroup) | **`exact 0`** |
| `DARKBLOOM_QWEN4_HEAD_MULTIROW` | on | off: one-request verify windows `[1, W, H]` on the `qwen4_moe` head take the token-grouped QMV instead of the multi-token QMV | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_GDN_STEP` | on | off: multirow decode rows keep the separate conv, norm, gate, recurrence and gated-norm launches instead of the fused GDN step | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_MOE_FOLDS` | on | off: the MoE folds keep their one-request `maxRows` bound for multirow calls | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_MOE_ROUTER_LAUNCH` | **off** (the router stays folded into the front at every multirow row count) | `1`: multirow calls of four or more token rows route in their own launch (`Qwen4ExpFusedRouter`) and the front takes the selected ids, as before the fold default; the same ids and scores either way | `1`, `true`, `on`, `yes` restore the routing launch; unset, `0`, `false`, `off`, `no` keep the fold |
| `DARKBLOOM_QWEN4_MULTIROW_MOE_ROWS_ADJACENT` | on | off: multirow front and tail keep weight tiles on grid y | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_QMV_GROUPED` | on | off: multirow QMV of 2 ... `maxGroupedTokens` rows keeps the row-interleaved grid | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_QMV_MULTI_TOKEN` | on | off: multirow QMV keeps the token-grouped kernel instead of the multi-token one | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_QSA_FOLDS` | on | off: multirow decode rows keep the separate q/k/v/indexer projection and q/k norm + rotary launches | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_ROUTER_GEMV` | on | off: multirow router rows keep one gathered GEMV slice per vector | `off` |
| `DARKBLOOM_QWEN4_INDEX_ROW_BATCH` | on | off: dense rows append their QSA index windows row by row instead of to one cohort bank per layer | `off` |
| `DARKBLOOM_QWEN4_GDN_ROW_STATES` | on | off: several rows' FP32 states are concatenated into one `[B, ...]` input (about 2 MiB a row a layer) instead of each row reading its own in place | `off` |
| `DARKBLOOM_QWEN4_GDN_STATES_IN_PLACE` | on | off: two to four rows copy their FP32 states (about 2 MiB a row a layer) before each fused step instead of reading them in place through their strides | `off` |
| `DARKBLOOM_QWEN4_QSA_POOLED_KEY_KERNEL` | off | on: a decode window that completes a four-token index block builds its pooled key in one launch instead of about fifteen, with the same bits | `on` |
| `DARKBLOOM_QWEN4_MOE_PREFILL` | on | off: A3B prompt windows keep the shared sparse-MoE block | `off` |
| `DARKBLOOM_QWEN4_MOE_FRONT_EARLY_RANKS` | on | off: every routed front SIMD group runs all eight rank-selection steps | `off` |
| `DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE` | on | off: the parallel tail combines a quad's four rows in one lane, in turn | `off` |
| `DARKBLOOM_QWEN4_QMV_SPLIT_WINDOW` | on | off: one-request windows of a K-split shape (`o_proj`: K 4096 at 8 bits) take the token-grouped kernel | `off` |
| `DARKBLOOM_QWEN4_MULTIROW_QMV_SPLIT_WINDOW` | on (needs `DARKBLOOM_QWEN4_QMV_SPLIT_WINDOW`) | off: exact multirow calls of 2 to 6 rows of a K-split shape (GDN out-projection, QSA o-projection) take the token-grouped kernel; same bits either way | `off` |
| `DARKBLOOM_QWEN4_QMV_MULTI_GROUPED` | on | off: the QSA projection fold over several rows keeps the rows on grid z | `off` |
| `DARKBLOOM_QWEN4_QSA_KEY_MAJOR` | on | off: GQA 8 prefill tiles stage K row-major | `off` |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR_GROW` | on | off: a prefill mirror is allocated at the row's maximum length at once | `off` |
| `DARKBLOOM_QWEN4_QSA_POOLED_INCREMENTAL_PREFILL` | on | off: prompt chunks re-pool the whole indexer history every chunk | `off` |
| `DARKBLOOM_QWEN4_PAGED_SELECTED_GATHER_BOUND` | on | anything but `1`: selected-row reads copy one paged segment per pass instead of up to 17 | **`only 1`** |
| `DARKBLOOM_QWEN4_QSA_PAGED_SELECTED` | on | anything but an `on` word: sparse attention materializes rows without the native selected-page read | **`only on`** |
| `DARKBLOOM_QWEN4_QSA_PARALLEL_SCORES` | on | anything but `1`: full-KV decode/verify scores without the parallel QK tiles | **`only 1`** |
| `DARKBLOOM_QWEN4_QSA_PARALLEL_FULL_KV` | on | anything but `1`: the native full-KV profile is not used | **`only 1`** |
| `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP` | on | off: once a request commits an id past the last draft tier, its drafts score the whole head again (the old rule) | `tri` (unset: on) |
| `DARKBLOOM_QWEN4_MTP_PREFOLD` | on for `qwen4_moe`, off for Flash-Next | `0`: the ordinary fold at the next round's first draft step; `1`: prefold for any target | `tri` |
| `DARKBLOOM_QWEN4_MTP_CHAINED_BASELINE` | on | off: a cohort's plain step is priced by the isolated probe, not its chained commit cadence | `off` |
| `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS` | 5 on A3B (`qwen4_moe`) and Flash-Next | `n` > 0: cohorts of `n` or more rows decode plain (`4` restores the earlier c4-off cap; `2` keeps MTP solo-only); `0`: cohorts draft at every size | integer |
| `DARKBLOOM_CBV2_MTP_COLD_REFRESH` | on | off: the cold-outlier cost refresh is off (`CBv2MTPRawCostEstimator.refreshesColdOutliers`); tokens unaffected | `off` (every CBv2 drafter) |

### Earlier kernels (Flash-Next stack, also the A3B path)

| switch | default | setting it | accepts |
|---|---|---|---|
| `DARKBLOOM_QWEN4_AFFINE_QMM` | on | off: prefill projections on MLX's stock quantized matmul | `off` |
| `DARKBLOOM_QWEN4_AFFINE_INJECT_PAD` | on | off: the HC inject (N = 4) is not padded to 32 for the affine QMM | `off` |
| `DARKBLOOM_QWEN4_AFFINE_QMV` | on | off: decode and MTP verify (S ≤ 15) on MLX's stock QMV | `off` |
| `DARKBLOOM_QWEN4_GATHER_QMM` | on | off: sorted expert prefill on MLX's stock gather (A3B already keeps it unless `A3B_PREFILL_TILES=1`) | `off` |
| `DARKBLOOM_QWEN4_BF16_HIDDEN` | on | off: Qwen4 activations are not pinned back to bf16 (float32 can widen the residual) | `off` |
| `DARKBLOOM_QWEN4_FUSE_ELEMENTWISE` | on where compiled decode is supported | off: the GDN gates and other element-wise chains run as separate kernels | `off` |
| `DARKBLOOM_QWEN4_GDN_BLOCKED` | on | off: prompt windows (T ≥ 64) on the stock recurrence instead of the blocked sequence kernel | `off` |
| `DARKBLOOM_QWEN4_GDN_PACKED` | on | off: prompt windows on the stock `gated_delta_step` instead of the packed kernel | `off` |
| `DARKBLOOM_QWEN4_GDN_STACKED_VERIFY` | on | off: verify windows chain one GDN step per position | `off` |
| `DARKBLOOM_QWEN4_HC_COMPILE` | on where compiled decode is supported | off: the single-token hyper-connection forward is not compiled | `off` |
| `DARKBLOOM_QWEN4_HC_HYBRID` | on | off: the single-token hyper-connection input projection (down rows and the N = 4 inject bank) as MLX's two canonical dispatches instead of one | `off` |
| `DARKBLOOM_QWEN4_NATIVE_QSA` | on | off: sparse attention on the gathered SDPA path instead of the native sparse GQA kernels | `off` |
| `DARKBLOOM_QWEN4_QSA_INDEXER`, `_TOPK` | on | off: the indexer scores (`_INDEXER`) or top-k (`_TOPK`) on MLX ops instead of the native kernels | `off` |
| `DARKBLOOM_QWEN4_QSA_STEEL` | on | off: sparse attention keeps the scalar kernel instead of Steel | `off` |
| `DARKBLOOM_QWEN4_QSA_INDEX_CAPACITY` | on | off: the raw index-key bank concatenates its exact-width prefix each chunk | `off` |
| `DARKBLOOM_QWEN4_QSA_VERIFY_GATHER` | on | off: verify windows never gather the selected union (the prefill/native arm) | `off` |
| `DARKBLOOM_QWEN4_PLE_DEFERRED` | on | off: the eager `eval(ids)` gather inside the forward | `off` |
| `DARKBLOOM_QWEN4_PLE_GATHER` | on | off: the serial per-shard dequantize loop instead of the batched mmap gather | `off` |
| `DARKBLOOM_QWEN4_WEIGHTED_UNSORT` | on | off: scatter + `weightedExpertSum` instead of the fused inverse-permutation reduction | `off` |
| `DARKBLOOM_QWEN4_EXACT_HEAD` | on | `0`: the LM head without the exact QMV path (`lmHead(hidden)`) | **`exact 0`** |
| `DARKBLOOM_QWEN4_QMV_ANY_N` | on | `0`: outputs not a multiple of the N tile leave the affine QMV | **`exact 0`** |
| `DARKBLOOM_QWEN4_LAYER_ASYNC` | on | anything but `1`: the earlier layer scheduling (no early layer submission) | **`only 1`** |

### Opt-ins and lab arms (off by default)

| switch | default | setting it | accepts |
|---|---|---|---|
| `DARKBLOOM_QWEN4_BATCHED_QSA` | off | `1`: experimental multirow QSA for Flash-Next (A3B multirow does not need it) | `exact 1` |
| `DARKBLOOM_QWEN4_HC_TOKEN_MINOR` | off | `1`: folded multirow windows take the token-minor dispatch order (the same bits) | `exact 1` |
| `DARKBLOOM_QWEN4_HC_WARM` | off | `1`: the sixteen-way launch touches its weight lines before the norm (the same values) | `exact 1` |
| `DARKBLOOM_QWEN4_MOE_FRONT_PAIRED` | off | `1`: split fronts run gate and up rows paired (the same values) | `exact 1` |
| `DARKBLOOM_QWEN4_MULTIROW_MOE_EXPERT_ORDER` | off | `on`: multirow fronts dispatch each routed tile's assignments in expert order | `on` |
| `DARKBLOOM_QWEN4_GDN_STEP_ROWS` | 4 | `8`: eight value rows per SIMD group in the fused GDN step (the same values) | `8` |
| `DARKBLOOM_QWEN4_GDN_VEC_STATE` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | The fused GDN window step (`qwen4_gdn_window_step`, decode and verify windows; `_rows` for several rows' own states) goes back to reading each value row's FP32 recurrent state with four strided scalar loads per lane and writing the state stack with four scalar stores. On, the `_vec` kernels (`Qwen4ExpGDNVecState`, set per decoder layer as a task-local scope) read it as one `float4` per lane where the row is contiguous and 16-byte aligned (today's strided read otherwise), and write the stack as one `float4` per lane. The same four FP32 values move; the recurrence, its Kahan `kv_mem` and every `simd_sum` are unchanged: BIT-IDENTICAL (output, conv stack, state stack). Today's kernels and sources are unchanged |
| `DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS` | on for `qwen4_moe`, off for Flash-Next | `0`: only a round's first draft step is submitted early (the old timing: with the prefold the chained step waited for the target window's first commit while the GPU idled); `1`: every chained draft step is submitted as soon as it is built, for any target (outputs and drafts unchanged) | `tri` |
| `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH` | off | `D` > 0: exact multirow plans of three or more decode rows draft at most `D` tokens per row; the depth controller never offers, explores or probes deeper for them, a fixed depth is held to it, and the scheduler's speculation ceiling takes it (shared hook `cohortMaximumDraftDepth(decodeRows:)`, nil for every other drafter). `1` with `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=5` (the A3B default since the cohort prefold) is the A3B cohort policy waiting for its served gate. Applies to every Qwen4 target when set; policy only (tokens are the target's at any depth) | integer |
| `DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS` | unset (the 4-bit rows are built for `qwen4_moe` and read by the compact draft list only) | `4`: head-row prefix drafts also read the 4-bit rows instead of the head's own; the target verifies with its own head | `4` |
| `DARKBLOOM_QWEN4_MTP_SKIP_PROMPT_REPLAY` | off for Qwen4 MoE targets including Qwen4-35B-A3B on M5 (full replay up to the configured prime-token limit); on for Flash-Next | an `on` word: skip assistant prompt replay for cold and restored prompts (carry-only head); any other value: full replay | `on` / other |
| `DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS` | off | an `on` word: decode steps and MTP verify windows of requests that carry positions (image or video in the prompt, history included) pass them to the model in the canonical text form `[B, 1]` / `[B, length]` instead of broadcast to three planes `[3, B, 1]` / `[3, B, length]`. The values are the same (each row's cache offset plus its one decode delta), so attention computes the same bits. With the switch on, a positioned Qwen4 forward also classifies batch-one three-plane positions `[3, 1, length]` once at the engine scope (`CBv2Qwen4PositionTextScope`) so every full-attention layer reads the same text or multimodal verdict without repeated plane-equality readbacks; batched `[B, length]` and `[3, B, length]` tensors keep their per-row check. Off: the parent positions and per-layer check run unchanged. Qwen4 targets only (`EngineLoopV2.decodeStepPositionIds`, `EngineLoopV2.mtpVerifyPositionIds`, `EngineLoopV2.withQwen4PositionScope`) | `on` |
| `DARKBLOOM_QWEN4_DETOK_BATCH` | off | An `on` word lets the provider use `CBv2TextDetokenizerFactory(batchPush: true)` for Qwen4-35B-A3B when incremental decoding is off and the provider verifies a byte-level vocabulary. Restarts can decode one extra context token. Native completion tracking and eligible incremental decoding keep their parent paths. | `on` |
| `DARKBLOOM_QWEN4_MTP_SKIP_COLD_PROMPT_REPLAY` | as above | an `on` word: skip replay only for cold prompts; any other value: full replay. `_SKIP_PROMPT_REPLAY` wins when both are set | `on` / other |
| `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE` | off | An `on` word opts into wide batched selection with V2 and stage B on M5 Ultra. Off or failed self-check keeps stage B's narrow kernels. | `on` |
| `DARKBLOOM_QWEN4_QSA_STRIDED_KV` | off | an `on` word: contiguous capacity views read device strides instead of being packed | `on` |
| `DARKBLOOM_QWEN4_QSA_POOLED_INCREMENTAL` | on for `qwen4_moe` decode and verify windows, off for the other Qwen4 targets (full row under "Rows added with the prefill lane's merges") | an `off` word: full re-pool; an `on` word: the incremental bank for every Qwen4 target | `tri` |
| `DARKBLOOM_QWEN4_QSA_INDEXER_STEEL` | off | an `on` word: the Steel indexer port instead of the JIT MMA port | `on` |
| `DARKBLOOM_QWEN4_QSA_STEEL_BK128` | off | an `on` word: Steel BK=128 tiles (Fusion production is BK=64) | `on` |
| `DARKBLOOM_QWEN4_QSA_LAYER_SYNC` | off | an `on` word: `eval` every gathered layer and clear the cache past 32K keys (the early SIGKILL workaround) | `on` |
| `DARKBLOOM_QWEN4_QSA_DECODE_GATHER` | off | an `on` word: singleton decode gathers selected tokens into SDPA. **DEBUG-only** (failed exact parity) | `on` |
| `DARKBLOOM_QWEN4_QSA_DECODE_OUTPUT_PARTITIONS`, `DARKBLOOM_QWEN4_QSA_VERIFY_OUTPUT_PARTITIONS` | 1 | `2` or `4` output partitions for singleton decode / verify (lab arms) | `1`, `2`, `4` |

### Tuning numbers

| switch | default | setting it | accepts |
|---|---|---|---|
| `DARKBLOOM_QWEN4_AFFINE_Q8_BM` | 64 | `128`: the wide W8 tile (Fusion variant 9) | `128` |
| `DARKBLOOM_QWEN4_AFFINE_Q8_MIN_TOKENS` | 16,384 (8,192 with BM 128) | `n` > 0 tokens before W8 prefill takes the affine QMM | integer |
| `DARKBLOOM_QWEN4_QSA_QUERY_TILE` | 2,048 | `n` > 0 query rows per native indexer/GQA tile; `256` restores Fusion's | integer |
| `DARKBLOOM_QWEN4_QSA_VERIFY_GATHER_MIN_KV` | 16,384 | `n` > 0 keys before verify windows gather the selected union | integer |
| `DARKBLOOM_QWEN4_QSA_PARALLEL_VALUE_PARTITIONS` | 32 | `1`, `2`, `4`, `8`, `16` or `32` value partitions in the full-KV profile | integer |
| `DARKBLOOM_QWEN4_MTP_PRIME_CHUNK_TOKENS` | 2,048 | `1` ... `8192` tokens per assistant catch-up chunk; `0` or a non-number: the whole history at once | integer |
| `DARKBLOOM_QWEN4_PLE_ROW_BUFFER_MB` | 256 | `n` ≥ 0 MiB of reusable PLE row buffers | integer |

### Diagnostics (no change to outputs unless noted)

| switch | what it does | accepts |
|---|---|---|
| `DARKBLOOM_QWEN4_DECODE_PROFILE` (`_WARMUP` 8, `_INTERVAL` 16, `_MAX_WIDTH` 1) | `1`: synchronized per-stage decode samples; `build`: construction-only stages | `1` / `build` |
| `DARKBLOOM_QWEN4_DECODE_COARSE_PROFILE` (`_WARMUP` 8, `_INTERVAL` 16) | `1`: coarse decode samples (ignored while the fine profile is on) | `exact 1` |
| `DARKBLOOM_QWEN4_DUMP_DIR`, `_STAGES` | a directory: raw bf16 logits per position, and with `_STAGES=<pos>` every stage output at that position. **DEBUG-only** | path / integer |
| `DARKBLOOM_QWEN4_STAGE_DIAG` | `chain` or `empty[:TGSxTHREADS]`: what `DARKBLOOM_QWEN4_STAGE_REPEAT`'s extra calls run (timing only) | value |
| `DARKBLOOM_QWEN4_QMV_LOG_SHAPES` | `1`: print each distinct QMV dispatch geometry once (DEBUG builds) | `exact 1` |
| `DARKBLOOM_QWEN4_QMV_FORCE_FAST` | `1`: keep the two-pack QMV layout on every shape. **Not exact**; DEBUG builds | `exact 1` |
| `DARKBLOOM_QWEN4_EXACT_ROUTER` | `0`: verify windows route without the exact per-row router. **Not exact** | **`exact 0`** |
| `DARKBLOOM_QWEN4_BATCHED_QSA_DIAGNOSTICS`, `DARKBLOOM_QWEN4_LAYER_ASYNC_DIAGNOSTICS`, `DARKBLOOM_QWEN4_PAGED_SELECTED_GATHER_DIAGNOSTICS`, `DARKBLOOM_QWEN4_QSA_PAGED_SELECTED_DIAGNOSTICS`, `DARKBLOOM_QWEN4_QSA_PARALLEL_SCORES_DIAGNOSTICS`, `DARKBLOOM_QWEN4_QSA_POOLED_INCREMENTAL_DIAGNOSTICS`, `DARKBLOOM_QWEN4_QSA_STRIDED_KV_DIAGNOSTICS` | `1`: log a numeric witness of the path (no prompt, token or tensor content) | `exact 1` |
| `DARKBLOOM_QWEN4_ALLOW_INEXACT` | not in the SDK (legacy Swift `-D` build flag; see the M5 A3B prefill switches) | build flag |

## Shared CBv2 engine-loop switch

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE` | off | an `on` word: equal-length prompt rows share one packed rectangular `[B, chunk]` forward even when only some reach their prompt frontier and sample this step; the sampling rows are sliced out to the sampler and the non-sampling rows keep their trunk and KV writes, with the same tokens and per-row bits as solo forwards. Off restores the parent `(length, samples)` grouping. `CBv2EngineLoopConfig.packedPrefillMixesSamples` sets it per engine. | `on` | every CBv2 model whose prompt forward packs (`Gemma 4`, `Qwen 3.5`) |

## Shared with the Qwen 3.5/3.6 family

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN_GDN_FROZEN_TREE_WALK` | off | `on`: the fused GDN input projection's frozen check walks the layer's trainable parameters again, instead of reading each projection's `noGrad` set | `on` | **every Qwen 3.5/3.6 and Qwen4 GDN layer** |
| `DARKBLOOM_QWEN_MTP_MAX_DRAFT`, `_SERIAL`, `_DOUBLE_FORWARD`, `_SHORTLIST` | per family | read by both the Qwen 3.5/3.6 and the Qwen4 MTP assistants | integer / `on` | both families |
| `DARKBLOOM_QWEN35_A3B_ROW_OWNED_ROUTER` | off in production; on for decode/full benchmark profiles | `1` enables normalized E256/K8 BF16 rows 1...16; `0` forces stock for every row | `off` | qwen3_5_moe production construction |
| `DARKBLOOM_QWEN_MTP_BATCHED_ATTENTION` | off | `on`: verifies a Qwen 3.5/3.6 row's window on paged full-attention layers with one multi-query pass (`PagedMTPBatchedColumns`) instead of one decode dispatch per column; unset or off keeps the parent per-column dispatches | `on` | Qwen 3.5/3.6 inline MTP rectangular verify, paged full-attention layers |

## Changes without a switch

Accepted as they are:

- `bf6a2bdf` (PLE): the resident n-gram table is evaluated once at bind, and
  the VLM keeps one initializer. This is load-time work; outputs are the
  same.
- Provider: `qwen4_moe` templates always use Transformers' filters. The
  model has no earlier behaviour to restore.
- MTP metrics: a verify window folded ahead (`DARKBLOOM_QWEN4_MTP_PREFOLD`)
  counts in `CBv2MTPMetrics.prefoldWindows` (provider `/metrics`:
  `mtp_prefold_windows_total`) instead of the controller reason `prefold`, so
  A3B rounds no longer read as controller fallbacks. Telemetry only.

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

## Added with lane merges

Rows added as lane branches merge into integration. Each switch reproduces
the bits of the launches it replaces; its restoring value brings those
launches back. **Accepts** codes as above.

| switch | default | restoring value | what it restores |
|---|---|---|---|
| `DARKBLOOM_QWEN4_QSA_SKIP_BANK_ROOTS` | off | `0` | Include indexer banks in ordinary evaluation roots. Opting in leaves accounting and suspended prompt write fences unchanged. |
| `DARKBLOOM_QWEN4_MIXED_LONG_ROWS` | off | `0` | One request below the sparse attention's budget beside longer ones sends every request of the step through an attention of its own. Exactly `1` keeps the longer ones' joint index window, selection, K/V write and attention. Every row keeps the bits it has alone. |
| `DARKBLOOM_QWEN4_IMAGE_PIPELINE` | off | `0` | A request's still images are decoded one after another, and the vision tower starts after the last. Exactly `1` decodes them side by side and starts the tower on the first. The same pixels and features. |
| `DARKBLOOM_QWEN4_VISION_ROTATED_QKV` | off | `0` | A vision block's joint Q/K/V projection is split, rotated and copied in separate launches. Exactly `1` does it in one, with the same float32 arithmetic. |
| `DARKBLOOM_QWEN4_PREFILL_SHORT_RANGE_AHEAD` | off | `0` | `1` lets a prompt piece that fetches history go two sparse attention layers ahead of the GPU instead of waiting after each one, where a layer attends at most 32 MiB of K and V (16,384 tokens for A3B). At most three ranges are then alive; admission declares 64 MiB more a request. Evaluation order only. Longer ranges wait as before (`DARKBLOOM_QWEN4_PREFILL_GATHER_SCRATCH`). |
| `DARKBLOOM_QWEN4_PROMPT_PAIR` | off | `0` | `1` reads the last two pieces of a lone text request's prompt in one step: a whole 2,048-token cell and the 128 to 2,048 tokens after it, layer by layer, the routed experts' weights once for both. Same bits, compared at load on this checkpoint's weights; a miss keeps one piece a step. Needs the MTP prompt path and the 2,048 grid. The prefix checkpoint between the pieces stays. |
| `DARKBLOOM_QWEN4_PROMPT_PAIR_IMAGES` | off | `0` | `1` lets `DARKBLOOM_QWEN4_PROMPT_PAIR` also join the last two pieces of a request with images: each piece runs with its own image rows, positions and last-layer tail, as in its own step. Same bits. Nothing without `DARKBLOOM_QWEN4_PROMPT_PAIR=1`. |
| `DARKBLOOM_QWEN4_PROMPT_PAIR_BESIDE` | 0 | `0` | The longest last piece, in tokens (128 to 2,048), that `DARKBLOOM_QWEN4_PROMPT_PAIR` also joins while other requests write, where it is the only prompt in the engine and the step's token limit has room. Same bits; the writers' one shared step grows by that piece and they take one step less during the prompt. `0`, or a value outside the range, joins only the pieces of a request that is alone. |
| `DARKBLOOM_QWEN4_MIXED_PREFILL_LAYERS` | 0 on every chip | `0` | Whole prompt cells by default. Set `2` to opt Qwen4-35B-A3B into two-layer turns (valid range 1–39). On a 2,048 or 4,096 fixed grid, persistent-history MTP text prefill yields only while a decoder waits. First cells up to 320 tokens and history-bearing tails under 128 run whole. At `2`, strict admission prices up to 20 turns plus decode spacing at maximum verify width and cohort, even when idle. If needed it retries with whole cells for this request only (`usage.timing.deadlineWholePrefill`). With slicing off there is no slicing surcharge or fallback. |
| `DARKBLOOM_QWEN3VL_FUSED_SDPA_72` | off | `on` | Opt in to direct fused SDPA at head dim 72 for Qwen3VL-family vision towers; unset or off keeps the parent zero-pad-to-80 path |
| `DARKBLOOM_GLM5NEXT_ABSORBED_VALUE_BF16` | off | `on` | Opt in to the GLM5Next absorbed value GEMM in the projection input dtype when `q.dtype == projections.inputDType`; unset or off restores the parent FP32 value GEMM |
| `DARKBLOOM_DEEPSEEK_V4_SPARSE_GATHER_1D` | off | `on` | Opt in to the flattened 1-D sparse pooled gather with per-batch row offsets; unset or off restores the parent `takeAlong` with a tiled index across the vector width |
| `DARKBLOOM_DEEPSEEK_INDEXER_NAX` | off | `on` | Opt in to the M5 tensor-unit prefill indexer score kernel (`GLM5NextPrefillIndexScoreKernel`) for DeepSeek-V4 pooled index scores; head-sum order is the kernel's tensor-core order (tolerance parity, not bitwise), so top-k near ties can differ. Unset or off restores the parent FP32 reference score path |
| `DARKBLOOM_RESIDUAL_RMS_NORM_M4` | off | `0` | Only exact `1` adds GPU family 16 to `ResidualRMSNorm.verifiedFamilies`. |
| `DARKBLOOM_GEMMA4_MTP_BATCHED_ATTENTION` | off | `0` | `1` opts full layers into multi-query verify (D512/GQA8), independently of sliding layers. `DARKBLOOM_GEMMA4_MTP_RECT_VERIFY=1` still enables both on eligible 26B M5 Ultra; explicit `RECT_VERIFY=0` vetoes both. |
| `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR` | on (A3B) | `off` | Off disables selector prechecks, batched selection and V2. Use native index scores, parent radix top-k, sort and cast. |
| `DARKBLOOM_QWEN4_QSA_SELECTOR_V2` | on only for A3B on M5 Ultra (M5 Max requires explicit `1`) with decode selector enabled | `off` | Off restores parent compact narrow scoring and 256-thread ascending top-k, gathered native selection, and legacy native top-k plus sort for prefill and fallback. On enables wide singleton scoring, parallel radix selection, ascending native IDs and gathered decode selection. |
| `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH` | off | `on` | Opt in to batched sparse verify for widths 2–6 only with V2 and sparse row batching on M5 Ultra or M5 Max. Unset or `0` restores decode-only batching; `SPARSE_ROWS_BATCH=0` restores per-row execution at every width. |
| `DARKBLOOM_QWEN4_QSA_FUSED_GATHER` | on (A3B) | `off` | The compact selected-KV rows from `Qwen4ExpCompactQSA.tokenIndices` (MLX ops) and a zero-filled `PagedSelectedGather`. The default is `PagedSelectedBlockGather`, which computes each slot's token in the gather kernel |
| `DARKBLOOM_QWEN4_QSA_DECODE_CORE` | on (A3B) | `off` | The uint32 cast of the selected block ids and the original ordered-PV values kernel of the compact sparse-QSA core. The default is `Qwen4ExpDecodePV`'s pipelined values kernel with int32 ids |
| `DARKBLOOM_QWEN4_QSA_DECODE_QK` | on (A3B) | `off` | The original QK score kernel of the compact sparse-QSA core. The default is `Qwen4ExpDecodePV.scoresSource`, the pipelined one |
| `DARKBLOOM_QWEN4_QSA_DECODE_QK_DC32` | off | `0` | Exact `1` selects 32 instead of 64 columns for the pipelined compact QK kernel. |
| `DARKBLOOM_QWEN4_QSA_INDEXER_NAX_SKIP_MASKED` | off | `0` | Exact `1` skips fully masked NAX indexer tiles and writes their sentinel scores. |
| `DARKBLOOM_CBV2_PAGED_ROWS_SDPA_PARTITION` | off | `0` | Exact `1` groups at least two short rows beside long rows. `DARKBLOOM_CBV2_PAGED_ROWS_SDPA=0` disables the whole route. |
| `DARKBLOOM_QWEN4_QMV_TILE` | on (A3B) | `off` | The earlier multi-row QMV routes for 2 to 8 rows (batched decode rows and verify windows) of the GDN fused in-projection, the GDN out-projection, the QSA o_proj and the target head: the multi-token kernel, the token-grouped kernel or the split window. The default is `Qwen4ExpTileQMV`'s exact tile, with its load-time self-checks (21 kinds at model load); `off` also skips those checks |
| `DARKBLOOM_QWEN4_HEAD_TILE` | on (A3B) | `off` | The target head's 2 to 8-row calls (MTP verify windows and batched rows) on the multi-token kernel at two output rows per SIMD group instead of `Qwen4ExpTileQMV`'s exact head tile, and no load-time self-checks for the head's tile kinds; the GDN and o_proj tiles stay on |
| `DARKBLOOM_QWEN4_QSA_TILE` | on (A3B) | `off` | The QSA q / k / v / indexer projection fold's 3 to 8-row calls (MTP verify windows and batched rows; 2-row calls keep the grouped fold either way) on today's grouped fold kernel (`Qwen4ExpAffineQMV.tryMulti`) instead of `Qwen4ExpTileQMV`'s exact multi-projection tile, and no load-time self-checks for the fold's tile kinds; the GDN, o_proj and head tiles stay on. `DARKBLOOM_QWEN4_QMV_TILE=0` turns this tile off too |
| `DARKBLOOM_QWEN_VALUE_CLOSE` | on (every Qwen XML tool call) | `off` | A Qwen XML parameter value ends at its first `</parameter>` again (`QwenXMLValueClose`). On (F31), it ends at the first `</parameter>` followed by optional ASCII whitespace (space, tab, LF, CR) and `<parameter=` or `</function>`; any other `</parameter>` is value text, so `use </parameter> to close a parameter` reads whole instead of leaking the call as text (grammar off) or being cut at the literal (grammar on). Reach: `.qwen35` (Qwen4, Qwen 3.5–3.8), `.nemotron`, `.xmlFunction` and recovery, every family alike; `.mimoV2` keeps its own reading. The provider's argument grammar and Qwen 3.5 call-end guard apply the rule only where this switch is on and the provider's `DARKBLOOM_QWEN_VALUE_CLOSE_GRAMMAR` covers the model type (unset: `qwen4_moe`, `qwen4_moe_text`; `1`: every family; `0`/`off`/`false`/`no`/`none`/`disabled`: none), and keep the first-`</parameter>` reading elsewhere: `off` here turns both halves off together, `DARKBLOOM_QWEN_VALUE_CLOSE_GRAMMAR=0` only the provider's. On other families a held frame still closes where this parser does, but the guard can track a value holding `</parameter>` by the earlier rule while the parser reads it by this one. Every payload that read before reads the same, except one with other whitespace (a no-break space, a mark) after a `</parameter>`. Accepted limitation: an in-value `</parameter>` followed by optional whitespace and one of the two tags still closes |
| `DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY` | on (A3B) | `off` | MTP verify windows of 2-6 rows past the 2,048-key budget whose `width x 2,051` slots reach the context (for example 3+ rows at 4.4K keys) attend on the gathered prefill path again. The default sends them through the compact selected-KV path, where every row keeps its solo-decode selection and attention bits |
| `DARKBLOOM_QWEN4_MOE_WINDOW_ROWS_ADJACENT` | on (A3B) | `off` | One-request MoE calls of 2-7 rows (verify windows, short prefill/suffix chunks, MTP head catch-up) run the decode MoE front and tail on the tiles-on-y grid again, each token's weight tiles after the previous token's, instead of the rows-adjacent grid that batched rows use (each shared or common expert tile read once for the call). Same bits either way |
| `DARKBLOOM_QWEN4_RMSNORM_SG` | on (A3B) | `off` | The one-SIMD-group launch of `Qwen4ExpRMSNormKernel` for the A3B norms of 1,024 values or more per row (the PLE key / query / conv norms, the HC mixer's norm, the MTP embedding norm): one SIMD group plays MLX's 16 SIMD groups of a 2,048-wide row in turn. The default runs them as real SIMD groups with the same values in every `simd_sum` (the same bits) |
| `DARKBLOOM_QWEN4_PLE_ID_KERNEL` | on (A3B) | `off` | The PLE n-gram ids of decode steps and verify windows (up to 16 positions) as MLX int64 ops again (`Qwen4ExpNGramIDs.gpuIds`: about fifty launches per PLE layer and step). The default computes the same integers in one launch (`Qwen4ExpNGramIDKernel`); prompt chunks always take the ops |
| `DARKBLOOM_QWEN4_GREEDY_PICK` | on (A3B) | `off` | The engine's own sampling of greedy decode rows from the head's logits: MLX's one-threadgroup `argMax` over the float32 copy and the one-threadgroup `sum(x - x)` non-finite flag over the 248,320-wide vocabulary. The default takes the engine's certified-token offer (`CBv2CertifiedTokenModel`, all rows greedy, nothing applied but the identity) and computes the same token (MLX's `ArgMax` comparator: NaN first, ties to the lower index) and flag on 31 threadgroups per row (`Qwen4ExpGreedyPick`; the kernels are the shared `CBv2ParallelArgMax`). `DARKBLOOM_CERTIFIED_TOKENS=0` also turns it off |
| `DARKBLOOM_QWEN4_SAMPLER_FUSED` | on (A3B; an `on` word extends it to any Qwen4 target) | `off` | The engine's sampled decode on MLX's one-threadgroup reductions over the 248,320-wide vocabulary: the step draw's `argMax(probs / noise)`, the greedy argMax that a sampled batch also builds even when no row is greedy (then merged by an all-false `which`), MTP verification's argMaxes over the window rows, and the decode / verify non-finite flags (`sum(x - x)`). On, the model declares `CBv2ModelCapabilities.parallelArgMaxSampling`: those argmaxes and flags run on `CBv2ParallelArgMax` (MLX's `ArgMax` comparator, NaN first and ties to the lower index, and the same flag, on 31 threadgroups a row), and a batch without greedy rows builds no greedy argmax or mask. The same tokens and flags; every other model keeps MLX's ops |
| `DARKBLOOM_QWEN4_TOPK_FIRST_DRAW` | on (A3B; an `on` word extends it to any Qwen4 target) | `off` | A sampled batch on the top-k-first path (`DARKBLOOM_CBV2_TOPK_FIRST`, which the provider turns on; every sampled row's top-k at most 1,024, the production default 20) draws from the token-order masked row: `applyTopKFirst`'s `putAlong` of the kept candidates into a full -infinity row, the full-vocabulary softmax, Exp(1) noise for all 248,320 tokens and the argmax over `probs / noise`, the step draw and MTP verification alike. On (`CBv2ModelCapabilities.topKFirstDrawVocabulary`), `CBv2TopKFirstDraw` draws from the candidates in a few small launches: one threadgroup a row replays MLX's `softmax_looped` normalizer statement for statement over only the blocks holding a kept token, each thread from its own kept tokens (blocks without one skipped, which changes no bit; a thread owning more than 16 sends its row through the same replay over a token bitmap, in the kernel), and writes each candidate's probability and `-max(u, 2^-33)` (MLX's uniform, exact); MLX's own `log1p` / `negative` / `maximum` / `divide` then make the ratios on `[rows, width]`, and one simdgroup a row takes MLX's argmax comparator over `(ratio, token)`. Only `fast::exp` runs in the JIT. The same tokens. A self-check against MLX's ops at load (tokens, probabilities, uniforms, the two routes) keeps the masked row when it fails; batches with a full-sort sampled row (top-p only, top-k above 1,024) and typical acceptance keep it too |
| `DARKBLOOM_CBV2_TOPK_ROWS` | off | unset | `1`: the draw's top-k candidates (at most 64) come from two small launches that pick them out of each row (`CBv2TopKRows`) instead of a sort of the whole vocabulary. Same tokens in the same order, checked at load against MLX's sort. |
| `DARKBLOOM_CBV2_TOPP_DRAW` | off | unset | `1`: Gemma 4's step draw with top-p and neither top-k nor min-p takes the winning token first and checks it against top-p with one sum (`CBv2TopPDraw`) instead of sorting the whole vocabulary; where rounding could decide, the same launch replays the sort. Same tokens, checked at load; a GPU whose `log1p` is too rough near zero for that keeps the sort. |
| `DARKBLOOM_CBV2_TOPP_VERIFY` | off | unset | `1`: the same draw for the words of Gemma 4's MTP verification windows, which `CBV2_TOPP_DRAW` leaves to the sort. Typical acceptance, top-k and min-p keep the sort. Same tokens, checked at load. |
| `DARKBLOOM_CBV2_FILTERED_DRAW` | off | unset | `1` (needs `DARKBLOOM_CBV2_TOPK_ROWS=1`, MTP verification's draw): the top-k-first draw's filters run inside its own first launch and the ratio of its pick inside the second (`CBv2FilteredDraw`), three launches after the candidates instead of thirteen. The same tokens, probabilities and noise, checked at load output for output against the separate launches. Counter `filtered-draw(rows)`. |
| `DARKBLOOM_QWEN4_MTP_DRAFTS_SUBMITTED_ONCE` | off | unset | `1`: a draft step that was already submitted isn't handed to MLX a second time with the target's step (`CBv2MTPDraftsSubmittedOnce`). MLX keeps whatever it is handed alive until that submission has finished, so the drafter's stored keys and values were held through all target layers and copied whole at the next append. The same launches otherwise, the same tokens. Counter `drafts-submitted-once(requests)`. |
| `DARKBLOOM_QWEN4_MTP_HISTORY_IN_TURN` | off | unset | `1`: the MTP head's stored keys and values are kept twice and appended to in turn (`CBv2FullSequenceKV.appendsInTurn`). MLX copies a buffer whole at an append while the pass that last read it is still in flight; the copy whose turn it is was last read one pass earlier and only gets the rows it lacks. The same rows, the same tokens; the request's declared memory already covers two copies. Counter `history-in-turn(rows)`. |
| `DARKBLOOM_QWEN4_DENSE_WINDOW_1K` | off | unset | `1` (M5 Ultra): a request's dense verify window from 1,024 stored tokens up to the 2,048-token budget attends in one causal call instead of one call per token after another (`PagedCausalVectorVerify`). Below 1,024 it always does. MLX's two-pass kernel splits the keys into 128 blocks for every one of these lengths on this chip, so each token keeps the bits of its own call; a window that starts below 1,024 keeps the separate calls. Compared at load. Counter `dense-window-1k(words)`. |
| `DARKBLOOM_QWEN4_MTP_STATE_SPECS` | on (A3B) | `off` | The undeclared MTP request state at admission: `requestStateBytesPerToken` (18,780 B/token at A3B) priced as that many one-byte allocations at the allocator's worst ratio (75,120 B/token under 16 KiB pages). On (with `DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT` on; without it the state stays undeclared), `Qwen4ExpInlineMTPAssistant.stateAllocationSpecs` declares the head's K/V (256-row steps, two live copies), its QSA index side-state (8,192-token steps, three or four copies; at the stored dtypes under `DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE`), the trusted hidden rows and token ids (partitioned, padded for the target buffers still behind queued views) and the context-copy index; `requestStateBytesPerToken` is their sum. Admission only: tokens and allocations are unchanged |
| `DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT` | on (A3B) | `off` | The head's queued history as the target handed it over: each ordinary-decode row a view of its step's whole `[B, 1, W]` hidden and a cohort round's committed rows a view of its verify output, which keep the batch neighbours' rows alive while the row goes without a round (held grammar frames, depth zero, every plan at the cohort cap), also after those neighbours finish; and head K/V rows grown by doubling. On, every 8 queued views are copied into one buffer of their own (`historyMaintenanceTargets`, submitted after ordinary-decode finalize; same rows, same order: drafts and tokens unchanged) and the head K/V grows in 256-row steps. Off also leaves `DARKBLOOM_QWEN4_MTP_STATE_SPECS` undeclared |
| `DARKBLOOM_QWEN4_MIXED_DENSE_ROWS` | on (A3B) | `off` | A multirow decode step with some rows past the 2,048-token QSA budget attends every row alone again (each dense row through its own paged view). The default attends the dense rows together through a bank over just those rows (`PagedLayerCache.qwen4SubsetBank`: one shared K/V write and read pass and the rows-SDPA launch, `Qwen4ExpAttention.attendRowsSplit`) and only the sparse rows alone; every row keeps its one-row bits |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR_RELEASE` | on (A3B; an `on` word also releases for Flash-Next) | `off` | Decode steps and MTP verification windows (at most 16 rows) no longer disarm the cache or drop their rows' mirrors (`Qwen4ExpPrefillMirror.release`). The paged cache still drops a row's mirror at its first one-token or compact selected-KV write and keeps it from every serialized MTP verification window (main's prompt-mirror fix, 5c306030), so a mirror then outlives the prompt only through a window of 2 to 16 rows that is neither. On, a mirrored prompt's 20,480 B/token is freed at the row's first decode or verification window, and a verification window can no longer reuse the mirror or rebuild it with a whole-history gather after a rollback. Same tokens either way |
| `DARKBLOOM_QWEN4_HC_ACT_ONCE` | on (A3B) | `off` | Hyper-connection mixer calls of 2 or more token rows (MTP verify windows, folded multirow decode rows) recompute the up-mix input silu(mix / 4) in every up-mix SIMD group again (`qwen4_hc_upmix` / `_tg`), instead of launch A writing it once per value (`qwen4_hc_norm_hybrid_w16_act`) and the up-mix reading it; no `[qwen4-hc-act-once]` load-time self-check. One-row calls take today's launches either way. Same bits either way |
| `DARKBLOOM_QWEN4_HC_FOLD` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | The wide HC launch (`qwen4_hc_norm_hybrid_w16`) goes back to normalizing in a separate first pass (half its SIMD groups re-read all four streams from L2, then a barrier) before its qdot pass reads every value again. On, `qwen4_hc_norm_hybrid_fold` (`Qwen4ExpHCFold`) loads each block's values once into registers, forms the norm's per-thread sums of squares in the norm launch's order, rebuilds each virtual SIMD group's lane order with `simd_shuffle` before the same `simd_sum`, normalizes from registers, writes hidden/normed once per block, and keeps the qdots, staging, lane chains and tail. One token: 2 down rows a threadgroup with the rows' weights prefetched before the barrier; several tokens: 4 rows, no prefetch (REF KI1c: 12.77 -> 11.20 us and 13.48 -> 13.24 us a launch). Covers 8-bit down and inject banks (others keep today's launch). BIT-IDENTICAL; today's kernel source is unchanged |
| `DARKBLOOM_QWEN4_QMV_NARROW_TILE` | on (A3B; an `on` word also extends it to Flash-Next, which otherwise keeps today's routes) | `off` | One-row (decode) calls of the GDN fused in-projection (12,352 x 2,048, 8-bit) and `out_proj` (2,048 x 4,096, 8-bit) run on today's routes again: the one-token QMV with four output rows per SIMD group (in-projection) and the K-split kernel (out-projection). The default runs the same one-token source with one output row per SIMD group on both banks (`Qwen4ExpNarrowQMV`, more threadgroups). BIT-IDENTICAL per output row, not just token-identical: every output keeps today's K-block chain and `simd_sum` in the same order (unit tests compare the bit patterns against both of today's kernels at 8/4 bits, groups of 64/128), and each kind checks itself against today's route on the running GPU at load (a mismatch keeps that kind on today's route) |
| `DARKBLOOM_QWEN4_GATHER_CAPACITY` | on (A3B) | `off` | The shared K/V gather of a batched dense decode step (exact multirow rows' bank call, `PagedLayerCache.sharedRowWriteAndGather`) is allocated at the step's exact key count again, a size that grows every step and so misses MLX's buffer cache every step (a fresh MTLBuffer per QSA layer). The default allocates it at the key count rounded up to 1,024 (`PagedGatherCapacity`, `PagedSegmentTransfers.gatherCombined(capacity:)`): the same values in the first columns, zeros after them that no consumer reads (every reader takes its rows' ranges), so the same bits. Every other model family keeps the exact size |
| `DARKBLOOM_QWEN4_SPARSE_ROWS_BATCH` | on for A3B on M5 Ultra; `1` opts in A3B on M5 Max or Flash-Next on Ultra | `off` | An exact multirow decode step's rows past the 2,048-token QSA budget attend one by one again: each row gathers its selected K/V into arrays of its own and runs the parallel QK score kernel and the ordered PV kernel on a one-query grid. The default (`Qwen4ExpBatchedSparseQSA`, stage A) keeps each row's selection and gathers the same rows into its own slot of one shared destination (`PagedSelectedBlockBatch`; `PagedLayerCache` / `PagedSequenceKV` sibling methods with the same write, position advance and plan cache), then runs the same two kernels once over every deferred row: the one-row sources with each threadgroup's arrays offset to its row. BIT-IDENTICAL per row; taken only on GPUs it was measured on (`applegpu_g17d` Ultra, `applegpu_g17s` Max), and each kind (GQA, dtype, value partitions) checks itself against the one-row kernels at load (`[qwen4-sparse-rows]`; an unchecked or mismatched kind keeps per-row attention). Quantized or unsegmented pools, the pipelined decode core, and MTP verify windows (2 to 6 query rows) keep today's per-row path in stage A. Same tokens either way |
| `DARKBLOOM_QWEN4_SPARSE_ROWS_SELECT_BATCH` | on (A3B on M5 Ultra (M5 Max requires explicit `1`) with sparse row batching and decode selector enabled) | `off` | Off restores per-row selection while retaining stage A attention. Stage B batches selection before writing and gathering rows in order. Unchecked or mismatched kinds keep per-row selection. |
| `DARKBLOOM_QWEN4_DENSE_DECODE_READ` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | A one-request QSA window below the budget (a decode token, or an MTP verify window on the causal vector call) attends through `updateAndAttend` again: its attended range is gathered into a zero-filled destination (`PagedSegmentTransfers.gatherCombined`), and its K and V halves are copied out (two takes). On, the Qwen4 attention calls `PagedLayerCache.qwen4AttendDense` (an additive method that declines, before any state change, outside one row of a segmented native pool on a Qwen4 QSA layer). It runs `updateAndAttend`'s own sequence for that case with one difference, the read (`PagedCoveringRangeGather`): the first segment pass writes every column (no zero fill), the K and V are views of the one gather, and the completion witness and fence publication are the same. Three fewer launches per QSA layer; the same rows into the same SDPA: BIT-IDENTICAL |
| `DARKBLOOM_QWEN4_CPU_PRERAMP` | `first` for `qwen4_moe` (`0/off/false/no` disables); off for other Qwen4 models | `first`, `linger`, `linger:<ms>` | The first step after the engine idles >= 0.1 s runs its single-threaded graph build and encode on a CPU that has dropped its performance state (+8 to +21 ms at 0.2-2 s idle). `first`: a parked helper thread keeps one core busy from that forward's start until the next forward starts or 60 ms. `linger[:W]` (W ms, default 1000, 100-5000): also, once no forward has started for 50 ms, until W ms after the last forward ended or a forward starts. Scheduling only, no tensor touched: tokens are identical. Power: <= 60 ms of one core per post-idle request, plus <= W per idle period with `linger`; nothing while steps run back to back |
| `DARKBLOOM_QWEN4_DENSE_ROWS_READ` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | An exact multirow decode step's dense rows (two or more rows below the QSA budget, one token each) write and read their bank K/V through `updateAndAttend` again: one segment write per segment their new columns touch (each copying the transposed K/V first), a zero-filled gather destination, and one segment read per segment their ranges touch. On, `PagedLayerCache.qwen4AttendRowsDense` runs the same sequence with `PagedBoundRowsTransfer`: one strided write and one gather per segment binding batch (1/4/8/17 segments), the gather's first pass writing every column including the zero tail. Same slots, bytes, completion witness and fence publication, same rows SDPA: tokens are identical. About 25 fewer chained launches per QSA layer at c8 |
| `DARKBLOOM_QWEN4_ASYNC_INDEXER_RELEASE` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | Clearing a paged cache's QSA index side-state (the engine's idle branch unbinding a finished row, a batch scope ending) frees the arrays on the caller's queue again: after a long row that took ~13 ms on the engine queue, and the next request's enqueue waited behind it. On, the caches Qwen4 writes the side-state to are marked `qwen4AsyncIndexerRelease` and the arrays drop on `CBv2Qwen4IndexerRelease`'s serial utility queue; engine shutdown waits for pending releases before the memory owner closes. Frees only: tokens are identical. `CBv2RequestTiming.enqueueBacklogNanos` shows any engine-queue backlog at enqueue |
| `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | Steps carrying prompt work build and submit their whole graph at once again. On, the Qwen4 model opts in (`CBv2PromptLayerSubmissionModel`) and, when neither the engine config nor `DARKBLOOM_CBV2_LAYER_SUBMIT` sets a stride, the engine submits those steps at every layer boundary (`CBv2LayerSubmission`, stride 1), so the GPU starts while the host builds the rest: the first prefill step after idle was 4-11 ms shorter in QUAL's A/B. Decode-only steps are unchanged. Evaluation order only: tokens are identical. Every other model family keeps the shared default |
| `DARKBLOOM_QWEN4_IDLE_WAKE` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | An idle engine re-polls for work every 1 ms again (~750 wake-ups a second; 3.6 % of a core on an idle provider in QUAL's f17iw-iwq) and picks an enqueued request up at its next poll. On, the Qwen4 model opts in (`CBv2IdleWakeModel`): `EngineLoopV2.enqueue` supersedes the pending idle recheck and steps at once, and after 100 ms of true idle (no work, not draining) the recheck runs every 25 ms (and from 1 s every 200 ms: `DARKBLOOM_QWEN4_IDLE_WAKE_LONG_BACKOFF`). With work waiting or while draining it keeps 1 ms. QUAL's gate: wake-ups ~750 -> ~55 a second, idle CPU 3.6 % -> 1.7 % of a core, admission after idle 1.30 -> 0.15 ms, TTFT unchanged, heartbeat held. Scheduling only: tokens are identical. Every other model family runs today's code |
| `DARKBLOOM_QWEN4_IDLE_WAKE_LONG_BACKOFF` | on (A3B, where `DARKBLOOM_QWEN4_IDLE_WAKE` runs; an `on` word also extends it to Flash-Next) | `off` | Under the idle wake, a truly idle engine keeps rechecking every 25 ms however long it idles, and the residency heartbeat can fire up to 25 ms late. On, the Qwen4 model opts in (`CBv2IdleWakeModel.cbv2IdleWakeLongBackoff`): from 1 s of true idle the recheck runs every 200 ms, never past the heartbeat's due time (so the heartbeat fires on time). QUAL f17ib-ibq: idle CPU 16.6 -> 14.5 ms/s, wake-ups ~56 -> ~18 a second; tokens, heartbeat and admission unchanged. Scheduling only: tokens are identical |
| `DARKBLOOM_QWEN4_IDLE_WAKE_COALESCE` | on (A3B, where `DARKBLOOM_QWEN4_IDLE_WAKE` runs; an `on` word also extends it to Flash-Next) | `off` | A kick that wakes an idle engine steps at once, before the rest of a concurrent burst has been enqueued: the first rows are admitted in one prefill step and the rest wait for a second (build 30: B8 first two rows 69 ms, the other six +8.2 ms over one wave). On, the Qwen4 model opts in (`CBv2IdleWakeModel.cbv2IdleWakeCoalesce`): that kick steps 0.4 ms after the latest enqueue, at most 1.5 ms after the kick, so the burst is admitted in one step as with the old 1 ms recheck; a lone request is admitted after ~0.4-0.6 ms. A busy engine is unchanged. Scheduling only: tokens are identical |
| `DARKBLOOM_QWEN4_QSA_DECLARE_NATIVE` | on (A3B; an `on` word also prices Flash-Next natively, which otherwise keeps the float32 / int64 envelope) | `off` | Admission prices each QSA layer's indexer side-state as before: float32 raw and pooled index keys and three int64 position planes (5,312 B per token a layer at 128-wide keys, ratio 4, over 8 allocations). On, it prices the dtypes the build stores: keys at the wider of the activations' and the indexer projection's dtype (pooled keys also the k-LayerNorm's), positions at three int32 planes (A3B bf16: 2,656 B a layer, 26,560 B per token over 10 layers). The same envelope, granularity and padding; memory only, every token is the same |
| `DARKBLOOM_QWEN4_QSA_DECLARE_TIGHT` | on (A3B; an `on` word extends it to Flash-Next) | `off` | Admission prices a QSA layer's indexer side-state (raw keys, positions, pooled bank) at eight allocations a buffer with 8,192 tokens of padding: four states (current/successor plus two rolling retained) each at 2 x (length + one 8,192-token growth step), from when the capacity buffers doubled. On, four allocations with 16,384 tokens of padding: the same four states at the real growth bound, since `Qwen4ExpIndexCapacity.growthCapacity` keeps every index buffer within `roundUp(tokens + 16,384, 8,192)` rows (prompt chunks, decode appends, MTP windows and rollbacks, restores, the dense cohort bank, the pooled bank). A3B's QSA side-state goes from 26,560 to 13,280 B a token (plus a fixed ~0.33 GB a request), so more tokens are admitted; nothing at runtime changes |
| `DARKBLOOM_QWEN4_QSA_SCORE_TILE` | on (A3B; an `on` word also tiles Flash-Next) | `off` | Parent switch: off removes the 256 MiB score cap entirely. Leave enabled for the parent budget. |
| `DARKBLOOM_QWEN4_QSA_SCORE_BALANCE` | on only for A3B on M5 when the budget shrinks the chunk | `off` | Off restores the parent capped grid (1,984 + 64 rather than 1,024 + 1,024 at 131,076 keys). Tail width can affect NAX eligibility. |
| `DARKBLOOM_QWEN4_QSA_GATHER_V2` | on only for A3B on M5 Ultra (M5 Max requires explicit `1`) | `off` | Off restores scalar fused gather, full scans/uploads on table changes and decode-only batching. Leave `QSA_FUSED_GATHER` enabled to exercise parent fused copies. |
| `DARKBLOOM_QWEN4_MIRROR_BOUNDED` | on only for A3B on M5 Ultra (M5 Max requires explicit `1`) | `off` | Off restores geometric uncharged mirror growth. Leave `PREFILL_MIRROR_GROW` enabled; disabling that switch allocates the maximum instead. |
| `DARKBLOOM_QWEN4_INDEX_CAPACITY_V2` | on only for A3B on M5 Ultra | `off` | Off restores pooled doubling, logical slices on rewind, parent assistant trim and explicit B1 assistant sidecar evaluation/accounting. |
| `DARKBLOOM_QWEN4_PREFILL_GATHER_SCRATCH` | on (A3B; an `on` word also bounds Flash-Next's, which otherwise keeps today's) | `off` | A prompt chunk the prefill mirror does not serve (mirror off, refused or past its arming rule) gathers the row's history and concatenates the chunk, and the lazy graph keeps about 2.7 layers of those ranges alive (5,850 B a token at 1M); admission then declares three times the bounded range (6,144 B a token for A3B). On, the chunk is written first and the row's range gathered once, and that QSA layer evaluates its output before the next builds, so one layer's range is alive (2,048 B a token, declared once a request). The same rows are attended, so every token is the same |
| `DARKBLOOM_QWEN4_PREFILL_GATHER_VIEWS` | on (A3B; an `on` word extends it to Flash-Next's bounded gather) | `off` | The bounded prompt-chunk gather's K and V as two copies: the paged gather returned them through integer subscripts (`take`s), each half the range, filled while the combined gather destination was still live, so a gathered QSA layer held two ranges' bytes during its attention (3.94 GiB at 1M; PROVIDER's census). On, K and V are views of the one combined gather. The same values, so every token is the same |
| `DARKBLOOM_QWEN4_PREFILL_STATE_TIE` | on (A3B; an `on` word extends it to Flash-Next) | `off` | A prompt window's staged GDN and PLE recurrent states left lazy until the chunk's transaction evaluates them at its end: until then each GDN layer's staged conv state (`contiguous(qkv[.., S-3..., ..])`) keeps the layer's input projection (48 MiB a GDN layer for A3B at a 2,048-token chunk), and the PLE layer's keeps `normed` and concatenates the whole window at the chunk's end for its last rows (PROVIDER's census: +0.15 GiB per QSA interval, about 2 GiB by the last layer). On, each layer's output `depends` on its staged states, so they are computed with the layer (the same kernels in another order, no sync), and PLE takes its conv state from `normed`'s own last rows when the window has that many (always for A3B's 9-row state past the 16-row verification widths) and the dtypes match, else the concatenation. Prompt windows only; every bit is the same |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR_CHARGED` | on (A3B; an `on` word also charges Flash-Next's mirror, which otherwise keeps today's) | `off` | The uncharged prefill mirror: armed while one layer's mirror for the row's maximum length fits 1/80 of memory, grown with the prompt (2x the rows held), dropped when the bank rebinds without its row (so a row prefilling between other rows' decode steps reseeds it with a whole-history gather at every chunk). On, the mirror is allocated once for the row's admitted prompt (it is released at the row's first decode or verification window, so it never holds decode tokens), its K and V bytes are reserved through admission first (a refused reservation serves the chunk with the bounded gather, the same rows), and it stays while its row lives until that first window, the row's release (a cancelled or aborted prompt returns its reservation at once) or the cache goes. Every token is the same. A3B's tight backlog line relies on this charge: its `off` value also returns the backlog to the partitioned declaration (`DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED`) |
| `DARKBLOOM_QWEN4_SKIP_FINAL_SUFFIX_MIRROR` | on (`1` or unset) | `0` | With the master prefill mirror switch unset, exact `0` restores ordinary mirror eligibility for the final suffix of a warm prefix. By default a row without a live mirror gathers its history directly. Cold multi-chunk prompts and live mirrors keep the usual path. Applies to charged and uncharged rows. |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR_NEEDS_ADMISSION` | on (A3B; an `on` word extends it to every Qwen4 family's charged mirror) | `off` | A charged prompt mirror on a paged pool with no admission bound (`PagedKVPool.memoryAdmission` nil) takes no reservation (`reserveQwen4Mirror` came back empty) and is made anyway: uncharged, and because a charged mirror skips the 1/80-of-memory arming rule, unbounded. On, that reservation is refused (`PagedLayerCache.qwen4MirrorRequiresAdmission`), so the chunk takes the bounded gather, the same rows. Production pools are segmented and bind the engine's admission, so this is insurance. Every token is the same |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR_KEEP` | on (wherever the mirror is charged: A3B, or Flash-Next with the charged mirror's `on` word) | `off` | A decode or MTP-verification call through `PagedLayerCache.updateAndAttend` (Qwen4's below-budget dense decode, the A3B multirow bank), and a one-token or compact selected-KV write (`updateKVAndAdvanceOffsets`, `qwen4UpdateAndGatherSelectedKV`; they drop mirrors since main's prompt-mirror fix, 5c306030), drops EVERY prefill mirror on the layer cache, including the charged mirror of another row still in its prompt: in a mixed step (a row decoding densely beside a long prompt) the long row's next chunk then makes a new mirror and seeds it with a whole-history gather per QSA layer, a per-chunk cost that grows with its context (about +106 ms a chunk at 441K, +20 at 128K). On, such a call drops its bound rows' mirrors and every uncharged one, and keeps a charged mirror of an unbound row that is not released. Every other family's mirrors are uncharged, so they drop as before. Every token is the same |
| `DARKBLOOM_PREFIX_CHECKPOINT_GENERATED` | off | `1`, `true`, `yes` or `on` (trimmed, any case) | Terminal generated-token complete checkpoints for plain decode: a decode range ending on a 256-token boundary past the prompt stages that boundary beside the prompt-retained checkpoints (at most two rolling terminal positions), and a natural `stop`/`length` donation publishes the full confirmed token vector including the last sampled token, so the terminal position is below `tokens.count` and its block is in the provider's chain hash. Off publishes only prompt tokens and stages no terminal boundary. MTP decode steps stay excluded until assistant checkpoint continuity is qualified; Qwen4 decode-vs-prefill parity and verbatim-render adoption remain unqualified, so keep it off in serving |

The Qwen4 MoE prefill tensor-unit switches (BATCH, `Qwen4ExpNAXGateUp`):

| switch | default | setting it | accepts |
|---|---|---|---|
| `DARKBLOOM_QWEN4_MOE_NAX_GATEUP` | on where the GPU has tensor units (never in XCTest processes, see `_NAX_DEVICE_TESTS`) | off: the A3B prefill expert GEMMs (gate/up, down) keep MLX's sorted gather QMM instead of `Qwen4ExpNAXGateUp`; same bits either way (each kernel kind is self-checked against the stock graph on its first call) | `off` |
| `DARKBLOOM_QWEN4_MOE_NAX_ROWMAP` | on | off: gate/up reads the route sort's replicated token rows instead of the token rows through the sort map | `off` |
| `DARKBLOOM_QWEN4_MOE_NAX_SWIGLU` | on | off: gate/up writes the `[rows, 2n]` product and the compiled `silu(gate) * up` runs as its own pass | `off` |
| `DARKBLOOM_QWEN4_MOE_NAX_DOWN` | on | off: the down projection keeps MLX's sorted gather QMM | `off` |
| `DARKBLOOM_QWEN4_MOE_NAX_GATEUP_BM128` | off | on: gate/up windows of at least 1,024 prompt tokens use the compiled 128-row tile schedule; the down projection and narrower windows keep 64 rows; unset or off restores the parent 64-row schedule | `on` |
| `DARKBLOOM_QWEN4_NAX_DEVICE_TESTS` | unset | `1`: a test process (XCTest loaded) may run the A3B MoE NAX kernels and their device tests; production processes ignore it | `exact 1` |

Without the opt-in switch, the MoE NAX schedule and diagnostics are build-time settings: 64-row tiles,
single-buffered weight tiles and tiles on the grid's x in groups of 32, with the first-call self-check. The opt-in
`DARKBLOOM_QWEN4_MOE_NAX_GATEUP_BM128` environment switch selects the compiled 128-row guard for wide gate/up
windows; down and narrow windows keep 64 rows, and its off value restores the parent 64-row schedule. A
diagnostic build may pass `-Xswiftc -DQWEN4_NAX_DIAG_BM128` (128-row tiles), `-DQWEN4_NAX_DIAG_DB` (double-buffered weight tiles),
`-DQWEN4_NAX_DIAG_GX0` (MLX's grid), all with the same bits, `-DQWEN4_NAX_DIAG_CHECK_ALL` (every call compared
with the stock graph) or `-DQWEN4_NAX_DIAG_SELFTEST` (the device self-test on the first MoE prefill call).

Rows added with the prefill lane's merges:

| switch | default | flipping it | accepts | reach |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_QSA_INDEXER_STAGED` | on | off: the indexer score kernel reloads the pooled-key tile for each of the four heads (the canonical kernel; the same scores) | `off` | Qwen4 (indexer scores at every query width) |
| `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT` | on | off: the canonical top-512 kernel (four 8-bit radix passes, six reads of each score row; the same indices and order) | `off` | Qwen4 (prompt-chunk top-k) |
| `DARKBLOOM_QWEN4_GDN_PREFILL_MODULE` | on | off: one-request prompt windows of more than 16 rows run `Qwen35GatedDeltaNet.cbv2Recurrent` again (the same output and states) | `off` | Qwen4 GDN layers (`qwen4L2`) |
| `DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT` | on | off: GQA 8 prefill tiles on the key-major Steel sparse kernel, whose second simdgroup multiplies padding rows (the same bits) | `off` | A3B (GQA 8 prefill tiles) |
| `DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_K` | K staged per simdgroup | `direct`: the split kernel reads K straight from the arrays instead (the same bits; A/B only) | `direct` | A3B (GQA 8 prefill tiles), lab |
| `DARKBLOOM_QWEN4_QSA_POOLED_INCREMENTAL` | on for `qwen4_moe` decode and verification windows (with 8860649b), off for the other Qwen4 targets | an `off` word: decode and verification windows re-pool the whole indexer history whenever one completes a block; an `on` word: the incremental bank for every Qwen4 target | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_GDN_PREFILL_PREWORK` | on | off: prompt windows run the composed conv-input concat, depthwise conv, SiLU, split and q/k L2 launches again (the same q, k, v and conv state) | `off` | Qwen4 GDN layers (`qwen4L2`, 128-wide heads, bfloat16) |
| `DARKBLOOM_QWEN4_MTP_GRAMMAR` | on (A3B, once the provider lists it for grammar-aware MTP) | `off` | Qwen4 grammar-constrained rows (tool-call frames, whole constrained requests) target-only, as before: the provider leaves `CBv2MTPConfig.constrainedSpeculation` off for Qwen4 builds, so a constrained row neither drafts nor verifies and a c2-c4 cohort holding one decodes plain. On, they draft and every verified column is sampled by the row's own constrained sampler (`mtpSampleAndConfirmConstrainedPrefixes`); by default only while such a row is the one decode row (`DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE`). Read by the provider (`SDKFeatureDefaults`), not in the SDK: Qwen4 grammar-aware MTP is on only while neither this switch nor the shared `DARKBLOOM_CBV2_MTP_GRAMMAR` is `0` (either at `0` turns it off; a `1` on the shared switch never overrides this one's `0`) |
| `DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE` | on (A3B) | `off` | Under grammar-aware MTP (`DARKBLOOM_QWEN4_MTP_GRAMMAR`), a grammar-verified row (a token constraint outside an opted-in free span) drafts in cohorts too: a c2-c4 cohort holding one drafts with every row. On, such a row drafts only while it is the plan's one decode row (or one of two, under `DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR`); a larger plan that holds one cannot speculate (`constrainedRowsDraftOnlyAlone`, counted as controller fallback `grammar_cohort`), exactly as when grammar-aware MTP is off and that row is ineligible: the depth controller sees the same ineligible plan, with no offered or exploration depth and no cost or cadence sample, so the neighbours find it as a target-only cohort leaves it. Policy only: tokens are the target's either way |
| `DARKBLOOM_QWEN4_MTP_GRAMMAR_GROUPS` | off (A3B) | `0` | Exactly `1` drops the alone rule, as `DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE=0` does: a cohort of any size that holds a grammar-verified row drafts with every row. The older key wins where it is set. Policy only: tokens are the target's either way |
| `DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR` | on (A3B) | `off` | Under the alone rule (`DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE`), a grammar-verified row drafts only as the plan's one decode row: a c2 cohort holding one runs plain. On, it also drafts beside exactly one decoding neighbour (`constrainedRowsMaximumDraftRows` 2); three or more rows still run plain. Policy only: tokens are the target's either way |
| `DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE` | on (A3B) | `off` | The MTP head's declared QSA index side-state (`DARKBLOOM_QWEN4_MTP_STATE_SPECS`) priced at float32 raw keys, three int64 position planes and float32 pooled keys (`IndexPricing.envelope`). On, it is priced at the dtypes the head stores, as the target's is under `DARKBLOOM_QWEN4_QSA_DECLARE_NATIVE` (`headIndexPricing`): raw keys at the wider of the head's activations and each indexer projection's output dtype, the pooled bank also at the k-LayerNorm weights' dtype, positions at three int32 planes. A3B (bf16): the index families' 2,120 B a token become 1,060, and the head's declared rate 22,764 B a token becomes 21,704. The copies, growth step and padding are unchanged. Unset: on for `qwen4_moe`, off for Flash-Next; `1/on` sets it for every Qwen4 target. Admission only: tokens and allocations are unchanged |
| `DARKBLOOM_QWEN4_MTP_STEP_COMPACT` | on (A3B) | `off` | The engine also compacts the queued history of the rows an MTP step observes outside a round (seeds, non-drafting decode neighbours, prompt chunks; `compactsStepObservedHistory`), at that step's finalize, as it compacts ordinary-decode history (`DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT`, which it needs): every eight queued one-row views of the step's shared decode buffer are copied into one buffer. Off, a row that seeds step after step keeps one view, and with it that step's whole decode buffer, per token until its next round: every row of a cohort held at depth zero (cohort cap, a protected span with grammar-aware MTP off, the controller) once ordinary-decode history is off (`DARKBLOOM_TTFT_QWEN_MTP_CHAINED=0` or `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0`); with it on (the default) only decode rows of mixed prefill steps held at depth zero seed, until the next ordinary step compacts them. Same rows in the same order; drafts and tokens unchanged. Unset: on for `qwen4_moe`, off for Flash-Next; `1/on` for every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_STEP_HISTORY_STORAGE` | on (A3B) | `off` | A decode row inside an MTP step feeds the head's history only when its KV takes speculative writes (`stepHistoryRequiresSpeculativeStorage`), as ordinary-decode history already requires; such a row can never draft, so its history would only queue. Off: such rows' history is still taken inside MTP steps. Tokens unchanged. Unset: on for `qwen4_moe`, off for Flash-Next; `1/on` for every Qwen4 target |
| `DARKBLOOM_MULTI_MODEL_SPECULATIVE_DRAFTS` | off | `1` | SDK-only multi-model speculative draft creation coordinator: exact `1` lets coordinated `ChatSession` slots create auxiliary draft models within one shared resident budget; unset or any other value keeps the parent path with no loader call. No token/cache change. |
| `DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT` | on (A3B; an `on` word extends it to Flash-Next) | `off` | The MTP head's trusted hidden backlog (committed target residual rows, `DARKBLOOM_QWEN4_MTP_STATE_SPECS`) declared as a partitioned family: each row at the allocator's worst ratio for its bytes (32,768 B for A3B's 16,384-B row under 16 KiB pages), padded by 528 rows. On, where the bound holds (history compacted on both paths, `DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT` and `DARKBLOOM_QWEN4_MTP_STEP_COMPACT`, and the target's prompt cut on its fixed chunk grid): one family at what a row of a buffer of at least `historyCompactViews` rows can occupy (20,480 B for A3B), padded by `historyCompactViews + 3` buffers of `historySharedRowsBound` rows and three short buffers' extra (448 rows). A3B's MTP-on line goes from 73,908 to 61,620 B a token. Admission only: tokens and allocations are unchanged. The lower line relies on the charged prompt mirror reserving a mirrored prompt's bytes on its own (`Qwen4PrefillMirrorTests` pins the charge through admission), so `DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED` (on) declares the partitioned backlog whenever the mirror stops reserving its bytes; rolling both back together is no longer needed |
| `DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED` | on (wherever `DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT` applies; it only narrows it) | `off` | The tight backlog regardless of the target's prompt mirror. A3B's lower line leaves a mirrored prompt's 2,048 B a token per QSA layer to the charged mirror's own reservation (b1 + b3 build: held memory 0.65 GiB above the line for one 128K prompt, 1.8 GiB at a 72 GiB cap, 8.0 GiB at 1M, each covered by that reservation), so the charge's `off` rollback (`DARKBLOOM_QWEN4_PREFILL_MIRROR_CHARGED=0`: an uncharged mirror of up to 1/8 of memory across the 10 QSA layers, or past the rule with `DARKBLOOM_QWEN4_PREFILL_MIRROR=1`) would leave it outside admission. On, the tight backlog applies only while the mirror reserves its own bytes (`Qwen4ExpPrefillMirror.reservesItsBytes`: charged, or no prompt mirror), so that rollback alone declares the partitioned backlog again (A3B's MTP-on line back to 73,908 B a token). Admission only: tokens and allocations are unchanged |
| `DARKBLOOM_QWEN4_PREPARE_MTP_KERNELS` | on (`qwen4_moe`) | off: skips bounded Metal warm-ups in `Qwen4ExpTextModel.prepare()` (GDN, PLE, MoE, hyper-connections, prefix QMV and `CBv2TopTwo`) and `Qwen4ExpInlineMTPAssistant.load` (MTP forward, cohort acceptance and draft logits). PLE, MoE and MTP forward cover one through four decode rows; `DARKBLOOM_QWEN4_MULTIROW=0` limits warm-ups to solo shapes. Tokens are unchanged. | `off` | `qwen4_moe` |
| `DARKBLOOM_QWEN4_PAGED_SEGMENT_TAIL` | on (qualified M5 A3B 512 MiB pools, length ≥ 32,768, grant ≥ 512 MiB) | `off`: restores the parent power-of-two tail decomposition (`PagedKVSegmentTailPolicy.powerOfTwo`) instead of one bounded-quantum tail segment (`DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB=64` also restores it). Same tokens and exact math. | `off` | A3B |
| `DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP` | on | `off`: restores duplicate resident hybrid prefix KV publication when a resident entry already covers the donor's prefix and checkpoints (`CBv2HybridPrefixPublicationDedup`). Same tokens and lookup results. | `off` | CBv2 hybrid prefix bank |
| `DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM` | on | `off`: disables process-wide idle MLX freed-buffer cache trimming after 5 s of continuous whole-process CBv2 idle (`CBv2IdleAllocatorCacheTrimConfig`). Active weights and KV are untouched. | `off` | CBv2 engines |
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR` (`_CACHE_HIGH_MB`, `_RESOURCE_HIGH_PERCENT`, `_COOLDOWN_MS`) | off (pending B4/64K decode and TTFT A/B) | `1` | Release finalized graph roots. Sample every 50 ms; trim at 2 GiB cached under 80% memory pressure or 80% resource count, 1,000 ms cooldown. Explicit cache thresholds bypass byte pressure. | CBv2 engines |
| `DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2` | on (segmented pools) | `off`: restores the flat page-map and parent segmented free-page allocator (`CBv2PagedAllocatorV2`). Same KV contents and tokens. | `off` | segmented CBv2 paged pools |
| `DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE` | on | `off`: builds fresh segment `bounds`/`value_offsets` metadata arrays per segmented gather/scatter pass (`PagedSegmentBindingCache`). Bit-identical. | `off` | segmented CBv2 paged pools |
| `DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE` | on | `off`: restores the scalar quantized checkpoint row encoder (`CBv2CheckpointRowEncodeFastPath`). Byte-identical. | `off` | quantized checkpoint export |
| `DARKBLOOM_MMAP_WEIGHTS` | off (pending the Gemma 4 gate and decode A/B) | `1` | Lazy `MAP_PRIVATE` shard mappings with parked warm reuse (`MappedWeightResidency`) and owned storage for tiny Metal arguments. | safetensors checkpoint load |
| `DARKBLOOM_GEMMA4_VISION_POS_GATHER` | on | `off`: restores the one-hot matmul for Gemma 4 vision 2D position embeddings (`Gemma4VisionPositionEmbeddingGather`). Bit-identical. | `off` | Gemma 4 VLM |
| `DARKBLOOM_CBV2_CHAIN_PAST_DEFERRED_WAITERS` | on | `off`: breaks chained decode whenever any waiting row exists even if deferred (`CBv2SchedulerConfig.chainPastDeferredWaiters`). Identical step plans and tokens. | `off` | CBv2 scheduler |
| `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS` | on | `off`: forces a synchronized seed whenever a positive-depth MTP plan mixes carry-ready and carry-missing rows (`CBv2MTPMixedCarryRounds`). Identical target tokens. | `off` | CBv2 MTP |
| `DARKBLOOM_PREFIX_MEDIA_BLOCK_KEYS`, `DARKBLOOM_PREFIX_SHARED_MEDIA_PREFIX`, `DARKBLOOM_PREFIX_RECURRENT_PROMPT_END`, `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT` | off (ZDR `memoryOnly` enforcement is always on) | `on`: opts into media block-key v2 hashing, cross-media pre-image text prefix sharing, unaligned prompt-end sub-block capture, or mandatory tenant salt (`CBv2PrefixFeatureFlags`). | `on` | CBv2 prefix cache |
| `DARKBLOOM_NAX_CHIP_ENABLEMENT`, `DARKBLOOM_NAX_PROOF_LEDGER` | off (`DARKBLOOM_NAX_CHIP_ENABLEMENT` unset = no-op) | `DARKBLOOM_NAX_CHIP_ENABLEMENT=1` enables per-chip NAX kernel proof enforcement (`NAXKernelEnablement`); `DARKBLOOM_NAX_PROOF_LEDGER` sets the proof-ledger path (no-op unless `DARKBLOOM_NAX_CHIP_ENABLEMENT=1`). | `on` / path | NAX kernels |
| `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC` | off (exact `1` opt-in) | unset or any value other than exact `1`: the parent legacy-order top-512 kernel (`DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0` restores the canonical kernel) | `1` | Qwen4 legacy-order top-512: 256-thread coalesced 3-pass 11-bit radix with reversed output store; same selected set, `(key desc, index desc)` tie rule and strictly descending uint32 order. No V2/decode-selector path change |

## Engine profiler (CBv2)

| switch | default | setting it | accepts |
|---|---|---|---|
| `DARKBLOOM_CBV2_ENGINE_PROFILE` | off | `on`: per-engine phase profiler and fixed low-cardinality counters (`EngineProfilerV2`), with receipt schema `docs/engine-v2/engine-profile-receipt.schema.json`. An explicit `CBv2EngineLoopConfig.engineProfile` wins; `enabled == false` forces it off. Off hooks are one nil-optional check with no clock read, allocation, lock, or counter update; tokens and scheduling are unchanged. | `on` |

## Additional Qwen4 controls

These options describe builds that include the corresponding SDK changes.
The tables give parser defaults. They do not imply that an installed service
forwards a key or that a kernel passed its shape, hardware or load checks.
An on word means `1`, `true`, `yes` or `on` unless a row specifies other values.
Diagnostic shortcuts can change output and must be excluded from parity checks.

The release threshold for `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS` is `5`.
The additional Ultra depth recipe requires an explicit `5` paired with
`DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH=1`. The SDK default alone does not
supply that explicit pair. The additional Ultra recipes use the exact
`qwen4_moe` or `qwen4_moe_text` model type. They do not replace the release
M5 Max rules for selector V2 and batched sparse verification. The wide path
requires stage B and V2. The overlay requires both members of its pair.

For plain long-context selection, check the effective selector and its
fallback. A refresh stride of two reuses selections and requires separate
quality checks. Where supported, `force` skips the timing comparison only.
It cannot override eligibility or a failed numerical check. Load-time probes
are distinct from serving dispatch.
### Scheduling and verification

| Switch | Default | Input and scope |
|---|---|---|
| `DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET` | off | trimmed positive decimal integer (surrounding whitespace ignored). unset, 0, negative, non-numeric or empty leaves it off |
| `DARKBLOOM_QWEN4_MTP_PREWARM_ENVELOPE` | off | An on word requests additional warm-up shapes on M5 Ultra (`applegpu_g17d`). |
| `DARKBLOOM_QWEN4_MTP_DEPTH_POLICY` | off | An on word caps one-row drafts at two and two- to four-row drafts at one each. Five or more rows decode directly. |
| `DARKBLOOM_QWEN4_MTP_COHORT_SMALL_PLAN_CAP` | off | An on word caps eligible one- and two-row plans at two and one drafts respectively. |
| `DARKBLOOM_CBV2_PREFILL_HOLD_WAITERS` | off | trimmed non-negative decimal integer 0...64, or trimmed case-insensitive `on`/`true`/`yes` for 0. unset, `off`, negative, >64 or malformed leaves it off |
| `DARKBLOOM_CBV2_MULTI_DECODE_HOLD_CAP` | off | trimmed non-negative decimal integer 0...1,000,000. unset, negative, >1,000,000 or malformed leaves it off |
| `DARKBLOOM_CBV2_DECODE_PRIORITY` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` enable. any other set value disables |
| `DARKBLOOM_CBV2_PREFILL_DECODE_MAX_ROWS` | off | trimmed integer 1...8. unset, 0, negative, out of range or malformed leaves it off |
| `DARKBLOOM_CBV2_PREFILL_DECODE_BUDGET` | off | trimmed integer 1...1,000,000 work units. unset, 0, negative or malformed leaves it off |
| `DARKBLOOM_CBV2_DECODE_FIXED_COST` | 41 | trimmed integer 1...10,000. absent or malformed keeps 41 |
| `DARKBLOOM_CBV2_DECODE_ROW_COST` | 16 | trimmed integer 1...10,000. absent or malformed keeps 16 |
| `DARKBLOOM_CBV2_PREFILL_TOKEN_COST` | 1 | trimmed integer 1...10,000. absent or malformed keeps 1 |
| `DARKBLOOM_QWEN4_PREFILL_SLICE_LAYERS` | off | trimmed positive integer `n` (clamped to 1024). unset, 0, negative or malformed leaves it off |
| `DARKBLOOM_QWEN4_PREFILL_SLICE_PENDING_ROWS` | 1 | trimmed positive integer `n` (clamped to 8). absent or malformed keeps 1 |
| `DARKBLOOM_QWEN4_PREFILL_TAIL_ALIGN` | on | Company-invariant grid, steps without decode rows, partial-prefill cap other than 1. A prompt whose short last cell would finish one plan before its peers waits one plan, so every prompt samples in the same step; each request waits at most once, the joint step holds at most one cell, and no cut moves. trimmed, case-insensitive `0`, `false`, `no`, `off` turn it off; unset or any other value leaves it on. Read once per process |
| `DARKBLOOM_QWEN4_MTP_ALLOW_DEPTH7` | off | An on word requests draft depth seven and verify width eight. Requires independent parity checks. |
| `DARKBLOOM_QWEN4_MTP_COHORT_NEXT_STATE` | off | An on word selects the target residual estimate for multirow prefold. |
| `DARKBLOOM_QWEN4_MTP_LIST_PRUNE` | off | An on word enables pruning of the compact draft list. |
### Attention diagnostics

| Switch | Default | Input and scope |
|---|---|---|
| `DARKBLOOM_QWEN4_QSA_DIAG_SKIP_SELECTOR` | off | Debug builds only. Release builds ignore this setting. on word enables. unset/off disables |
| `DARKBLOOM_QWEN4_QSA_DIAG_SKIP_SCORE` | off | Debug builds only. Release builds ignore this setting. on word enables. unset/off disables |
| `DARKBLOOM_QWEN4_QSA_DIAG_SKIP_TOPK` | off | Debug builds only. Release builds ignore this setting. on word enables. unset/off disables |
| `DARKBLOOM_QWEN4_QSA_DIAG_SKIP_ATTEND` | off | Debug builds only. Release builds ignore this setting. on word enables. unset/off disables |
| `DARKBLOOM_QWEN4_QSA_DIAG_GATHER_PIN` | off | Debug builds only. Release builds ignore this setting. on word enables. unset/off disables |
| `DARKBLOOM_QWEN4_QSA_DIAG_TOPK_PARTS` | off | Debug builds only. Release builds ignore this setting. positive decimal integer caps the two-stage top-k partition count. unset/malformed keeps the default |
| `DARKBLOOM_QWEN4_QSA_DIAG_TOPK_SINGLE` | off | Debug builds only. Release builds ignore this setting. on word enables. unset/off disables |
### Attention, projections and prefill

| Switch | Default | Input and scope |
|---|---|---|
| `DARKBLOOM_QWEN4_QSA_POOLED_BANK_KEEP` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` enable. unset, `0`/off words or other values keep the original paths |
| `DARKBLOOM_QWEN4_QSA_POOLED_BANK_TIGHT` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` enable. unset, `0`/off words or other values keep the original growth |
| `DARKBLOOM_QWEN4_QSA_POOLED_APPEND_EVAL` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` enable. unset or other values keep the lazy append |
| `DARKBLOOM_QWEN4_QSA_GATE_FUSED` | off | trimmed `1`, `true`, `yes`, `on` or `force` (lowercased). unset, empty, `0`, `false`, `no`, `off` or anything else leaves it off |
| `DARKBLOOM_QWEN4_PLAIN_SINGLE_CB` | off | An on word requests one command buffer for eligible plain decode. |
| `DARKBLOOM_QWEN4_LAYER_SUBMIT_BATCH` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` = two layers per submit. plain integer `2`–`8` = that many layers per submit. unset, `0`, malformed or out-of-range = off |
| `DARKBLOOM_QWEN4_QSA_POOLED_INPLACE` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` enable. unset/off keeps the stock copy path |
| `DARKBLOOM_QWEN4_QSA_TOPK_PARTITIONS` | `auto` | trimmed integer `1`...`32`. unset or anything else keeps the auto count |
| `DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` enable. unset or anything else disables |
| `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE` | off | Ultra only. `32` or `64` selects the headpack variant. Only `32` pairs with pooled overlay. |
| `DARKBLOOM_QWEN4_QSA_WIDE_BN` | `32` | trimmed integer `8`, `16` or `32`. unset or any other value keeps the default |
| `DARKBLOOM_QWEN4_QSA_WIDE_GROUPS` | `2` | trimmed integer `1`, `2` or `4`. unset or any other value keeps the default |
| `DARKBLOOM_QWEN4_QSA_PACKED_SCORE` | off | trimmed, case-insensitive `1`, `true`, `yes`, `on` enable. unset/other disables |
| `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY` | off | `1` with headpack `32` for eligible single-row plain compact decode on Ultra. |
| `DARKBLOOM_QWEN4_QSA_GQA8_DEPAD` | off | `1` for matching GQA8 geometry on M5 Ultra (`applegpu_g17d`). |
| `DARKBLOOM_QWEN4_QSA_SELECT_REFRESH` | `1` (every step) | trimmed integer. only the exact value `2` enables stride-2 reuse. unset, `1` or any other value keeps the parent refresh-every-step exact selection |
| `DARKBLOOM_QWEN4_HEAD_TILE_ROWS6` | off | trimmed, case-insensitive `1`, `true`, `yes` or `on` = on. unset or any other value = off |
| `DARKBLOOM_QWEN4_DECODE_MOE_SB20` | off | `1` on M5 Ultra for two to four single-window decode rows. Excludes multirow verify. |
| `DARKBLOOM_QWEN4_SPARSE_BATCH_OPT` | off | `0`, `false`, `no`, `off`, empty or unset = off. `1`, `true`, `yes`, `on` or `all` = every W15 part. a comma or `+` list of `pipe`, `wide`, `parts`, `gather`, `verify` = those W15 parts. `b3parts16` or `b3parts8` (outside `all`. both together = off) = the B=3 decode partition screening override. any unknown token = off |
| `DARKBLOOM_QWEN4_SELECTED_KV_VIEWS` | off | exactly `1` hands the gathered keys and values of a sparse attention layer on as views of one array instead of copying each half (about 6 MB each for three verify rows). Same bytes. |
| `DARKBLOOM_QWEN4_HOST_INDEX_INTEGERS` | off | exactly `1` builds the position ramps of index appends and the block counts of a verify window on the host instead of the GPU, up to 16 rows. Integers only: the same selected blocks. |
| `DARKBLOOM_QWEN4_JOINT_KV` | off | exactly `1` writes the keys and values of all requests of a sparse attention layer in one launch and gathers their selected rows in one, instead of request by request. One request's window takes the same gather. Copies only, compared at load. |
| `DARKBLOOM_QWEN4_JOINT_INDEX` | off | exactly `1` norms and rotates the index queries of all requests of a sparse attention layer, appends their index keys and positions and pools a completed block in one launch, for windows of up to four tokens and one to four requests, texts and images. Same roundings, compared at load. |
| `DARKBLOOM_QWEN4_FINAL_HC_ROWS` | off | exactly `1` runs the final mixer of two to four requests' rows, for the target and for every draft, as one window in the two launches a lone request takes. No row looks at another; every width is compared with the rows alone at load. |
| `DARKBLOOM_QWEN4_CACHE_ATTENTION` | off | exactly `1`, with `DARKBLOOM_QWEN4_JOINT_KV=1`, lets the sparse attention of two to four requests read its selected keys and values straight from the KV pages instead of from a copy. Same bytes and arithmetic, compared at load. |
| `DARKBLOOM_QWEN4_SHORT_ATTENTION_CODE` | off | exactly `1` builds three launches of the sparse attention layers (scores from the pages, joint index, index scores) with loops instead of unrolled code: the same operations in the same order, less code to load in every step. Off keeps their text and names |
| `DARKBLOOM_QWEN4_CACHE_ATTENTION_ALONE` | off | exactly `1`, with `DARKBLOOM_QWEN4_CACHE_ATTENTION=1`, lets one request's decode and verify rows read their selected keys and values from the KV pages too, instead of from a copy. Same bytes and arithmetic, compared at load. |
| `DARKBLOOM_QWEN4_SHORT_GDN_CODE` | off | exactly `1` keeps three loops of the packed recurrent step as loops: the same operations in the same order, less code to load in every step. Off keeps its text and name |
| `DARKBLOOM_QWEN4_CACHE_ATTENTION_ALONE` | off | exactly `1`, with `DARKBLOOM_QWEN4_CACHE_ATTENTION=1`, lets one request's decode and verify rows read their selected keys and values from the KV pages too, instead of from a copy. Same bytes and arithmetic, compared at load. `2` also writes the rows while the blocks are being chosen instead of after it; only the order of the launches changes. |
| `DARKBLOOM_QWEN4_ATTENTION_PLACES` | off | exactly `1` lets the sparse attention's scores kernel leave the masked scores, their largest values and each block's place for the values kernel, which then only loads and adds: for one request, and for several with `DARKBLOOM_QWEN4_CACHE_ATTENTION=1`. Same bytes, compared at load. |
| `DARKBLOOM_QWEN4_SELECT_TILES` | off | exactly `1` scores the sparse attention's blocks with all four index heads in one 8 x 8 tile and lets every chosen block count out its own place instead of sorting them, for one request and for several (one to four query rows each, the choice up to 8,192 blocks). Same scores and blocks, compared at load. |
| `DARKBLOOM_QWEN4_PFMOE_REG_FAST_WIDE` | off | on word (`1`, `true`, `on`, `yes`, `force`, `auto`, `race`) with `DARKBLOOM_QWEN4_PFMOE` not off enables. absent/off/unknown disables |
| `DARKBLOOM_QWEN4_MULTIROW_MOE_PER_ROW` | off | An on word routes multirow verification through one expert call per row. |
| `DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY_TILE78` | off | An on word tiles eligible seven- and eight-token verification windows. |
| `DARKBLOOM_QWEN4_QSA_SCORE_HIST` | off | An on word collects a score histogram during prefill. |
| `DARKBLOOM_QWEN4_QSA_TOPK_TWO_PASS` | off | An on word selects two-pass top-k during prefill. |
| `DARKBLOOM_QWEN4_GDN_HALF_OUT_V2` | off | `0`, `false`, `no` or `off` disable. `race`/on word enables the race. `force` skips it |
| `DARKBLOOM_QWEN4_GDN_HALF_OUT_JOIN` | off | on word (`1`, `true`, `on`, `yes`, `race`, `auto`, `force`) enables. unset/off-like disables |
| `DARKBLOOM_QWEN4_GDN_PREFILL_FGATES` | off | `0`, `false`, `no` or `off` disable. `race`/on word races pair2 inline-gates. `pair2`/`force` forces after the bit check |
| `DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_V2` | off | `0`, `false`, `no` or `off` disable. `race`/on word enables the race. `force` skips it |
| `DARKBLOOM_QWEN4_PREFILL_DENSE_TALL` | off | `0`, `false`, `no` or `off` disable. `race`/on word enables the race. `force` skips it |
| `DARKBLOOM_QWEN4_PREFILL_DENSE_V2` | off | `0`, `false`, `no` or `off` disable. `race`/on word enables the race. `force` skips it |
| `DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES` | off | `0`, `false`, `no` or `off` disable. `race`/on word races both checked tiles. `128x32` or `256x32` forces that checked tile |
| `DARKBLOOM_QWEN4_QSA_MASKED_SOFTMAX` | on | `0`, `false`, `no` or `off` disable. an explicit on word (`1`, `true`, `on`, `yes`, `race`, `auto`, `force`) runs the base load check. unset keeps the base path dormant |
| `DARKBLOOM_QWEN4_QSA_FUSED_GATED` | off | `0`, `false`, `no` or `off` disable. `race`/on word enables the race. `force` skips it |
| `DARKBLOOM_QWEN4_MOE_COMBINE_VEC8` | off | `0`, `false`, `no` or `off` disable. `race`/on word enables the race. `force` skips it |
| `DARKBLOOM_QWEN4_PFMOE_AHEAD` | off | on word (`1`, `true`, `on`, `yes`) enables. unset/off-like disables |
| `DARKBLOOM_QWEN4_PFMOE_PANELS` | off | on word requires `DARKBLOOM_QWEN4_PFMOE_AHEAD`. unset/off-like disables |
| `DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND` | off | trimmed, case-insensitive `1`, `true`, `yes` or `on` = on (band 4), or a plain decimal in `2`, `4`, `8`, `16`, `32`, `64` = that band. unset or any other value = off |

The allocator governor remains off unless explicitly enabled. Its pressure
thresholds and cooldown do not enable it. For the optional prefill selectors,
a qualifying shape and a successful numerical check are both required.
`QSA_MASKED_SOFTMAX` retains its existing default. Its additional load check
requires an explicit opt-in.

### SDK reader index

These additional names occur in SDK source. Follow the links for the exact
parser and its model, shape and device checks. A name may only exclude another
path or control a diagnostic. This index does not grant service forwarding.
To remove a direct override, unset it and restart the process. An explicit
`0` can still count as present in a conflict check. Provider defaults can
reapply a value at launch.

#### Three-row routing and attention

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_B3_EXPERT_REUSE` | `1` requests the compact front. Leave absent for gate/up reuse. | [BatchExpertFront](../Libraries/MLXLLM/Models/Qwen4ExpBatchExpertFront.swift) |
| `DARKBLOOM_QWEN4_B3_EXPERT_DOWN` | `1` adds grouped down to the compact front after bit parity. Unset both keys for stock dispatch. | [ExpertTail](../Libraries/MLXLLM/Models/Qwen4ExpExpertTail.swift) |
| `DARKBLOOM_QWEN4_B3_GATEUP_REUSE` | Reuse gate/up work across eligible experts on Ultra. Requires exact shared gating and excludes the front band. | [Qwen4ExpB3ExpertReuse](../Libraries/MLXLLM/Models/Qwen4ExpB3ExpertReuse.swift#L13), [Qwen4ExpLongTopK](../Libraries/MLXLLM/Models/Qwen4ExpLongTopK.swift#L28) |
| `DARKBLOOM_QWEN4_B3_ADAPTIVE_TOPK` | `1` allows P4 with implicit wide selection only after both width probes pass. Unset for rollback. | [LongTopK](../Libraries/MLXLLM/Models/Qwen4ExpLongTopK.swift) |
| `DARKBLOOM_QWEN4_B3_ADAPTIVE_TOPK_TRACE` | `1` reports load and planned bank coverage. Leave absent for timing. | [LongTopK](../Libraries/MLXLLM/Models/Qwen4ExpLongTopK.swift) |
| `DARKBLOOM_QWEN4_B3_LONG_TOPK` | Select long-context blocks on Ultra. Explicit wide selection and bundled sparse selection have different eligibility. | [Qwen4ExpLongTopK](../Libraries/MLXLLM/Models/Qwen4ExpLongTopK.swift#L15) |
| `DARKBLOOM_QWEN4_B3_SCORE3` | `1` requests packed narrow scoring for three Ultra rows after per-band parity and timing checks. Unset to restore parent. | [Score3](../Libraries/MLXLLM/Models/Qwen4ExpScore3.swift) |
| `DARKBLOOM_QWEN4_B3_GDN3` | `1` requests prepared three-request GDN input projection with GDN_W23_VEC=1. Unset to restore parent. | [GDN3](../Libraries/MLXLLM/Models/Qwen4ExpGDN3.swift) |
| `DARKBLOOM_QWEN4_B3_GDN3_TRACE` | `1` prints qualification and cursor counts for diagnostics. Unset for timing. | [GDN3](../Libraries/MLXLLM/Models/Qwen4ExpGDN3.swift) |
| `DARKBLOOM_QWEN4_B3_RANK3` | `1` requests ordered top-512 on three narrow Ultra rows. Leave SCORE3 absent. Unset to restore parent. | [Rank3](../Libraries/MLXLLM/Models/Qwen4ExpRank3.swift) |
| `DARKBLOOM_QWEN4_B3_ROUTE_PAIRS` | Presence excludes gate/up reuse. | [Qwen4ExpB3ExpertReuse](../Libraries/MLXLLM/Models/Qwen4ExpB3ExpertReuse.swift#L18) |
| `DARKBLOOM_QWEN4_CHECK_BATCH` | Probes per GPU wait in the plane head's load-time bit checks, `1` to `64`, default `16`. `1` waits after each probe. Every probe runs at any value. | [Qwen4ExpCheckBatch](../Libraries/MLXLLM/Models/Qwen4ExpCheckBatch.swift) |
| `DARKBLOOM_QWEN4_DENSE_INDEX_KEY_ONLY` | Compute only the index keys on eligible dense attention paths. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L1144) |
| `DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_VSTAGE` | Stage values for key-major GQA8 sparse prompt attention; leave W4 absent. Set `0` to disable. | P4 #649 |
| `DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA` | Direct paged attention defaults on for eligible unquantized pages. An off word restores the fallback. | [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L54) |

#### Draft vocabulary and rescoring

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_DRAFT_LIST_FUSED` | Fuse draft list processing. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L20) |
| `DARKBLOOM_QWEN4_DRAFT_LIST_QMV_OPT` | Choose the optimized list matrix-vector path. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L21), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L33) |
| `DARKBLOOM_QWEN4_DRAFT_MOE_RESCORE_K16` | Rescore sixteen draft candidates for MoE. | [Qwen4ExpDraftDepthList](../Libraries/MLXLLM/Models/Qwen4ExpDraftDepthList.swift#L44), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L34) |
| `DARKBLOOM_QWEN4_DRAFT_RESCORE_FAST` | Select fast rescoring. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L38) |
| `DARKBLOOM_QWEN4_DRAFT_RESCORE_FUSED` | Fuse rescoring work. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L24) |
| `DARKBLOOM_QWEN4_DRAFT_RESCORE_PANEL` | Organize rescore work into panels. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L37) |
| `DARKBLOOM_QWEN4_DRAFT_RESCORE_TILES` | Set the rescore tiling. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L67) |

#### Expert projections and reductions

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_EXPERT_FRONT_BAND` | Choose the front projection band. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L73) |
| `DARKBLOOM_QWEN4_EXPERT_FRONT_BAND_FOLDED` | Choose the band for folded rows. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L82) |
| `DARKBLOOM_QWEN4_EXPERT_FRONT_LANES` | Distribute the front projection across lanes. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L24) |
| `DARKBLOOM_QWEN4_EXPERT_FRONT_LANE_SUMS` | Reduce front projection partial sums by lane. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L25) |
| `DARKBLOOM_QWEN4_EXPERT_FRONT_ONE_GROUP` | Use a single group for the front projection. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L91) |
| `DARKBLOOM_QWEN4_EXPERT_FRONT_PREP_X` | Prepare the input to the front projection. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L26) |

#### Scheduling and output

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_FAIR_TAIL_TRIO` | Request three-prompt tail alignment. Requires independent scheduler eligibility. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5944) |
| `DARKBLOOM_QWEN4_FINAL_HC_FUSED` | Fuse the final hyper-connection mixer. | [Qwen4ExpFinalHCFused](../Libraries/MLXLLM/Models/Qwen4ExpFinalHCFused.swift#L25) |
| `DARKBLOOM_QWEN4_FIRST_USE` | First-use preparation flag. No serving caller established. | [Qwen4ExpFirstUse](../Libraries/MLXLLM/Models/Qwen4ExpFirstUse.swift#L26) |
| `DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING` | Compare sliding prework and row routing with PFMOE router disabled. Set `0` to disable. | P4 #640 |
| `DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER` | Compare sliding prework and row routing with PFMOE router disabled. Set `0` to disable. | P4 #640 |
| `DARKBLOOM_QWEN4_FRONT_VEC` | Vectorize the expert front projection. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L97) |
| `DARKBLOOM_QWEN4_FUSED_OUTPUT_SUMS` | Fuse output partial sums. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L349) |
| `DARKBLOOM_QWEN4_FUSED_VERIFY_TOPTWO` | Combine verification and top-two selection. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L2987) |

#### Gated delta network state and prefill

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_KERNEL_PROFILE` | `P3:gdn-off` forces both deferred GDN flags off, overriding explicit values. On native A3B M5 Ultra g17d only, `P3:gdn` and `P3:gdn-parent` request multirow and single-row replay respectively. No other profile defaults are selected here. |
| `DARKBLOOM_QWEN4_KERNEL_DISABLE` | Omit requested GDN additions by comma-separated suffix. Disabling `GDN_DEFERRED_STATE` suppresses automatic multirow replay. |
| `DARKBLOOM_QWEN4_GDN_DEFERRED_STATE` | Defer recurrent state materialization. | [Qwen4ExpGDNDeferred](../Libraries/MLXLLM/Models/Qwen4ExpGDNDeferred.swift#L29) |
| `DARKBLOOM_QWEN4_GDN_FOLD_RPS` | Choose rows per fold. | [Qwen4ExpGDNDeferred](../Libraries/MLXLLM/Models/Qwen4ExpGDNDeferred.swift#L502) |
| `DARKBLOOM_QWEN4_GDN_FOLD_VEC` | Vectorize the state fold. | [Qwen4ExpGDNDeferred](../Libraries/MLXLLM/Models/Qwen4ExpGDNDeferred.swift#L495) |
| `DARKBLOOM_QWEN4_GDN_FUSED_REPLAY` | Fuse prefix replay. | [Qwen4ExpGDNDeferred](../Libraries/MLXLLM/Models/Qwen4ExpGDNDeferred.swift#L75) |
| `DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED` | Two to eight requests keep one final recurrent state and a short record per window, as one request does, instead of a state after every token. Off by default. | [Qwen4ExpGDNMultirowDeferred](../Libraries/MLXLLM/Models/Qwen4ExpGDNMultirowDeferred.swift#L32), [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4533), [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5929), [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2816), [CBv2ParallelArgMax](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2ParallelArgMax.swift#L63) |
| `DARKBLOOM_QWEN4_GDN_PACKED_PREFIX` | Pack prefix state. | [Qwen4ExpGDNPackedWindow](../Libraries/MLXLLM/Models/Qwen4ExpGDNPackedWindow.swift#L46) |
| `DARKBLOOM_QWEN4_GDN_PACKED_WINDOW` | Pack the recurrent window. | [Qwen4ExpGDNPackedWindow](../Libraries/MLXLLM/Models/Qwen4ExpGDNPackedWindow.swift#L13) |
| `DARKBLOOM_QWEN4_GDN_PREFILL_CS` | Fuse convolution state during prefill. | [Qwen4ExpGDNPrefill](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefill.swift#L457) |
| `DARKBLOOM_QWEN4_GDN_PREFILL_PAIR` | Pair prefill steps. | [Qwen4ExpGDNPrefillSeq](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefillSeq.swift#L255) |
| `DARKBLOOM_QWEN4_GDN_PREFILL_SEQ` | Use sequential prefill. | [Qwen4ExpGDNPrefillSeq](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefillSeq.swift#L35) |
| `DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE` | Slide the prefill window. | [Qwen4ExpGDNPrefill](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefill.swift#L515) |
| `DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_VEC` | Vectorize the sliding window. | [Qwen4ExpGDNPrefill](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefill.swift#L803) |
| `DARKBLOOM_QWEN4_GDN_PROMPT_FUSED_NORM` | Fuse normalization during prompt processing. | [Qwen4ExpGDNDecodeFusions](../Libraries/MLXLLM/Models/Qwen4ExpGDNDecodeFusions.swift#L263) |
| `DARKBLOOM_QWEN4_GDN_PROMPT_PLAN` | Select the prompt execution plan. | [Qwen4ExpGDNPromptPlan](../Libraries/MLXLLM/Models/Qwen4ExpGDNPromptPlan.swift#L20) |
| `DARKBLOOM_QWEN4_GDN_PREFILL_WINDOW` | Single-request 2–16 token GDN prefill; excludes capture and decode. Set `0` to disable. | P4 #657 |
| `DARKBLOOM_QWEN4_GDN_PROMPT_XOR` | Use XOR indexing for prompt work. | [Qwen4ExpGDNPrefill](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefill.swift#L1063) |
| `DARKBLOOM_QWEN4_GDN_PROMPT_Z_STRIDED` | Read the prompt Z input with strides. | [Qwen4ExpGDNDecodeFusions](../Libraries/MLXLLM/Models/Qwen4ExpGDNDecodeFusions.swift#L276) |
| `DARKBLOOM_QWEN4_GDN_SPLIT_FULL` | Split full prefill work. | [Qwen4ExpGDNPrefill](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefill.swift#L210) |
| `DARKBLOOM_QWEN4_GDN_SPLIT_ROWS` | Choose the row split. | [Qwen4ExpGDNPrefill](../Libraries/MLXLLM/Models/Qwen4ExpGDNPrefill.swift#L200) |
| `DARKBLOOM_QWEN4_GDN_STATE_LATE` | Delay state work for packed windows. | [Qwen4ExpGDNPackedWindow](../Libraries/MLXLLM/Models/Qwen4ExpGDNPackedWindow.swift#L27) |
| `DARKBLOOM_QWEN4_GDN_W23_VEC` | Vectorize the W23 verification path. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L36) |

#### Hyper-connection projections

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_HC_DOWN_16K` | Select the 16K down projection. | [Qwen4ExpHCPrefillDown](../Libraries/MLXLLM/Models/Qwen4ExpHCPrefillDown.swift#L40) |
| `DARKBLOOM_QWEN4_HC_DOWN_INJECT` | Combine down projection and injection. | [Qwen4ExpHCPrefillDown](../Libraries/MLXLLM/Models/Qwen4ExpHCPrefillDown.swift#L32) |
| `DARKBLOOM_QWEN4_HC_DOWN_TC2` | Pair tokens in folded down projection. Requires a passing load check for that geometry. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4009) |
| `DARKBLOOM_QWEN4_HC_FOLD3_PROBE` | Report folded upmix use per mixer. Diagnostic only. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4525) |
| `DARKBLOOM_QWEN4_HC_FOLD3_WIDTH` | Request folded upmix at width 3 or 6, subject to partner checks. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4524) |
| `DARKBLOOM_QWEN4_HC_FOLD_OPT` | Select the optimized fold. | [Qwen4ExpHCFold](../Libraries/MLXLLM/Models/Qwen4ExpHCFold.swift#L80) |
| `DARKBLOOM_QWEN4_HC_INJECT_DIRECT` | Inject directly during prompt processing. | [Qwen4ExpPromptLaunches](../Libraries/MLXLLM/Models/Qwen4ExpPromptLaunches.swift#L50) |
| `DARKBLOOM_QWEN4_HC_NORM_PROJ_PAIR8` | Pair normalization and projection work. | [Qwen4ExpHCPairFuse](../Libraries/MLXLLM/Models/Qwen4ExpHCPairFuse.swift#L22), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L30) |
| `DARKBLOOM_QWEN4_HC_PAIR_FIXED` | Use fixed pairing. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L3551) |
| `DARKBLOOM_QWEN4_HC_PREFILL_DOUBLE_INJECT` | Double injection during prefill. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L722) |
| `DARKBLOOM_QWEN4_HC_PREFILL_NAX_RACE` | Compare NAX prefill implementations. | [Qwen4ExpHCPrefillNax](../Libraries/MLXLLM/Models/Qwen4ExpHCPrefillNax.swift#L124) |
| `DARKBLOOM_QWEN4_ROUTER_PREFILL` | Fuse BF16 E256 single-prompt softmax and top eight; isolate from row routing. Set `0` to disable. | P4 #638 |
| `DARKBLOOM_QWEN4_HC_PREFILL_SCALED_SILU` | Scale the prefill SiLU operation. | [Qwen4ExpHCPrefillNax](../Libraries/MLXLLM/Models/Qwen4ExpHCPrefillNax.swift#L87) |
| `DARKBLOOM_QWEN4_HC_PREFILL_SHARED_BRANCH` | Share the prefill branch. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L888) |
| `DARKBLOOM_QWEN4_HC_PREFILL_STAGED` | Stage NAX prefill work. | [Qwen4ExpHCPrefillNax](../Libraries/MLXLLM/Models/Qwen4ExpHCPrefillNax.swift#L133) |
| `DARKBLOOM_QWEN4_HC_UPMIX_LANES` | Distribute upmix across lanes. | [Qwen4ExpHCUpmixLanes](../Libraries/MLXLLM/Models/Qwen4ExpHCUpmixLanes.swift#L34) |
| `DARKBLOOM_QWEN4_HC_UPMIX_QUAD` | Group upmix work in fours. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L300) |
| `DARKBLOOM_QWEN4_HC_UPMIX_READS_FIRST` | Schedule upmix reads first. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L306) |
| `DARKBLOOM_QWEN4_HC_UPMIX_SUMS_PAIR8` | Pair upmix partial sums. | [Qwen4ExpHCPairFuse](../Libraries/MLXLLM/Models/Qwen4ExpHCPairFuse.swift#L23), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L31) |
| `DARKBLOOM_QWEN4_HC_UPMIX_WIDTHS` | Restrict upmix widths. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L309) |
| `DARKBLOOM_QWEN4_HC_UP_TAIL_LATE` | Defer up-projection tail work. | [Qwen4ExpHCPrefillNax](../Libraries/MLXLLM/Models/Qwen4ExpHCPrefillNax.swift#L184) |
| `DARKBLOOM_QWEN4_HC_WINDOW_HOIST` | Hoist work out of the mixer window. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L3070) |

#### Indexer and kernel choices

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_INDEX_QUERY_FAST` | Choose the fast index-query projection. | [Qwen4ExpRMSNormKernel](../Libraries/MLXLLM/Models/Qwen4ExpRMSNormKernel.swift#L356) |
| `DARKBLOOM_QWEN4_INDEX_QUERY_NARROW_SG1` | Use one SIMD group for narrow index queries. | [Qwen4ExpRMSNormKernel](../Libraries/MLXLLM/Models/Qwen4ExpRMSNormKernel.swift#L379) |
| `DARKBLOOM_QWEN4_JOIN_B3_PREFOLD` | Join submitted prefolds for three rows. Excludes competing draft paths. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5946), [EngineLoopV2+MTP](../Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/EngineLoopV2+MTP.swift#L37) |
| `DARKBLOOM_QWEN4_K2_RESCUE_SPLIT` | Split the K2 rescue projection. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L1587) |
| `DARKBLOOM_QWEN4_K2_SEED_WIDE` | Use a wide K2 seed. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L1591) |
| `DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS` | Pin kernel choices. Presence also vetoes some automatic selections. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4532), [Qwen4ExpKernelTable](../Libraries/MLXLMCommon/Qwen4ExpKernelTable.swift), [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5930), [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2817), [CBv2ParallelArgMax](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2ParallelArgMax.swift#L64) |
| `DARKBLOOM_QWEN4_KERNEL_CHOICE_TABLE` | On an M5 Ultra and an M5 Max a built-in table fixes every kernel choice and nothing is timed at load. `0`, `false`, `off` or `no` drops it: the shared entries apply and the rest is timed, as on other GPUs. Bit checks run either way. | [Qwen4ExpKernelTable](../Libraries/MLXLMCommon/Qwen4ExpKernelTable.swift) |
| `DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS` | Set the trial count for kernel selection. | [Qwen4ExpKernelChoice](../Libraries/MLXLLM/Models/Qwen4ExpKernelChoice.swift#L14) |
| `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD` | Exact `1` forwards selector choices to verify, canonical and crossover attention. Set `0` to disable. | P2 #624 |
| `DARKBLOOM_QWEN4_QSA_SKIP_BANK_ROOTS` | Leave unset during selector qualification. `1` skips ordinary bank evaluation roots. | CBv2QsaBankRoots |
| `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS` | Forward selector choices; qualify Flash-Next decode folds separately. Set `0` to disable. | P2 #624 |
| `DARKBLOOM_QWEN4_LANE_SUMS` | Reduce partial sums across lanes. | [Qwen4ExpLaneSums](../Libraries/MLXLLM/Models/Qwen4ExpLaneSums.swift#L37) |

#### Final layer and decode

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_LAST_LAYER_ATTN_LAST_BLOCK` | Limit final attention to the last block. | [Qwen4ExpLastLayerTail](../Libraries/MLXLLM/Models/Qwen4ExpLastLayerTail.swift#L38) |
| `DARKBLOOM_QWEN4_LAST_LAYER_ATTN_TAIL` | Select final attention tail rows. | [Qwen4ExpAttentionRows](../Libraries/MLXLLM/Models/Qwen4ExpAttentionRows.swift#L18) |
| `DARKBLOOM_QWEN4_LAST_LAYER_HISTORY_TAIL` | Run the last layer's attention and experts only for the prompt rows the MTP drafter keeps. | [Qwen4ExpHistoryTail](../Libraries/MLXLLM/Models/Qwen4ExpHistoryTail.swift#L24) |
| `DARKBLOOM_QWEN4_LAST_LAYER_MLP_TAIL` | Select final feed-forward tail rows. | [Qwen4ExpLastLayerTail](../Libraries/MLXLLM/Models/Qwen4ExpLastLayerTail.swift#L47) |
| `DARKBLOOM_QWEN4_LAST_LAYER_MOE_ONE_ROW` | Use one expert row in the final layer. | [Qwen4ExpLastLayerTail](../Libraries/MLXLLM/Models/Qwen4ExpLastLayerTail.swift#L61) |
| `DARKBLOOM_QWEN4_LAST_LAYER_TAIL` | Restrict final-layer work to the tail. | [Qwen4ExpLastLayerTail](../Libraries/MLXLLM/Models/Qwen4ExpLastLayerTail.swift#L29) |
| `DARKBLOOM_QWEN4_LOCAL_TILE_FOLD` | Fold tiles locally. | [Qwen4ExpLocalTileFold](../Libraries/MLXLLM/Models/Qwen4ExpLocalTileFold.swift#L25) |
| `DARKBLOOM_QWEN4_MAGIC_DECODE` | Select the specialized decode kernel. | [Qwen4ExpMagicDecode](../Libraries/MLXLLM/Models/Qwen4ExpMagicDecode.swift#L23) |
| `DARKBLOOM_QWEN4_MAGIC_DRAFT_LIST` | Apply the decode specialization to draft lists. | [Qwen4ExpMagicDecodeExt](../Libraries/MLXLLM/Models/Qwen4ExpMagicDecodeExt.swift#L38) |
| `DARKBLOOM_QWEN4_MAGIC_PROMPT_EXPERT` | Apply the specialization to prompt experts. | [Qwen4ExpMagicDecodeExt](../Libraries/MLXLLM/Models/Qwen4ExpMagicDecodeExt.swift#L41) |

#### Expert routing and combination

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_MOE_COUNT_SORT` | Use counting sort for routed rows. | [Qwen4ExpSparseMoePrefill](../Libraries/MLXLLM/Models/Qwen4ExpSparseMoePrefill.swift#L572) |
| `DARKBLOOM_QWEN4_MOE_DOWN_SB` | Select the down-projection scale and bias path. | [Qwen4ExpExpertTail](../Libraries/MLXLLM/Models/Qwen4ExpExpertTail.swift#L69) |
| `DARKBLOOM_QWEN4_MOE_FRONT_DEDUP` | Deduplicate expert front work. | [Qwen4ExpMoEFrontDedup](../Libraries/MLXLLM/Models/Qwen4ExpMoEFrontDedup.swift#L15) |
| `DARKBLOOM_QWEN4_MOE_FRONT_WORDS` | Select the word layout for expert input. | [Qwen4ExpExpertWords](../Libraries/MLXLLM/Models/Qwen4ExpExpertWords.swift#L12) |
| `DARKBLOOM_QWEN4_MOE_FRONT_WORDS_COMPACT` | Compact the expert word layout. | [Qwen4ExpExpertWords](../Libraries/MLXLLM/Models/Qwen4ExpExpertWords.swift#L36) |
| `DARKBLOOM_QWEN4_MOE_PACKED_TAIL` | Pack expert tail work. | [Qwen4ExpExpertTail](../Libraries/MLXLLM/Models/Qwen4ExpExpertTail.swift#L51) |
| `DARKBLOOM_QWEN4_MOE_PREFILL_FUSED_COMBINE` | Fuse expert output combination in prefill. | [Qwen4ExpPrefillFusions](../Libraries/MLXLLM/Models/Qwen4ExpPrefillFusions.swift#L32) |
| `DARKBLOOM_QWEN4_MOE_PREFILL_GROUPED` | Grouped Flash-Next expert tiles after sparse and tail handling. Set `0` to disable. | P4 #654 |
| `DARKBLOOM_QWEN4_MOE_ROUTE_ONCE` | Share one routing decision. | [Qwen4ExpRouteOnce](../Libraries/MLXLLM/Models/Qwen4ExpRouteOnce.swift#L13) |
| `DARKBLOOM_QWEN4_MOE_SORT_TAIL` | Sort the routed tail. | [Qwen4ExpSparseMoePrefill](../Libraries/MLXLLM/Models/Qwen4ExpSparseMoePrefill.swift#L487) |

#### Three-row draft and verification

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_MTP_ACCEPT3` | Prefold acceptance for three proposals. Excludes the six-row head. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4534), [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5932), [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2814), [CBv2ParallelArgMax](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2ParallelArgMax.swift#L61) |
| `DARKBLOOM_QWEN4_MTP_B3_COLD_PREFOLD` | Prefold cold draft history. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5915) |
| `DARKBLOOM_QWEN4_MTP_B3_DRAFT_ARGMAX` | Presence vetoes competing three-row expert and selector paths. | [Qwen4ExpB3ExpertReuse](../Libraries/MLXLLM/Models/Qwen4ExpB3ExpertReuse.swift#L20), [Qwen4ExpLongTopK](../Libraries/MLXLLM/Models/Qwen4ExpLongTopK.swift#L30) |
| `DARKBLOOM_QWEN4_MTP_B3_DRAFT_TILE` | Presence vetoes competing three-row expert and selector paths. | [Qwen4ExpB3ExpertReuse](../Libraries/MLXLLM/Models/Qwen4ExpB3ExpertReuse.swift#L19), [Qwen4ExpLongTopK](../Libraries/MLXLLM/Models/Qwen4ExpLongTopK.swift#L29) |
| `DARKBLOOM_QWEN4_MTP_B3_EARLY_MOE` | Start assistant expert work early for three rows. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5945), [EngineLoopV2+MTP](../Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/EngineLoopV2+MTP.swift#L19) |
| `DARKBLOOM_QWEN4_MTP_B3_EARLY_PICK` | Presence conflicts with other three-row proposal paths. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5947) |
| `DARKBLOOM_QWEN4_MTP_B3_EARLY_TRACE` | Trace early assistant work. Diagnostic only. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5168) |
| `DARKBLOOM_QWEN4_MTP_B3_JOIN` | Presence conflicts with other three-row proposal paths. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5948) |
| `DARKBLOOM_QWEN4_MTP_B3_PARALLEL_IDS` | Pick token IDs in parallel after scoring. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5916) |
| `DARKBLOOM_QWEN4_MTP_B3_PLANE_HEAD` | Project three pairs through the plane head. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5969), [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2813), [CBv2ParallelArgMax](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2ParallelArgMax.swift#L40) |
| `DARKBLOOM_QWEN4_MTP_B3_PLANE_TRACE` | Trace three-pair projection. Diagnostic only. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2762) |
| `DARKBLOOM_QWEN4_MTP_B3_PREFOLD_PICK` | Presence conflicts with other three-row proposal paths. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5950) |
| `DARKBLOOM_QWEN4_MTP_B3_PROJECT_ONE` | Project one draft position per row. Excludes cohort output selection. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5907) |
| `DARKBLOOM_QWEN4_MTP_BLIND_ROUND_CAP` | Bound blind draft rounds. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5290) |

#### Context copy and realignment

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_MTP_COPY_GENERAL_RESUME` | Resume a general copy. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L127) |
| `DARKBLOOM_QWEN4_METAL_KERNEL_CACHE` | Cache qualified M5 launch plans and warmup; separate depadded PV identities. Set `0` to disable. | P4 #662 |
| `DARKBLOOM_QWEN4_MTP_COPY_HEAD_WAIT` | Wait for the head before copying. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L3331) |
| `DARKBLOOM_QWEN4_MTP_COPY_PACK` | Pack copy work. | [EngineLoopV2+MTPExecution](../Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/EngineLoopV2+MTPExecution.swift#L63) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX` | Copy prefix state. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7242) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_AFTER` | Set the prefix-copy start. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7593) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_CHECK` | Check copied prefixes. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7643) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_EARLY_STATES` | Capture early prefix states. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7625) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LAYERS` | Limit copied layers. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7580) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LOG` | Log prefix copies. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7661) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_STRIDE` | Set prefix-copy stride. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7611) |
| `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_TAIL` | Choose the prefix tail. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7603) |
| `DARKBLOOM_QWEN4_MTP_COPY_REALIGN` | Realign copied context. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L100) |
| `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_CONTIGUOUS` | Require contiguous alignment. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L154) |
| `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG` | Handle long matches. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L139) |
| `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_EVIDENCE` | Set evidence for long matches. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L148) |
| `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_MIN` | Set the minimum long match. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L158) |
| `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_PAIR` | Realign a pair. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L199) |
| `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_RESUME` | Resume after realignment. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L113) |
| `DARKBLOOM_QWEN4_MTP_COPY_SHORT_AGREE` | Require agreement for short copies. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L75) |
| `DARKBLOOM_QWEN4_MTP_COPY_SHORT_MATCH` | Set the short match threshold. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L59) |
| `DARKBLOOM_QWEN4_MTP_COPY_STEP_DIRECT` | Take a direct copy step. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L3427) |
| `DARKBLOOM_QWEN4_MTP_COPY_TINY_CONFIDENCE` | Set confidence for tiny copies. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L88) |
| `DARKBLOOM_QWEN4_MTP_COPY_TINY_MATCH` | Set the tiny match threshold. | [Qwen4ExpMTPContextCopy](../Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift#L82) |
| `DARKBLOOM_QWEN4_MTP_COPY_VS_HEAD` | Choose between copy and head work. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L3303) |

#### Draft selection and projections

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_MTP_DRAFT_LIST` | Select a draft list. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4254) |
| `DARKBLOOM_QWEN4_MTP_DRAFT_LIST_HIGH` | Set the high draft-list threshold. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4235) |
| `DARKBLOOM_QWEN4_MTP_DRAFT_PICK` | Pick the draft token. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4012) |
| `DARKBLOOM_QWEN4_MTP_EARLY_OUTPUT_ROW` | Select an output row early. | [Qwen4ExpAttentionRows](../Libraries/MLXLLM/Models/Qwen4ExpAttentionRows.swift#L22) |
| `DARKBLOOM_QWEN4_MTP_EARLY_WIDTH_GATE` | Gate width early. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4889) |
| `DARKBLOOM_QWEN4_MTP_EMBED_ROWS` | Embed draft rows. | [Qwen4ExpEmbedRows](../Libraries/MLXLLM/Models/Qwen4ExpEmbedRows.swift#L18) |
| `DARKBLOOM_QWEN4_MTP_FIRST_MISMATCH` | Handle the first mismatch. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4883) |
| `DARKBLOOM_QWEN4_MTP_FIXED_DEPTH` | Set a fixed draft depth within policy caps. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4540), [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L2059), [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2808) |
| `DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA` | Use full-sequence attention. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5613), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L22) |
| `DARKBLOOM_QWEN4_MTP_FUSE_EMBED_NORMS` | Fuse embedding normalization. | [Qwen4ExpMTPFuseInputs](../Libraries/MLXLLM/Models/Qwen4ExpMTPFuseInputs.swift#L39) |
| `DARKBLOOM_QWEN4_MTP_FUSE_FC_LOWGPR` | Reduce register use for fused projection. | [Qwen4ExpMTPFuseInputs](../Libraries/MLXLLM/Models/Qwen4ExpMTPFuseInputs.swift#L38) |
| `DARKBLOOM_QWEN4_MTP_FUSE_FINAL_HC_RESIDUAL` | Fuse the final mixer residual. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L96) |
| `DARKBLOOM_QWEN4_MTP_FUSE_INPUTS` | Fuse draft inputs. | [Qwen4ExpMTPFuseInputs](../Libraries/MLXLLM/Models/Qwen4ExpMTPFuseInputs.swift#L18) |
| `DARKBLOOM_QWEN4_MTP_HEAD6` | Use the six-row head in an idle adjacent scope, excluding three-proposal acceptance. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L4534), [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5932), [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2803), [CBv2ParallelArgMax](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2ParallelArgMax.swift#L60) |
| `DARKBLOOM_QWEN4_MTP_LAZY_COPY_QUERY` | Delay copy queries. | [Qwen4ExpCopyCache](../Libraries/MLXLLM/Models/Qwen4ExpCopyCache.swift#L16) |
| `DARKBLOOM_QWEN4_MTP_LIST_CAP_PER_DEPTH` | Cap each depth’s candidate list. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4240) |
| `DARKBLOOM_QWEN4_MTP_LIST_IDS` | Cap the committed ids a compact draft list carries past its leading rows (default 4,096; 64 with list pruning). | [Qwen4ExpDraftDepthList](../Libraries/MLXLLM/Models/Qwen4ExpDraftDepthList.swift#L67) |
| `DARKBLOOM_QWEN4_MTP_LIST_PICK` | Pick from a list. | [Qwen4ExpDraftListPick](../Libraries/MLXLLM/Models/Qwen4ExpDraftListPick.swift#L13) |
| `DARKBLOOM_QWEN4_MTP_LIST_PICK_WIDE` | Use wide list selection. | [Qwen4ExpDraftListPick](../Libraries/MLXLLM/Models/Qwen4ExpDraftListPick.swift#L17) |
| `DARKBLOOM_QWEN4_MTP_LIST_QMV` | Project listed rows. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L224) |
| `DARKBLOOM_QWEN4_MTP_LIST_QMV_STAGED` | Stage list projection. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L330) |
| `DARKBLOOM_QWEN4_MTP_LIST_ROWS` | Select list rows. | [Qwen4ExpDraftDepthList](../Libraries/MLXLLM/Models/Qwen4ExpDraftDepthList.swift#L21) |
| `DARKBLOOM_QWEN4_MTP_NEXT_STATE` | Prepare the next draft state. | [Qwen4ExpMTPNextState](../Libraries/MLXLLM/Models/Qwen4ExpMTPNextState.swift#L24) |

#### Paired rows and scheduling

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_MTP_PAIR_ATTENTION` | Pair attention rows. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L3203) |
| `DARKBLOOM_QWEN4_MTP_PAIR_DEDUP_FRONT` | Deduplicate paired front work. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L118) |
| `DARKBLOOM_QWEN4_MTP_PAIR_DEDUP_HEAVY_FIRST` | Schedule heavier duplicates first. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L130) |
| `DARKBLOOM_QWEN4_MTP_PAIR_EXPERTS` | Pair expert work. | [Qwen4ExpPairExperts](../Libraries/MLXLLM/Models/Qwen4ExpPairExperts.swift#L24) |
| `DARKBLOOM_QWEN4_MTP_PAIR_FILL` | Fill paired rows. | [MTPContractsV2](../Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/MTPContractsV2.swift#L1389) |
| `DARKBLOOM_QWEN4_MTP_PAIR_FILL_AFTER` | Set the fill start. | [MTPContractsV2](../Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/MTPContractsV2.swift#L1398) |
| `DARKBLOOM_QWEN4_MTP_PAIR_FILL_HOLDS` | Hold paired fills. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7859) |
| `DARKBLOOM_QWEN4_MTP_PAIR_FRONT_BAND` | Set the front band. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L383) |
| `DARKBLOOM_QWEN4_MTP_PAIR_FRONT_ROWS` | Set front rows. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L377) |
| `DARKBLOOM_QWEN4_MTP_PAIR_GATE` | Gate paired work. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4832) |
| `DARKBLOOM_QWEN4_MTP_PAIR_HC` | Pair mixer work. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L3543) |
| `DARKBLOOM_QWEN4_MTP_PAIR_HC_MLP` | Pair the feed-forward mixer. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L3556) |
| `DARKBLOOM_QWEN4_MTP_PAIR_HC_UPMIX` | Pair mixer upmix. | [Qwen4ExpHCFused](../Libraries/MLXLLM/Models/Qwen4ExpHCFused.swift#L3794) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LAST` | Handle the last pair. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7266) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LAYERS` | Limit paired layers. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7252) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD` | Schedule leading work. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7343) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_BESIDE` | Place lead work beside its partner. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7383) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_HELD` | Hold lead work. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7446) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE` | Delay lead work. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7359) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_MARK` | Mark lead work. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7420) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_MATCH` | Match leading rows. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7488) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_SHARE` | Share lead work. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7551) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_STATS` | Collect lead statistics. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7461) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE` | Interleave lead work. | [MTPContractsV2](../Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/MTPContractsV2.swift#L1410) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE_EVERY` | Set the interleave period. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7404) |
| `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE_START` | Set the interleave start. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7398) |
| `DARKBLOOM_QWEN4_MTP_PAIR_OUTPUT` | Pair output projections. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L342) |
| `DARKBLOOM_QWEN4_MTP_PAIR_RATE` | Set the pairing rate. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4841) |
| `DARKBLOOM_QWEN4_MTP_PAIR_ROUTER` | Pair routing. | [Qwen4ExpPairExperts](../Libraries/MLXLLM/Models/Qwen4ExpPairExperts.swift#L60) |
| `DARKBLOOM_QWEN4_MTP_PAIR_ROWS` | Select paired rows. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L1092) |
| `DARKBLOOM_QWEN4_MTP_PAIR_SPLIT` | Split pairs. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L346) |
| `DARKBLOOM_QWEN4_MTP_PAIR_SPLIT_ROUTE` | Split paired routing. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L464) |
| `DARKBLOOM_QWEN4_MTP_PAIR_STEP` | Pair recurrent steps. | [Qwen4ExpGDNDeferred](../Libraries/MLXLLM/Models/Qwen4ExpGDNDeferred.swift#L614) |
| `DARKBLOOM_QWEN4_MTP_PAIR_SUMS` | Pair output sums. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L1266) |
| `DARKBLOOM_QWEN4_MTP_PAIR_SUMS_ROWS` | Select rows for paired sums. | [Qwen4ExpMagicDecodeExt](../Libraries/MLXLLM/Models/Qwen4ExpMagicDecodeExt.swift#L46) |
| `DARKBLOOM_QWEN4_MTP_PAIR_TAIL` | Pair tail work. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7293) |
| `DARKBLOOM_QWEN4_MTP_PAIR_TAIL_BALANCED` | Balance tail work. | [Qwen4ExpExpertTail](../Libraries/MLXLLM/Models/Qwen4ExpExpertTail.swift#L803) |
| `DARKBLOOM_QWEN4_MTP_PAIR_WARM` | Warm paired weights. | [Qwen4ExpWeightWarm](../Libraries/MLXLLM/Models/Qwen4ExpWeightWarm.swift#L147) |

#### Prefold, priming and depth

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_CACHE_ONLY` | Limit prefold copies to cached context. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4851) |
| `DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_HEAD_SKIP` | Skip the head for prefold copies. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4845) |
| `DARKBLOOM_QWEN4_MTP_PREFOLD_SKIP_SHORT` | Skip short prefolds. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L4822) |
| `DARKBLOOM_QWEN4_MTP_PRIME_AHEAD` | Prime ahead. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L3203) |
| `DARKBLOOM_QWEN4_MTP_PRIME_QUERY_FREE` | Prime without queries. | [Qwen4ExpCopyCache](../Libraries/MLXLLM/Models/Qwen4ExpCopyCache.swift#L137) |
| `DARKBLOOM_QWEN4_MTP_RESCORE_DEPTHS` | Select depths to rescore. | [Qwen4ExpDraftDepthList](../Libraries/MLXLLM/Models/Qwen4ExpDraftDepthList.swift#L54) |
| `DARKBLOOM_QWEN4_MTP_RESCORE_K` | Set candidate count. | [Qwen4ExpDraftDepthList](../Libraries/MLXLLM/Models/Qwen4ExpDraftDepthList.swift#L33) |
| `DARKBLOOM_QWEN4_MTP_REUSE_TARGET_MIXED` | Reuse mixed target state. | [Qwen4ExpMTPNextState](../Libraries/MLXLLM/Models/Qwen4ExpMTPNextState.swift#L49), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L32) |
| `DARKBLOOM_QWEN4_MTP_ROUTE_ONCE` | Route once per draft. | [Qwen4ExpExpertFront](../Libraries/MLXLLM/Models/Qwen4ExpExpertFront.swift#L178) |
| `DARKBLOOM_QWEN4_MTP_SELECT_ROW_BEFORE_MOE` | Select the row before expert processing. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L176) |
| `DARKBLOOM_QWEN4_MTP_WIDTH_GATE` | Gate draft width. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5271) |
| `DARKBLOOM_QWEN4_MTP_WIDTH_GATE_HI` | Set the upper threshold. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5277) |
| `DARKBLOOM_QWEN4_MTP_WIDTH_GATE_HI_0P7` | Use 0.7 instead of 0.6 as the default **lower** width threshold. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5268), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L36) |
| `DARKBLOOM_QWEN4_MTP_WIDTH_GATE_LO` | Set the lower threshold. | [Qwen4ExpMTP](../Libraries/MLXLLM/Models/Qwen4ExpMTP.swift#L5274) |

#### Paged attention, packed weights and paired queries

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_MULTI_ROW_PAGED_ATTENTION` | Use paged attention across rows. | [PagedLayerCache](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedLayerCache.swift#L1738) |
| `DARKBLOOM_QWEN4_ONE_GROUP_R4` | Group four rows. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L102) |
| `DARKBLOOM_QWEN4_PACKED_HEAD` | Use packed head weights. | [Qwen4ExpPackedHead](../Libraries/MLXLLM/Models/Qwen4ExpPackedHead.swift#L21) |
| `DARKBLOOM_QWEN4_PACKED_HEAD_COMPACT` | Compact the packed head. | [Qwen4ExpPackedHead](../Libraries/MLXLLM/Models/Qwen4ExpPackedHead.swift#L47) |
| `DARKBLOOM_QWEN4_PACKED_HEAD_GROUPS` | Score windows of several requests from the packed head (off by default; `1`, on an M5 Ultra for 4, 6 and 8 rows by its kernel table; `force` asks neither the table nor the timing at load). | [Qwen4ExpPackedHead](../Libraries/MLXLLM/Models/Qwen4ExpPackedHead.swift#L46) |
| `DARKBLOOM_QWEN4_PACKED_HEAD_PREP` | Prepare the packed head. | [Qwen4ExpPackedHead](../Libraries/MLXLLM/Models/Qwen4ExpPackedHead.swift#L27) |
| `DARKBLOOM_QWEN4_PACKED_HEAD_R1` | Select the single-row packed head. | [Qwen4ExpPackedHead](../Libraries/MLXLLM/Models/Qwen4ExpPackedHead.swift#L48) |
| `DARKBLOOM_QWEN4_PACKED_SCALES` | Pack scales. | [Qwen4ExpPackedScales](../Libraries/MLXLLM/Models/Qwen4ExpPackedScales.swift#L71) |
| `DARKBLOOM_QWEN4_PACKED_SCALES_JOINT` | Pack scales jointly. | [Qwen4ExpPackedScales](../Libraries/MLXLLM/Models/Qwen4ExpPackedScales.swift#L72) |
| `DARKBLOOM_QWEN4_PACKED_SCALES_PROMPT` | Pack prompt scales. | [Qwen4ExpPackedScales](../Libraries/MLXLLM/Models/Qwen4ExpPackedScales.swift#L73) |
| `DARKBLOOM_QWEN4_PAGED_VERIFY_PLAN` | Plan paged verification. | [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L144) |
| `DARKBLOOM_QWEN4_PAGES_TRACKED` | Track attention pages. | [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L600) |
| `DARKBLOOM_QWEN4_PAIR` | Pair attention work. | [Qwen4ExpPairAttention](../Libraries/MLXLLM/Models/Qwen4ExpPairAttention.swift#L24) |
| `DARKBLOOM_QWEN4_PAIR_Q8_STRIP` | Strip Q8 work across pairs. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L55), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L39) |
| `DARKBLOOM_QWEN4_PAIR_QK` | Pair query and key work. | [Qwen4ExpRMSNormKernel](../Libraries/MLXLLM/Models/Qwen4ExpRMSNormKernel.swift#L743) |
| `DARKBLOOM_QWEN4_PAIR_QK_LEAD` | Schedule query and key work ahead. | [Qwen4ExpRMSNormKernel](../Libraries/MLXLLM/Models/Qwen4ExpRMSNormKernel.swift#L749) |
| `DARKBLOOM_QWEN4_PAIR_QSA` | Pair sparse attention. | [Qwen4ExpVerifyFold8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyFold8.swift#L36) |
| `DARKBLOOM_QWEN4_PAIR_QSA_8X3X2` | Select the 8×3×2 layout. | [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L19) |
| `DARKBLOOM_QWEN4_PAIR_QSA_SHAPE` | Choose the paired attention shape. | [Qwen4ExpPairAttention](../Libraries/MLXLLM/Models/Qwen4ExpPairAttention.swift#L55) |
| `DARKBLOOM_QWEN4_PAIR_QSA_SUMS` | Sum paired attention results. | [Qwen4ExpPairAttention](../Libraries/MLXLLM/Models/Qwen4ExpPairAttention.swift#L63) |
| `DARKBLOOM_QWEN4_PAIR_SCALAR_ROUTE` | Route paired scalars. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L371) |

#### Prompt expert kernels

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_PFMOE_AHEAD_V2` | Select the second lookahead implementation. | [Qwen4ExpPrefillMoEAhead](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoEAhead.swift#L38) |
| `DARKBLOOM_QWEN4_PFMOE_EARLY_X` | Prepare inputs early. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L94) |
| `DARKBLOOM_QWEN4_PFMOE_GEMM` | Allow NAX matrix multiplication under the master prefill gate. | [Qwen4ExpPrefillMoENax](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoENax.swift#L45) |
| `DARKBLOOM_QWEN4_PFMOE_GRID8` | Choose the eight-way grid. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L92) |
| `DARKBLOOM_QWEN4_PFMOE_REGFAST_VEC` | Vectorize the register path. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L97) |
| `DARKBLOOM_QWEN4_PFMOE_REGISTERS` | Use register staging. | [Qwen4ExpPrefillMoENax](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoENax.swift#L59) |
| `DARKBLOOM_QWEN4_PFMOE_REG_FAST` | Use the fast register schedule. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L22) |
| `DARKBLOOM_QWEN4_PFMOE_REG_FAST_TILE_MAJOR` | Order register work by tile. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L39) |
| `DARKBLOOM_QWEN4_PFMOE_ROUTER` | Route prompt experts. | [Qwen4ExpPrefillMoERoute](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERoute.swift#L40) |
| `DARKBLOOM_QWEN4_PFMOE_ROUTER_SG` | Set router SIMD grouping. | [Qwen4ExpPrefillMoERoute](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERoute.swift#L108) |
| `DARKBLOOM_QWEN4_PFMOE_SORT` | Sort expert assignments. | [Qwen4ExpPrefillMoERoute](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERoute.swift#L41) |
| `DARKBLOOM_QWEN4_PFMOE_SPLIT_EARLY` | Split work early. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L55) |
| `DARKBLOOM_QWEN4_PFMOE_SPLIT_ROWS` | Set the row split. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L43) |
| `DARKBLOOM_QWEN4_PFMOE_STRIPES` | Stripe prompt work. | [Qwen4ExpPrefillMoENax](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoENax.swift#L60) |
| `DARKBLOOM_QWEN4_PFMOE_WIDE` | Allow the wide schedule on short windows. | [Qwen4ExpPrefillMoENax](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoENax.swift#L47) |
| `DARKBLOOM_QWEN4_PFMOE_WIDE_EARLY` | Start wide work early. | [Qwen4ExpPrefillMoERegFast](../Libraries/MLXLLM/Models/Qwen4ExpPrefillMoERegFast.swift#L87) |

#### Vocabulary projection

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_PICK_VECTOR` | Vectorize token selection. | [CBv2ParallelArgMax](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2ParallelArgMax.swift#L240) |
| `DARKBLOOM_QWEN4_PLANE_HEAD` | Use the plane head. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L106) |
| `DARKBLOOM_QWEN4_PLANE_HEAD_BITS` | Choose plane precision. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L52) |
| `DARKBLOOM_QWEN4_PLANE_HEAD_FP16` | Use half precision. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L69) |
| `DARKBLOOM_QWEN4_PLANE_HEAD_LOG` | Log plane execution. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L110) |
| `DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8` | Pair plane work. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L78) |
| `DARKBLOOM_QWEN4_PLANE_HEAD_ROW24_FAST` | Specialize for 24 rows. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L84), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L25) |
| `DARKBLOOM_QWEN4_PLANE_HEAD_V3` | Select the third plane implementation. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L60) |
| `DARKBLOOM_QWEN4_PLANE_NAX_L2OPT` | Tune NAX cache behavior. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2098), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L23) |
| `DARKBLOOM_QWEN4_PLANE_RESCUE_TC8_NOSPILL` | Select the TC8 rescue kernel variant. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L2099), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L24) |
| `DARKBLOOM_QWEN4_PLANE_V3_F16` | Use half precision for version three. | [Qwen4ExpPlaneHead](../Libraries/MLXLLM/Models/Qwen4ExpPlaneHead.swift#L96) |

#### PLE and prompt execution

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_EXP_SHARED_PREPARE` | `1` lets a Flash-Next load set the kernel choices it shares with Qwen4-35B-A3B. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L6016) |
| `DARKBLOOM_QWEN4_PLE_FUSED_CHAINS` | Fuse PLE chains. | [Qwen4ExpPLEFusedChains](../Libraries/MLXLLM/Models/Qwen4ExpPLEFusedChains.swift#L27) |
| `DARKBLOOM_QWEN4_PLE_FUSED_CONV` | Fuse convolution. | [Qwen4ExpPLEConvKernel](../Libraries/MLXLLM/Models/Qwen4ExpPLEConvKernel.swift#L32) |
| `DARKBLOOM_QWEN4_PLE_FUSED_MIX` | Fuse mixing. | [Qwen4ExpPLEMixKernel](../Libraries/MLXLLM/Models/Qwen4ExpPLEMixKernel.swift#L34) |
| `DARKBLOOM_QWEN4_PLE_GATHER_DEQUANT` | Dequantize during gather. | [Qwen4ExpPLEShardGather](../Libraries/MLXLLM/Models/Qwen4ExpPLEShardGather.swift#L274) |
| `DARKBLOOM_QWEN4_PLE_GROUPED_GATHER` | Group gathers. | [Qwen4ExpPLEGroupedGather](../Libraries/MLXLLM/Models/Qwen4ExpPLEGroupedGather.swift#L27) |
| `DARKBLOOM_QWEN4_PLE_GROUPED_PREFILL` | Group prompt work. | [Qwen4ExpPLEGroupedGather](../Libraries/MLXLLM/Models/Qwen4ExpPLEGroupedGather.swift#L28) |
| `DARKBLOOM_QWEN4_PLE_ID_KERNEL_PROMPT` | Generate prompt n-gram IDs. | [Qwen4ExpNGramIDKernel](../Libraries/MLXLLM/Models/Qwen4ExpNGramIDKernel.swift#L52) |
| `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND` | Set the dense prefill band. | [Qwen4ExpPrefillDense](../Libraries/MLXLLM/Models/Qwen4ExpPrefillDense.swift#L36) |
| `DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS` | Select dense banks. | [Qwen4ExpPrefillDense](../Libraries/MLXLLM/Models/Qwen4ExpPrefillDense.swift#L78) |
| `DARKBLOOM_QWEN4_PREFILL_EARLY_LAYERS` | Submit early prompt layers. | [Qwen4ExpPrefillLayerSubmit](../Libraries/MLXLLM/Models/Qwen4ExpPrefillLayerSubmit.swift#L26) |
| `DARKBLOOM_QWEN4_PREFILL_HEAD_START` | Start prompt work ahead. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L7230) |
| `DARKBLOOM_QWEN4_PREFILL_ROW_OWNED_ROUTE` | Assign routing to rows. | [Qwen4ExpSparseMoePrefill](../Libraries/MLXLLM/Models/Qwen4ExpSparseMoePrefill.swift#L556) |
| `DARKBLOOM_QWEN4_PREFILL_SLICE_DEBUG` | Trace layer slicing. | [CBv2LayerSliceEngine](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2LayerSliceEngine.swift#L36) |
| `DARKBLOOM_QWEN4_PREFILL_STRIDED_GATE` | Use strided gates. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L1151) |
| `DARKBLOOM_QWEN4_PROMPT_LAST_MASK` | Mask the last prompt position. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L5673) |
| `DARKBLOOM_QWEN4_PROMPT_Q_SCALE_ONCE` | Scale prompt queries once. | [CBv2Qwen4CausalSoftmax](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2Qwen4CausalSoftmax.swift#L44) |
| `DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW` | Use a single tail row. | [Qwen4ExpPromptTailHead](../Libraries/MLXLLM/Models/Qwen4ExpPromptTailHead.swift#L32) |
| `DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW_COALESCED` | Coalesce the single row. | [Qwen4ExpPromptTailHead](../Libraries/MLXLLM/Models/Qwen4ExpPromptTailHead.swift#L38) |
| `DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW_ROLL2` | Unroll the single row twice. | [Qwen4ExpPromptTailHead](../Libraries/MLXLLM/Models/Qwen4ExpPromptTailHead.swift#L43) |
| `DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD` | Project the prompt tail. | [Qwen4ExpPromptTailHead](../Libraries/MLXLLM/Models/Qwen4ExpPromptTailHead.swift#L21) |

#### Sparse selection and attention

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_QSA_B3_K_FIRST` | Score keys first for eligible Ultra banks, unless bitmap selection owns the reduction. | [Qwen4ExpWideSelect](../Libraries/MLXLLM/Models/Qwen4ExpWideSelect.swift#L577) |
| `DARKBLOOM_QWEN4_QSA_B3_K_FIRST_TRACE` | Trace key-first dispatch separately from loading. | [Qwen4ExpWideSelect](../Libraries/MLXLLM/Models/Qwen4ExpWideSelect.swift#L821) |
| `DARKBLOOM_QWEN4_QSA_BLOCK_BITMAP` | Use the Ultra bitmap reduction after its parity check. | [Qwen4ExpBlockBitmap](../Libraries/MLXLLM/Models/Qwen4ExpBlockBitmap.swift#L10), [Qwen4ExpLongTopK](../Libraries/MLXLLM/Models/Qwen4ExpLongTopK.swift#L31) |
| `DARKBLOOM_QWEN4_QSA_BLOCK_BITMAP_TRACE` | Trace bitmap selection. | [Qwen4ExpBlockBitmap](../Libraries/MLXLLM/Models/Qwen4ExpBlockBitmap.swift#L57) |
| `DARKBLOOM_QWEN4_QSA_DROP_ROW_REFS` | Release gathered row references. | [CBv2Qwen4Gathered](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2Qwen4Gathered.swift#L389) |
| `DARKBLOOM_QWEN4_QSA_INDEXER_NAX_BN` | Set the NAX block width. | [Qwen4ExpQSAIndexerNax](../Libraries/MLXLLM/Models/Qwen4ExpQSAIndexerNax.swift#L56) |
| `DARKBLOOM_QWEN4_QSA_INDEX_INPLACE` | Update the index in place. | [Qwen4ExpQSA](../Libraries/MLXLLM/Models/Qwen4ExpQSA.swift#L2287), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L28) |
| `DARKBLOOM_QWEN4_QSA_PAIR8_PIPE` | Pipeline paired attention. | [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L26), [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L935) |
| `DARKBLOOM_QWEN4_QSA_PAIR8_SDPA` | Select the paired attention kernel after its dtype check. | [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L18), [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L85) |
| `DARKBLOOM_QWEN4_QSA_PREFILL_ASC_TOPK` | Order selected prompt blocks ascending. | [Qwen4ExpQSA](../Libraries/MLXLLM/Models/Qwen4ExpQSA.swift#L656) |
| `DARKBLOOM_QWEN4_QSA_PREFILL_TOPK` | Select prompt top-k blocks. | [Qwen4ExpQSA](../Libraries/MLXLLM/Models/Qwen4ExpQSA.swift#L637) |
| `DARKBLOOM_QWEN4_QSA_PV_TUNE` | Tune probability-value multiplication. | [Qwen4ExpDecodePV](../Libraries/MLXLLM/Models/Qwen4ExpDecodePV.swift#L102) |
| `DARKBLOOM_QWEN4_QSA_QK_FAST` | Use fast query and key work. | [Qwen4ExpQSAQKLanes](../Libraries/MLXLLM/Models/Qwen4ExpQSAQKLanes.swift#L37) |
| `DARKBLOOM_QWEN4_QSA_QK_LANES` | Choose query and key lane layout. | [Qwen4ExpQSAQKLanes](../Libraries/MLXLLM/Models/Qwen4ExpQSAQKLanes.swift#L26) |
| `DARKBLOOM_QWEN4_QSA_QK_PREFILL` | Prepare prompt queries and keys. | [Qwen4ExpRMSNormKernel](../Libraries/MLXLLM/Models/Qwen4ExpRMSNormKernel.swift#L757) |
| `DARKBLOOM_QWEN4_QSA_QK_PREWORK` | Fuse query and key work for checked widths. | [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L103) |
| `DARKBLOOM_QWEN4_QSA_QK_PREWORK_RACE` | Compare prework implementations. | [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L27), [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L98) |
| `DARKBLOOM_QWEN4_QSA_SDPA_FAST` | Allow the fast path by default after a dtype check. | [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L68) |
| `DARKBLOOM_QWEN4_QSA_SELECTOR_LOW_TG` | Reduce selector threadgroup usage. | [Qwen4ExpDecodeSelector](../Libraries/MLXLLM/Models/Qwen4ExpDecodeSelector.swift#L176) |
| `DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_W4` | Request four warps for GQA 8: `race`, `force`, `w4k1v1`, `w4k1v0` or `w4k0v0`. Other values disable this option. | [Qwen4ExpQSASparseSplit](../Libraries/MLXLLM/Models/Qwen4ExpQSASparseSplit.swift#L83) |
| `DARKBLOOM_QWEN4_QSA_TILE3` | Allow the three-projection tile by default for eligible four-row inputs. | [CBv2Qwen4QSATile3](../Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2Qwen4QSATile3.swift#L10) |
| `DARKBLOOM_QWEN4_QSA_TOPK_WIDE` | Use wide top-k reduction. | [Qwen4ExpQSAIndexer](../Libraries/MLXLLM/Models/Qwen4ExpQSAIndexer.swift#L1200) |

#### Verification, routing and shared experts

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_RECURRENT_SPEC_CACHE` | Cache speculative recurrent state. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L5612) |
| `DARKBLOOM_QWEN4_RESCORE_CONF` | Gate rescoring by confidence. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L60) |
| `DARKBLOOM_QWEN4_RESCORE_CONF_FLIPP4` | Select the alternative P4 confidence rule. | [Qwen4ExpDraftListQMV](../Libraries/MLXLLM/Models/Qwen4ExpDraftListQMV.swift#L63), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L35) |
| `DARKBLOOM_QWEN4_RMSNORM_WIDE` | Use wide RMS normalization. | [Qwen4ExpWideRMSNorm](../Libraries/MLXLLM/Models/Qwen4ExpWideRMSNorm.swift#L21) |
| `DARKBLOOM_QWEN4_ROUTER_BF12` | Use BF12 routing. | [Qwen4ExpDecodeRouting](../Libraries/MLXLLM/Models/Qwen4ExpDecodeRouting.swift#L795), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L29) |
| `DARKBLOOM_QWEN4_ROUTER_MT_UNROLL` | Unroll multi-token routing. | [Qwen4ExpDecodeRouting](../Libraries/MLXLLM/Models/Qwen4ExpDecodeRouting.swift#L586) |
| `DARKBLOOM_QWEN4_ROUTER_PREFETCH` | Prefetch registered router banks after a successful load check. | [Qwen4ExpDecodeRouting](../Libraries/MLXLLM/Models/Qwen4ExpDecodeRouting.swift#L282) |
| `DARKBLOOM_QWEN4_SDPA_GATE_LANES` | Distribute attention gating across lanes. | [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L2372) |
| `DARKBLOOM_QWEN4_SDPA_TAIL` | Handle the attention tail. | [PagedDirectVectorSDPA](../Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedDirectVectorSDPA.swift#L2382) |
| `DARKBLOOM_QWEN4_SHARED_BESIDE_EXPERTS` | Launch shared work alongside routed experts. | [Qwen4ExpPromptLaunches](../Libraries/MLXLLM/Models/Qwen4ExpPromptLaunches.swift#L128) |
| `DARKBLOOM_QWEN4_SHARED_EARLY` | Start shared work early. | [Qwen4ExpPromptLaunches](../Libraries/MLXLLM/Models/Qwen4ExpPromptLaunches.swift#L124) |
| `DARKBLOOM_QWEN4_SHARED_GATE_UP_DIRECT` | Project shared gate and up directly. | [Qwen4ExpPromptLaunches](../Libraries/MLXLLM/Models/Qwen4ExpPromptLaunches.swift#L123) |
| `DARKBLOOM_QWEN4_SINGLE_DEDUP_FRONT` | Deduplicate single-row front work. | [Qwen4ExpExpertFrontLanes](../Libraries/MLXLLM/Models/Qwen4ExpExpertFrontLanes.swift#L138) |
| `DARKBLOOM_QWEN4_SINGLE_TAIL_TGP` | Set tail threadgroup geometry. | [Qwen4ExpExpertTail](../Libraries/MLXLLM/Models/Qwen4ExpExpertTail.swift#L68) |
| `DARKBLOOM_QWEN4_SMALL` | Select small-row kernels. | [Qwen4ExpSmallRows](../Libraries/MLXLLM/Models/Qwen4ExpSmallRows.swift#L29) |
| `DARKBLOOM_QWEN4_SMALL_MIXER` | Use the small-row mixer. | [Qwen4ExpSmallRows](../Libraries/MLXLLM/Models/Qwen4ExpSmallRows.swift#L59) |
| `DARKBLOOM_QWEN4_TAIL_PICK` | Choose an expert tail path. | [Qwen4ExpExpertTail](../Libraries/MLXLLM/Models/Qwen4ExpExpertTail.swift#L131) |
| `DARKBLOOM_QWEN4_TAIL_VEC` | Vectorize expert tail work. | [Qwen4ExpExpertTail](../Libraries/MLXLLM/Models/Qwen4ExpExpertTail.swift#L58) |
| `DARKBLOOM_QWEN4_TARGET_EMBED_ROWS` | Embed target rows. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L3751) |

#### Verification tiles and submission

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_TILE_R4` | Tile four rows. | [Qwen4ExpTileR4](../Libraries/MLXLLM/Models/Qwen4ExpTileR4.swift#L35) |
| `DARKBLOOM_QWEN4_TILE_R4_HALF` | Use half precision for four-row tiles. | [Qwen4ExpTileR4](../Libraries/MLXLLM/Models/Qwen4ExpTileR4.swift#L77) |
| `DARKBLOOM_QWEN4_VERIFY_COALESCE` | Coalesce verification submissions. | [Qwen4ExpLayerSubmission](../Libraries/MLXLLM/Models/Qwen4ExpLayerSubmission.swift#L128) |
| `DARKBLOOM_QWEN4_VERIFY_FIRST_MIXER_SUBMIT` | Submit the first mixer early. | [EngineLoopV2+MTPExecution](../Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/EngineLoopV2+MTPExecution.swift#L68) |
| `DARKBLOOM_QWEN4_VERIFY_FOLD8` | Fold verification into eight rows. | [Qwen4ExpVerifyFold8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyFold8.swift#L21) |
| `DARKBLOOM_QWEN4_VERIFY_FOLD8_COMPACT` | Compact folded rows. | [Qwen4ExpVerifyFold8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyFold8.swift#L72), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L37) |
| `DARKBLOOM_QWEN4_VERIFY_FOLD8_PAIR_ROWS` | Pair folded rows. | [Qwen4ExpVerifyFold8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyFold8.swift#L57) |
| `DARKBLOOM_QWEN4_VERIFY_FOLD8_ROWS` | Set the fold row count. | [Qwen4ExpVerifyFold8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyFold8.swift#L22) |
| `DARKBLOOM_QWEN4_VERIFY_INDEX_SHAPE` | Choose the verification index layout. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L1156) |
| `DARKBLOOM_QWEN4_VERIFY_TILE8` | Tile eight verification rows. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L15) |
| `DARKBLOOM_QWEN4_VERIFY_TILE8_RF` | Set register use for eight-row tiles. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L28) |
| `DARKBLOOM_QWEN4_VERIFY_TILE8_SHUFFLE` | Shuffle tile inputs. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L21) |
| `DARKBLOOM_QWEN4_VERIFY_TILE8_STRIP_VEC` | Vectorize tile strips. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L530), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L40) |
| `DARKBLOOM_QWEN4_VERIFY_TILE8_W23_OUT` | Choose W23 output layout. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L43) |
| `DARKBLOOM_QWEN4_VERIFY_TILE8_W4_VEC` | Vectorize width-four work. | [Qwen4ExpVerifyTile8](../Libraries/MLXLLM/Models/Qwen4ExpVerifyTile8.swift#L51), [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L38) |

#### Warm-up and memory

| Key | Purpose or restriction | SDK source |
| --- | --- | --- |
| `DARKBLOOM_QWEN4_WARM_ONCE` | Warm weights once. | [Qwen4ExpWeightWarm](../Libraries/MLXLLM/Models/Qwen4ExpWeightWarm.swift#L84) |
| `DARKBLOOM_QWEN4_WAVE6_KERNEL_PINS` | Pin Wave 6 kernel choices. | [Qwen4ExpKernelTable](../Libraries/MLXLMCommon/Qwen4ExpKernelTable.swift) |
| `DARKBLOOM_QWEN4_WAVE6_PREFOLD_HEAD_SKIP` | Skip head work during Wave 6 prefold. | [Qwen4ExpWave6Gates](../Libraries/MLXLLM/Models/Qwen4ExpWave6Gates.swift#L17) |
| `DARKBLOOM_QWEN4_WEIGHT_WARM` | Warm weights. | [Qwen4ExpWeightWarm](../Libraries/MLXLLM/Models/Qwen4ExpWeightWarm.swift#L62) |
| `DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR` | Choose warm-up windows for four-row work. | [Qwen4ExpWeightWarm](../Libraries/MLXLLM/Models/Qwen4ExpWeightWarm.swift#L64) |
| `DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR_ONLY` | Off by default; exactly `1` leaves the reads out of windows of one to three rows, whatever `DARKBLOOM_QWEN4_WEIGHT_WARM` says, and keeps those of four. | [Qwen4ExpWeightWarm](../Libraries/MLXLLM/Models/Qwen4ExpWeightWarm.swift#L67) |
| `DARKBLOOM_QWEN4_WEIGHT_WARM_KB` | Set the warm-up size in KiB. | [Qwen4ExpWeightWarm](../Libraries/MLXLLM/Models/Qwen4ExpWeightWarm.swift#L90) |
| `DARKBLOOM_QWEN4_WIRED_LIMIT` | Set the wired memory limit. | [Qwen4Exp](../Libraries/MLXLLM/Models/Qwen4Exp.swift#L20) |

#### Sparse and projection experiments

| Optional key | Activation and rollback |
| --- | --- |
| `DARKBLOOM_QWEN4_B3_BLOCK_GATHER` | `blocks` or `pair` requests grouped selected K/V on eligible Ultra banks. Width one uses blocks. Unset disables. |
| `DARKBLOOM_QWEN4_B3_BLOCK_GATHER_TRACE` | Diagnostic only. Use `1` with the gather mode or leave absent. Other values veto gather. |
| `DARKBLOOM_QWEN4_QSA_BATCHED_HEADPACK` | Request batched wide scoring with headpack 32 or 64 on Ultra. Off by default. |
| `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH` | Request batched overlays with batched headpack 32 and the pooled overlay partner. Off by default. |
| `DARKBLOOM_QWEN4_QSA_COMPACT_LONG_SUFFIX` | `1` requests eligible sparse suffix tiles up to 64 tokens on Ultra. Leave the width 7/8 override absent. |
| `DARKBLOOM_QWEN4_QSA_SCORE_STREAM` | Opt into streaming selector scores for checked kinds. Unset restores parent scoring. |
| `DARKBLOOM_QWEN4_QSA_ROW_LISTS` | Opt into row lists for eligible prompt queries. Unset restores the parent attention path. |
| `DARKBLOOM_QWEN4_QMV_SHARED_KSPLIT` | Opt into split-K for checked multirow shared projections. Unset restores the ordinary projection. |
| `DARKBLOOM_QWEN4_OUT_TILE_ROWS6` | Opt into the six-row output tile. Unset keeps the previous layout. |

#### Two to four requests in one step

All off by default. Each brings a part of the one-request path to several requests. Tokens stay the same.

| Optional key | Activation and rollback |
| --- | --- |
| `DARKBLOOM_QWEN4_QSA_ROWS_WIDE_BN` | `8` or `16` keys a subtile in the wide index scores of several requests, as `DARKBLOOM_QWEN4_QSA_WIDE_BN` for one. Unset or any other value keeps 32. |
| `DARKBLOOM_QWEN4_PLANE_HEAD_COHORT` | `1` searches the output head's 4-bit rows for greedy windows of several requests with at most eight rows together. Unset scores the whole head. |
| `DARKBLOOM_QWEN4_COHORT_ONE_WINDOW` | `1` runs the mixers, projections and experts of a verify window of several requests with at most four rows together as one request's window. Unset keeps the kernels for several requests. |
| `DARKBLOOM_QWEN4_COHORT_WINDOW_ROWS` | `N` (6 to 12, needs `COHORT_ONE_WINDOW=1`): windows of 6, 8, 9 and 12 rows of several requests, up to `N`, run their experts as one window too and search the output head in one pass. The experts' launches are taken at load only on the bits every row has alone. Unset: four rows. |
| `DARKBLOOM_QWEN4_MTP_SECOND_DRAFT_FIRST` | exactly `1` submits the second draft of a request that writes alone as soon as the round before is read, ahead of counting and sending its tokens and planning the next round. The same drafts from the same head rows; one the round does not use is dropped. Off otherwise. |
| `DARKBLOOM_QWEN4_MTP_COPY_STEP` | `N` (3 to 6): a request whose newest tokens repeat an earlier stretch of its own text gets a step of its own with up to `N` copied drafts; its neighbours sit that step out, never twice in a row. Requests with pictures then index their answer. `COPY_STEP_MATCH` (4 to 32, default 6) is the match it needs. Unset copies only as before. Drafts only. |
| `DARKBLOOM_QWEN4_MTP_COPY_STEP_MATCH` | `4` to `32`: how many of a request's newest tokens must repeat before a step of `COPY_STEP` is taken. Unset needs 6. Drafts only. |
| `DARKBLOOM_QWEN4_MTP_COPY_STEP_ALONE` | `1`: only a request that writes alone takes the steps of `COPY_STEP`. Unset lets a request in company take them too. Drafts only. |
| `DARKBLOOM_QWEN4_MTP_COHORT_DRAFT_LISTS` | `1`: two to four requests score their drafts on their own compact lists, as one request does. Unset scores them together on the wide prefix. Drafts only. |
| `DARKBLOOM_QWEN4_MTP_COHORT_SECOND_DRAFT` | `P` or `P2,P3` (above 0, at most 1; needs `COHORT_DRAFT_LISTS`): two (`P2`) or three (`P3`) requests draft a second token in the rounds where their first drafts' probabilities average at least this value. Unset keeps one draft each. Drafts only. |
| `DARKBLOOM_QWEN4_SPACING_IN_TEXT` | `1`: a request's recurrence step (two to four tokens) takes the input projection's whole row and has its distances in its text instead of reading them from ten small buffers (`Qwen4ExpSpacing`). The same values, compared at load; the load line says `spaced=true`. Counter `spaced-step(tokens)`. Unset: the present step. |
| `DARKBLOOM_QWEN4_MTP_DENSE_HISTORY` | `N` (2048 to 32768, a multiple of 1024): the draft layer attends to its whole history up to `N` tokens instead of selecting 2,048 of them past that length. Unset selects as the target does. Drafts only. |
| `DARKBLOOM_QWEN4_MTP_COHORT_THIRD_DRAFT` | The same for a third draft, on top of `COHORT_SECOND_DRAFT`. Unset keeps two at most. Drafts only. |
| `DARKBLOOM_QWEN4_MTP_BY_DRAFTER` | `1`: a checkpoint with Qwen's revised MTP head (recognized at load by three of its norm weights) drafts from the head's own next state instead of `NEXT_STATE`'s estimate, and with `COHORT_DRAFT_LISTS` drafts twice for two and three requests from a mean probability of 0.65 and 0.75. The first head and any other keep the process's settings, and so does an operator's own value. The load log names the head. Drafts only. |
| `DARKBLOOM_QWEN4_MTP_GRAMMAR_NATURAL` | `1`: a constrained row at temperature 0 (JSON answer, tool call) is verified by the token the target chooses without the grammar, wherever the grammar allows it: that token is the constrained draw then. The rows beside it keep the fast output head and the next round's early draft, and no column waits for a launch of its own. A refused token is drawn under the mask as before. Rows with a free span, a bias, penalties, logprobs or a reasoning budget keep the constrained sampler. Unset samples every column. |
| `DARKBLOOM_QWEN4_MTP_GRAMMAR_STEP_MASKS` | `1`: constrained rows (JSON answers) are drawn inside the verify step at any temperature. The step's layers are submitted first; while they run, the host reads the drafts and builds the mask of every position along them. The group keeps the next round's early draft, and no position is sampled in a launch of its own. Same masks, draws and random numbers as before. Needs a constraint that can preview (`allowsSpeculativeGrammarPreview`); rows with a bias, penalties, logprobs or a reasoning budget keep the walk at finalize. Unset samples every position there. |
| `DARKBLOOM_QWEN4_COHORT_MIXER_ROWS` | `1` runs the mixers of six, eight, nine or twelve rows of several requests with at least two rows each in launches that read their weights once. Each row count is checked at load, bit for bit, against every row alone. Unset keeps one launch group a row. |
