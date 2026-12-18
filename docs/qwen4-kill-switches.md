# Qwen4 kill switches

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
| `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY` | on for `qwen4_moe`, off for Flash-Next | forces copied-context drafts on or off | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES` | off | `1`: copied-draft rounds count as depth-cost samples again (the behaviour before they were excluded) | `on` | Qwen4 targets with context copy |
| `DARKBLOOM_QWEN4_MTP_D3_BUMP` | off for `qwen4_moe` (a fully accepted two-draft round does not raise the third draft's estimate), on for Flash-Next | `1` restores the bump; `0` removes it | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_MTP_COST_REFRESH` | on for `qwen4_moe`, off for Flash-Next | forces cost refresh; tokens unaffected | `tri` | set: every Qwen4 target |
| `DARKBLOOM_QWEN4_CHECKPOINT_GRID` | on for company-invariant A3B on M5 | `0`: parent untagged manifests and ordinary recurrent capture | `off` | A3B |
| `DARKBLOOM_QWEN4_NEAR_END_CHECKPOINT` | off | `1` plus a configured demand floor ends the crossing cell at the near-end boundary. A cut grants no grid proof: off-grid donors are not stored under authenticated capture. `0` restores whole cells. | `off` | A3B |
| `DARKBLOOM_CBV2_FINISHING_PROMPT_LANE_ON_GRID` | off | `1` permits a whole-cell claim, including a warm remainder that survives its reuse clamp. Claims pay reuse bytes and projected verify work. `0` restores ordinary queue order. | `off` | company-invariant grid |
| `DARKBLOOM_QWEN4_CHECKPOINT_DUAL_TIER` | on for A3B on M5 | `0`: durable-only capture and lookup when both banks exist | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_RESTORE_HOST` | on for A3B on M5 | `0`: parent empty host vocabulary and context-copy history at adoption | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_SHORT_PRIME` | on for A3B on M5 | `0`: parent 4,096 default; explicit prime count still wins | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_TAIL_V2` | on for A3B on M5 | `0`: v1 full history codec and no live trim | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_TRIM_BACKLOG` | on with v2 | `0`: retain full cold backlog until capture or replay | `off` | A3B |
| `DARKBLOOM_QWEN4_MTP_PRIME_TOKENS` | 512 for qualified A3B, 4,096 for other MoE, whole history for Flash-Next | `n` ≥ 0 trusted pairs; `0` = the whole history | integer | set: every Qwen4 target |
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
| `DARKBLOOM_QWEN4_GDN_PREFILL_FOLD` | not in the SDK (dropped before merge) | no SDK code reads it; setting it changes nothing (the provider's forwarding pin lists it as inert) | — | Qwen4 |
| `DARKBLOOM_QWEN4_QSA_ONE_WARP` | not in the SDK (dropped before merge) | no SDK code reads it; setting it changes nothing (the provider's forwarding pin lists it as inert) | — | Qwen4 (GQA 8) |
| `DARKBLOOM_QWEN4_GDN_DEFER_Y` | **off** | `on`: each step's y reduction runs during the next step (the same bits) | `on` | opt-in |
| `DARKBLOOM_QWEN4_QSA_NAX` | on (M5 NAX, >16 rows, two KV heads, compression 4) | off: legacy sparse attention | `off` | A3B |
| `DARKBLOOM_QWEN4_QSA_INDEXER_NAX` | on (M5 NAX, ≥32 rows, ratio 4) | off: legacy MMA indexer | `off` | A3B |
| `DARKBLOOM_QWEN4_GDN_PIPELINED` | on (M5, unmasked T ≥64) | off: packed/blocked Kahan GDN | `off` | A3B |
| `DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB` | 512 only for unquantized M5 A3B pools passing `modelType` to `segmented`, nominal length ≥32,768 and grant ≥512 MiB; otherwise 64 | 64 restores smaller segments; 512 cannot bypass eligibility. Larger segments can retain more memory after turnover. | 64 or 512 | A3B |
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
| `DARKBLOOM_QWEN4_EXACT_SHARED_GATE` | on | `0`: the shared-expert gate takes the stock projection and the decode MoE skips the shared-gate folds; A3B prefill keeps the shared block (`Qwen4ExpSparseMoePrefill`) | **`exact 0`** |
| `DARKBLOOM_QWEN4_HC_SPLIT` | the model's (32 for `qwen4_moe` one-token calls, 16 otherwise) | `16`: the 16-way wide launch for every call (the kill switch); `32`: 32-way for every call | `16`, `32` |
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
| `DARKBLOOM_QWEN4_HC_RPT8` | off | an `on` word: the folded wide HC launch (`qwen4_hc_norm_hybrid_fold`, `DARKBLOOM_QWEN4_HC_FOLD`) takes 8 down rows a threadgroup instead of 4 for windows of 3 or more tokens (MTP verify windows, folded multirow decode rows), so half as many threadgroups reload and re-normalize the window (`Qwen4ExpHCFoldRPT8`). Only kinds whose `[qwen4-hc-rpt8]` load-time self-check matched 4 rows bit for bit take it; one- and two-token windows keep 2 / 4 rows; split 32 does not fit the staging and keeps 4. Microbench (Mac A slot D6, A3B banks, split 16): -3.5 / -13.5 / -13.9 / -14.8 % a launch at T = 3 / 4 / 5 / 8, +4.0 % at T = 2. Default-on for `qwen4_moe` waits for an in-situ timing gate. BIT-IDENTICAL | `on` |
| `DARKBLOOM_QWEN4_HC_WARM` | off | `1`: the sixteen-way launch touches its weight lines before the norm (the same values) | `exact 1` |
| `DARKBLOOM_QWEN4_MOE_FRONT_PAIRED` | off | `1`: split fronts run gate and up rows paired (the same values) | `exact 1` |
| `DARKBLOOM_QWEN4_MULTIROW_MOE_EXPERT_ORDER` | off | `on`: multirow fronts dispatch each routed tile's assignments in expert order | `on` |
| `DARKBLOOM_QWEN4_GDN_STEP_ROWS` | 4 | `8`: eight value rows per SIMD group in the fused GDN step (the same values) | `8` |
| `DARKBLOOM_QWEN4_GDN_VEC_STATE` | on (A3B; an `on` word also extends it to Flash-Next) | `off` | The fused GDN window step (`qwen4_gdn_window_step`, decode and verify windows; `_rows` for several rows' own states) goes back to reading each value row's FP32 recurrent state with four strided scalar loads per lane and writing the state stack with four scalar stores. On, the `_vec` kernels (`Qwen4ExpGDNVecState`, set per decoder layer as a task-local scope) read it as one `float4` per lane where the row is contiguous and 16-byte aligned (today's strided read otherwise), and write the stack as one `float4` per lane. The same four FP32 values move; the recurrence, its Kahan `kv_mem` and every `simd_sum` are unchanged: BIT-IDENTICAL (output, conv stack, state stack). Today's kernels and sources are unchanged |
| `DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS` | on for `qwen4_moe`, off for Flash-Next | `0`: only a round's first draft step is submitted early (the old timing: with the prefold the chained step waited for the target window's first commit while the GPU idled); `1`: every chained draft step is submitted as soon as it is built, for any target (outputs and drafts unchanged) | `tri` |
| `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH` | off | `D` > 0: exact multirow plans of three or more decode rows draft at most `D` tokens per row; the depth controller never offers, explores or probes deeper for them, a fixed depth is held to it, and the scheduler's speculation ceiling takes it (shared hook `cohortMaximumDraftDepth(decodeRows:)`, nil for every other drafter). `1` with `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=5` (the A3B default since the cohort prefold) is the A3B cohort policy waiting for its served gate. Applies to every Qwen4 target when set; policy only (tokens are the target's at any depth) | integer |
| `DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS` | unset | `4`: drafts read a 4-bit copy of the head's first tier rows; the target verifies with its own head | `4` |
| `DARKBLOOM_QWEN4_MTP_SKIP_PROMPT_REPLAY` | on for Qwen4-35B-A3B on M5 and Flash-Next; off for other Qwen4 MoE targets | an `on` word: skip assistant prompt replay for cold and restored prompts; `0` restores the prior replay policy including the configured prime-token limit | `on` / other |
| `DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS` | off | an `on` word: decode steps and MTP verify windows of requests that carry positions (image or video in the prompt, history included) pass them to the model in the canonical text form `[B, 1]` / `[B, length]` instead of broadcast to three planes `[3, B, 1]` / `[3, B, length]`. The values are the same (each row's cache offset plus its one decode delta), so attention computes the same bits. With the switch on, a positioned Qwen4 forward also classifies batch-one three-plane positions `[3, 1, length]` once at the engine scope (`CBv2Qwen4PositionTextScope`) so every full-attention layer reads the same text or multimodal verdict without repeated plane-equality readbacks; batched `[B, length]` and `[3, B, length]` tensors keep their per-row check. Off: the parent positions and per-layer check run unchanged. Qwen4 targets only (`EngineLoopV2.decodeStepPositionIds`, `EngineLoopV2.mtpVerifyPositionIds`, `EngineLoopV2.withQwen4PositionScope`) | `on` |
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
| `DARKBLOOM_QWEN4_CPU_PRERAMP` | off (opt-in; any Qwen4 model) | `first`, `linger`, `linger:<ms>` | The first step after the engine idles >= 0.1 s runs its single-threaded graph build and encode on a CPU that has dropped its performance state (+8 to +21 ms at 0.2-2 s idle). `first`: a parked helper thread keeps one core busy from that forward's start until the next forward starts or 60 ms. `linger[:W]` (W ms, default 1000, 100-5000): also, once no forward has started for 50 ms, until W ms after the last forward ended or a forward starts. Scheduling only, no tensor touched: tokens are identical. Power: <= 60 ms of one core per post-idle request, plus <= W per idle period with `linger`; nothing while steps run back to back |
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
| `DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR` | on (A3B) | `off` | Under the alone rule (`DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE`), a grammar-verified row drafts only as the plan's one decode row: a c2 cohort holding one runs plain. On, it also drafts beside exactly one decoding neighbour (`constrainedRowsMaximumDraftRows` 2); three or more rows still run plain. Policy only: tokens are the target's either way |
| `DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE` | on (A3B) | `off` | Under grammar-aware MTP (`DARKBLOOM_QWEN4_MTP_GRAMMAR`), a grammar-verified row (a token constraint outside an opted-in free span) drafts in cohorts too: a c2-c4 cohort holding one drafts with every row. On, such a row drafts only while it is the plan's one decode row; a plan of two or more decode rows that holds one cannot speculate (`constrainedRowsDraftOnlyAlone`, counted as controller fallback `grammar_cohort`), exactly as when grammar-aware MTP is off and that row is ineligible: the depth controller sees the same ineligible plan, with no offered or exploration depth and no cost or cadence sample, so the neighbours find it as a target-only cohort leaves it. Policy only: tokens are the target's either way |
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
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR` (`_CACHE_HIGH_MB`, `_RESOURCE_HIGH_PERCENT`, `_COOLDOWN_MS`) | on (2 GiB cache high-water, 80% resource high-water, 1,000 ms cooldown) | `off`: disables busy-step allocator pressure trimming and deterministic finalized-step graph root release (`CBv2AllocatorGovernorConfig`). Same tokens. | `off` | CBv2 engines |
| `DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2` | on (segmented pools) | `off`: restores the flat page-map and parent segmented free-page allocator (`CBv2PagedAllocatorV2`). Same KV contents and tokens. | `off` | segmented CBv2 paged pools |
| `DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE` | on | `off`: builds fresh segment `bounds`/`value_offsets` metadata arrays per segmented gather/scatter pass (`PagedSegmentBindingCache`). Bit-identical. | `off` | segmented CBv2 paged pools |
| `DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE` | on | `off`: restores the scalar quantized checkpoint row encoder (`CBv2CheckpointRowEncodeFastPath`). Byte-identical. | `off` | quantized checkpoint export |
| `DARKBLOOM_MMAP_WEIGHTS` | on | `off`: restores the stock eager safetensors weight loader instead of lazy zero-copy `MAP_PRIVATE` shard mappings with parked warm reuse (`MappedWeightResidency`). Byte-identical. | `off` | safetensors checkpoint load |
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
