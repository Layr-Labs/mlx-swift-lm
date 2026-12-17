# CBv2 long-context ring / streaming / sliding attention (default off)

## Status

Opt-in, default off. Enabled only when **all** of these hold:

1. `DARKBLOOM_CBV2_LONG_CONTEXT_ATTENTION=1` (also `true`/`yes`/`on`; anything else is off).
2. The caller passes an explicit qualified model type (`gpt_oss` today) and the
   device architecture maps to a qualified chip family (15/16/17). Unknown
   model types and architectures return no plan and run the parent path.
3. The layer layout is eligible: owning full-attention layers, no KV sharing,
   no bidirectional attention, no extra per-token storage and no Qwen4 QSA
   side-state. An ineligible layout falls back **whole** to the parent path.

The plan is resolved by
`CBv2LongContextAttentionArchitecture.resolve(modelType:chipFamily:environment:)`
and passed explicitly through
`CBv2ContiguousBackendConfig(longContextAttention:)`. With no plan the
contiguous backend creates the same rows and keeps the same prefix-reuse
backend identity as before; no new row code runs. The provider does not forward
the switch yet (follow-up: LaunchAgent registry forwarding of the exact reviewed
value and provider-side model/chip plumbing; geometry overrides drop reviewed
serving profiles).

## Architecture

One ring geometry covers both sliding and streaming attention:

- **Sliding window** is the `sinkTokens == 0` case of the same modular ring
  (the parent `CBv2WindowedSequenceKV` already implements it for model sliding
  layers, which stay untouched).
- **Streaming attention** keeps the first `sinkTokens` positions (default 4) in
  fixed slots `[0, sinkTokens)` that are never overwritten and keeps the recent
  `recentWindow` positions (default 1024) in a modular ring at
  `[sinkTokens, capacity)`.
  A query at absolute position `q` attends key `p` iff
  `p <= q && (p < sinkTokens || p > q - recentWindow)`.

For the qualified layout, owning `.full` layers become
`CBv2StreamingRingSequenceKV` rows with `capacity = sinkTokens + recentWindow`
slots; existing `.slidingWindow` layers keep `CBv2WindowedSequenceKV`.
`update()` returns the pre-eviction view (sinks + recent history needed by the
chunk + the new chunk) and records the absolute key position vector. Attention
builds an explicit boolean mask from absolute query/key positions, block-slicing
queries by `queryBlockSize` so the score tensor stays bounded by the ring +
block, not the context length.

### Dispatch coverage

`CBv2AttentionV1` routes streaming rows before the parent attention branches at
every contiguous update/attend site:

- prefill chunks and decode through `updateAndAttendRow` (B=1 and packed B>1);
- batched B>1 decode in `updateAndAttend`;
- MTP serial verify queries through `updateAndAttendRowSerialQueries`;
- last-query prefill through `updateAndAttendLastQuery`;
- speculative MTP rounds through `beginSpeculativeWrite` /
  `commitSpeculativeWrite` (ring writes are staged until commit, so rollback is
  value-exact);
- multimodal span contexts are rejected loudly (the plan is not eligible for
  span attention) and KV-borrowing sources reject streaming rows; the layout
  gate already excludes KV-sharing layouts.

Rollback in plain mode moves `absoluteOffset` back and never re-exposes slots
destroyed by ring aliasing; `fastForward` traps because prefix replay is not
supported under a streaming plan.

### Cache identity and prefix reuse

The streaming geometry is a numeric switch, so it is part of cache identity
(`CBv2LongContextAttentionPlan.cacheIdentity`) and a qualified plan makes
`prefixReuseBackend` `.unknown`: prefix capability derivation fails closed, and
prefix adoption/complete-checkpoint codecs throw instead of restoring state
computed under another setting.

## Tests and harness

Pure core addressing/policy/mask harness (CPU only, no MLX/GPU):

```sh
swiftc Libraries/MLXLMCommon/ContinuousBatchingV2/LongContext/LongContextAttentionCore.swift \
  scripts/long_context_attention_harness.swift -o /tmp/long_context_attention_harness
/tmp/long_context_attention_harness
```

It checks ring slot mapping, sink preservation, view/mask completeness,
exact attention equivalence over ring views vs full-history streaming reference,
sliding-window equivalence and policy gates. Swift tests:
`Tests/MLXLMTests/CBv2LongContextAttentionTests.swift` (core suite is pure Swift;
the runtime suite requires `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`).

## Expected memory shape (projection, not a measurement)

Illustrative GPT-OSS-20B-shaped full-layer budget (12 full layers, 8 KV heads,
head_dim 64, fp16 K+V = 24,576 bytes/token), from the CPU harness:

| context tokens | full KV bytes | streaming ring bytes | decode keys full | decode keys streaming |
|---:|---:|---:|---:|---:|
| 4,096 | 100,663,296 | 25,264,128 | 4,096 | 1,028 |
| 32,768 | 805,306,368 | 25,264,128 | 32,768 | 1,028 |
| 131,072 | 3,221,225,472 | 25,264,128 | 131,072 | 1,028 |
| 300,000 | 7,372,800,000 | 25,264,128 | 300,000 | 1,028 |
| 524,288 | 12,884,901,888 | 25,264,128 | 524,288 | 1,028 |

## Qualification required before enabling

Streaming attention evicts keys outside sinks + recent window, so it is a
**numeric/behavior change** and must not be enabled without:

1. Teacher-forced NLL/perplexity and max logit error vs the parent contiguous
   path on >=32K real tokens at several positions, first greedy divergence, and
   plain vs MTP / B=1-4 / restored-prefix token parity under the switch.
2. Hardware ABBA speed and peak-memory runs on an assigned T3-HW lane (M5/M3
   GPU results UNRUN here), prefill 4K to 300K and decode 4K to 200K.
3. Provider switch forwarding at the exact reviewed off value plus a canary and
   exact rollback (unset the plan/switch -> parent path byte-for-byte).
