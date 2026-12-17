### CBv2: opt-in long-context ring/streaming/sliding attention

Add an opt-in long-context attention architecture for the contiguous backend:
owning full-attention layers can use sink-preserving streaming ring rows
(default 4 sink tokens + 1024 recent tokens) behind
`DARKBLOOM_CBV2_LONG_CONTEXT_ATTENTION`, scoped to `gpt_oss` and GPU families
15/16/17. Existing sliding-window layers keep their ring. Attention masks are
built from absolute key positions and query-block sliced; prefill, decode,
batched decode, MTP serial verify, last-query prefill and speculative staging
are routed. A qualified plan disables prefix reuse through cache identity and
`prefixReuseBackend = .unknown`. Default off; no plan means the parent path is
unchanged. Pure core harness in
`scripts/long_context_attention_harness.swift`; GPU/model quality and speed
qualification is still required before enabling.
