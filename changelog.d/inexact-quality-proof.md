Add the offline inexact-candidate quality-proof harness under
`scripts/quality-proof/` and its opt-in real-model Qwen4 probe
(`Qwen4InexactQualityProofProbeTests`). The lane pins model/binary/metallib/
corpus identities, requires explicit M5-family and Qwen4 model-type scope,
exact parent-rollback flags, positive candidate invocation counters and an
exact legacy/control repeat, and gates teacher-forced NLL/perplexity on at
least 32,768 real tokens across early/mid/late context buckets, sampled
full-vocabulary logit error, first greedy divergence and near-tie/non-near-tie
argmax mismatches against explicit plan thresholds. Receipts are deterministic
and carry no raw tokens or logits; synthetic self-test receipts are clearly
labelled and never claim real-weight qualification. No model weights, defaults,
flags or production paths change. The real-model run is UNRUN until an assigned
T3-HW M5 lane executes it; the harness never approves an ON flip and ON
readiness still requires separate speed evidence and owner review.
