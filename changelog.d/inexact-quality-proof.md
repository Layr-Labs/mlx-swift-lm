Add the offline inexact-candidate quality-proof harness under
`scripts/quality-proof/` and its opt-in real-model Qwen4 probe
(`Qwen4InexactQualityProofProbeTests`). The lane pins model/binary/metallib/
corpus identities, requires explicit M5-family and Qwen4 model-type scope,
exact parent-rollback flags, positive candidate invocation counters and an
exact legacy/control repeat, and gates teacher-forced NLL/perplexity on at
least 32,768 real tokens across early/mid/late context buckets, sampled
full-vocabulary logit error, first greedy divergence and near-tie/non-near-tie
argmax mismatches against explicit plan thresholds. Receipts are deterministic
and carry no raw token ids, argmax ids or logits (divergence/mismatch records
keep only opaque `detail_sha256` digests, positions, margins and flags);
synthetic self-test receipts are clearly labelled and never claim real-weight
qualification. Verification requires both plan and round and always recomputes
the round; the receipt key set, complete 14-gate set and receipt schema are
validated, and plan/arm/host/candidate/machine keys are exact (unknown or
missing fields refused). The real-model probe/fixture target Qwen4-35B-A3B
(`qwen4_moe`/`qwen4_moe_text`) with effective text model type and memory PLE
residency; `compute_pins` derives and registry-checks the effective text type,
and Flash-Next (`qwen4_exp`/`qwen4_exp_text`) is out of scope and refused. No
model weights, defaults, flags or production paths change. Threshold schema
validation enforces no policy ceiling; receipts echo thresholds so reviewers
must reject lax values, and huge thresholds are not ON evidence. The
real-model run is UNRUN until an assigned T3-HW M5 lane executes it; the
harness never approves an ON flip and ON readiness still requires separate
speed evidence and owner review.
