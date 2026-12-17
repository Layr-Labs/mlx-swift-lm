# Inexact-candidate quality proof harness

> Last updated: 2026-12-16

This document defines the offline quality-proof lane for candidates whose
numerics intentionally differ from the parent path (for example the Qwen4
prefill switches named in `Qwen4ExpInexactOptIn`). It proves quality-neutrality
with teacher-forced NLL/perplexity on at least 32,768 real tokens across three
context-position buckets, maximum full-vocabulary logit error against the
exact parent arm at sampled positions, first greedy divergence, and an exact
control-arm repeat. It never changes weights, defaults, flags or production
state, and it never approves an ON flip.

The harness is standard-library Python under `scripts/quality-proof/`. The
real-model probe is an opt-in XCTest (`Qwen4InexactQualityProofProbeTests`)
that runs only on an assigned `T3-HW` M5 lane. **The real-model run is UNRUN in
this change**: no T3-HW lane was assigned to the authoring device (Apple M3
Ultra), and the M5-scoped Qwen4 inexact path does not qualify on that host.
The committed receipts are deterministic synthetic harness self-tests; they
are labelled `synthetic` and can never produce `QUALITY_NEUTRAL` or qualify
real weights.

## Scope registry

A candidate must be registered in `proof/registry.py` with its model types,
chip family and a probe invocation counter. Anything unregistered, another
model type, or another chip is refused before a plan or round is evaluated.
The only registered target is Qwen4-35B-A3B (`qwen4_moe`, `qwen4_moe_text`).
Flash-Next (`qwen4_exp`, `qwen4_exp_text`) is out of scope and is refused by
the registry, plan validation, `compute_pins`, and the real-model fixture/probe;
expanding to Flash-Next would be a separate reviewed numerics change to
`Qwen4ExpInexactOptIn.qualified`.

| flag | models | chips | probe counter |
| --- | --- | --- | --- |
| `DARKBLOOM_QWEN4_QSA_NAX` | `qwen4_moe`, `qwen4_moe_text` | `Apple M5`, `Apple M5 Pro`, `Apple M5 Max`, `Apple M5 Ultra` | `qsa_nax` |
| `DARKBLOOM_QWEN4_QSA_INDEXER_NAX` | `qwen4_moe`, `qwen4_moe_text` | same M5 family | `qsa_indexer_nax` |
| `DARKBLOOM_QWEN4_GDN_PIPELINED` | `qwen4_moe`, `qwen4_moe_text` | same M5 family | `gdn_pipelined` |

The candidate arm must enable exactly the planned flags and keep every other
registered inexact flag off. Both the legacy and control arms must set every
registered flag to an explicit off word (`0`, `false`, `no` or `off`) for an
exact parent rollback. The candidate arm must record a positive invocation
count for every planned flag; legacy and control must record zero for every
counter. A flag without a counter (for example `DARKBLOOM_QWEN4_QSA_SCORE_BALANCE`
today) is not yet covered by this harness and must be instrumented before it
can use this lane.

## Evidence kinds and fail-closed rules

- `evidence_kind: "synthetic"` requires `machine.lane: "SYNTHETIC"`, synthetic
  corpus/arms, and produces `SYNTHETIC_HARNESS_PASS` / `SYNTHETIC_HARNESS_REJECT`
  / `SYNTHETIC_HARNESS_INCONCLUSIVE`. `quality_proven`, `on_ready` and
  `qualifies_real_weights` stay false.
- `evidence_kind: "real_model"` requires `machine.lane` starting with `T3-HW`, a
  non-empty `gpu_lock_owner`, real corpus provenance and `synthetic: false` in
  every artifact. It produces `QUALITY_NEUTRAL`, `QUALITY_REJECTED` or
  `INCONCLUSIVE_UNSTABLE_CONTROL`. Even `QUALITY_NEUTRAL` is quality evidence
  only: `on_ready` and `qualifies_real_weights` remain false until separate
  speed/ABBA evidence and owner/reviewer approval exist.
- Corpus floors are hard minimums: 32,768 scored tokens, at least 3 documents,
  at least 1,024 scored tokens in each context bucket (`early`: context < 2048,
  `mid`: 2048 <= context < 8192, `late`: context >= 8192), and at least 3
  full-vocabulary logit samples covering each bucket. Plan minimums cannot be
  lowered below these floors.
- Every arm must carry identical `pins` (SDK commit and clean tree, MLX Swift
  commit, model revision/type, weights/config/index/tokenizer hashes, corpus
  hash, test-binary hash, metallib digest). A pin mismatch is refused.
- The legacy arm must be repeated as the control arm in a separate process.
  Any bit difference between legacy and control makes the round inconclusive;
  the harness does not calibrate away host instability.
- Non-finite logits/NLLs, logit-sample hash tampering, a sample whose
  full-vocabulary logits disagree with its recorded argmax/NLL beyond
  `nll_recompute_tolerance`, or missing/extra logit samples are refused/rejected.
  Exact key sets are required for plan, candidate, machine, arm, host, corpus,
  samples and receipt objects: a missing or extra field, unknown key or
  mismatched corpus/arm shape is a hard refusal.
- Receipts are recomputed, never trusted from their digest alone: `verify-receipt`
  requires both `--plan` and `--round`, validates the exact receipt key set and
  complete 14-gate set, checks the canonical digest, and recomputes the round
  from the plan. There is no standalone digest-only `OK` path; a minimal fake
  real receipt, a forged synthetic-as-real receipt, or a receipt with an extra
  field is refused.

## Corpus and round layout

The corpus file (`tokens.json`) is pinned by SHA-256 in the plan:

```json
{
  "schema": "inexact-quality-proof-tokens-v1",
  "synthetic": false,
  "source": {
    "dataset": "owner-selected-real-corpus",
    "revision": "pinned-dataset-revision",
    "split": "train",
    "tokenizer": "qwen4-tokenizer",
    "tokenizer_sha256": "<64 lowercase hex>"
  },
  "documents": [
    {"name": "doc-0", "kind": "prose", "prefix_tokens": 16, "ids": [123, 456, "..."]}
  ]
}
```

`prefix_tokens` is the number of leading template tokens whose own prediction
is not scored (same convention as the existing real-perplexity probes).
Scored positions are token indices `prefix_tokens - 1 ... len(ids) - 2`, each
predicting `ids[index + 1]`. Keep the round directory (tokens, arm JSON with
forced token ids, and sampled logit binaries) local and private; never commit
raw tokens or sampled logits to git. Only the compact receipt (hashes, counts,
metrics and gate decisions) is shareable: it contains no raw token ids,
argmax ids, forced-token ids or logits. Divergence and mismatch records carry
opaque `detail_sha256` digests, bucketed positions, margins and boolean flags
instead; raw ids stay only in the private round directory.

A round directory has this layout:

- `pins.json`: the exact pins object embedded in the plan.
- `tokens.json`: the corpus above.
- `candidate.json`, `legacy.json`, `control.json`: arm observations.
- `logits/<arm>/<doc>-<index>.f32`: little-endian float32 full-vocabulary
  logits at each plan `logit_samples` position, referenced by relative path
  and SHA-256 in the arm JSON.

Each arm observation has exactly `schema: "inexact-quality-proof-arm-v1"`,
`arm`, `synthetic`, `host` (`chip`, `os`), `pins`, `model_type`,
`vocabulary_size`, `logit_dtype`, `flags`, `route_counters`, and `documents`.
Each document carries `name`, `kind`, `prefix_tokens`, `token_count`, compact
column arrays under `columns` (`first_index`, `forced_tokens`, `arg_max_ids`,
`top_two_ids`, `arg_max_value_bits`, `top_two_value_bits`,
`forced_token_value_bits`, `log_sum_exp_bits`, `forced_log_probability_bits`,
`nll_bits`, `top_two_margin_bits`, `nan_counts`, `infinite_counts`), and
`logit_samples` entries with `index`, `context_length`, `forced_token`, `path`,
`sha256`, `vocab_size`, `dtype: "float32-le"`.

## Plan and thresholds

`plan.json` has exactly `schema: "inexact-quality-proof-plan-v1"`, `plan_id`,
`evidence_kind`, `candidate` (`name`, `model_type`, `flags`), `machine` (`chip`,
`lane`, `gpu_lock_owner`), `pins`, `thresholds`, `corpus` minimums, `samples`
minimums and `logit_samples`. Thresholds are explicit and pinned; the harness
does not invent a tolerance:

```json
{
  "thresholds": {
    "max_abs_mean_nll_delta": 0.01,
    "max_abs_bucket_nll_delta": 0.02,
    "max_abs_logit_error": 0.05,
    "near_tie_margin": 0.2,
    "max_argmax_mismatch_rate": 0.001,
    "max_non_near_tie_argmax_mismatches": 0,
    "nll_recompute_tolerance": 0.002
  }
}
```

Those values are a starting policy example for the owner/reviewer to set per
candidate, not a universal quality claim. **No policy ceiling is enforced by
schema validation on finite nonnegative thresholds**: a plan can set a huge
value such as `max_abs_logit_error = 1e9`, and the receipt echoes the thresholds
used so this is transparent rather than hidden. Reviewers and the owner must
inspect the receipt thresholds and reject lax limits; huge thresholds are not
acceptable ON evidence and cannot by themselves justify an ON flip.
`max_abs_mean_nll_delta` and
`max_abs_bucket_nll_delta` bound `candidate - legacy` teacher-forced NLL in
nats/token (both directions; the candidate must not silently improve NLL by
changing the task either). `max_abs_logit_error` bounds the maximum absolute
full-vocabulary difference at sampled positions. A top-1 mismatch is treated
as a near tie only when the legacy top-two margin is at most `near_tie_margin`;
mismatches above it are counted separately against
`max_non_near_tie_argmax_mismatches`. `first_greedy_divergence` is the first
teacher-forced argmax mismatch in corpus order (identical contexts before it,
so it is the first place a free-running greedy decode could diverge); it is
always reported in the receipt as position/bucket/margin/near-tie metadata plus
an opaque `detail_sha256` (never raw token or argmax ids).

## Commands

```sh
# Schema/scope validation
python3 scripts/quality-proof/quality_proof.py validate-plan --plan <plan.json>

# Compute pin object on the lane (write pins.json into the private round dir)
python3 scripts/quality-proof/quality_proof.py pins \
  --repo <clean mlx checkout> --model <owned qwen4 model dir> \
  --tokens <round/tokens.json> --test-binary <MLXLMTests binary> \
  --metallib <path/to/mlx.metallib> --mlx-swift-commit <40-64 hex> \
  --model-revision <model revision> --out <round/pins.json>

# Validate a round and write the deterministic receipt
python3 scripts/quality-proof/quality_proof.py prove \
  --plan <plan.json> --round <round dir> --out <receipt.json>

# Verify receipt schema/digest and freshly recompute from the required plan + round
python3 scripts/quality-proof/quality_proof.py verify-receipt \
  --receipt <receipt.json> --plan <plan.json> --round <round dir>

# Deterministic synthetic self-test (never real evidence)
python3 scripts/quality-proof/quality_proof.py make-synthetic \
  --out <scratch dir> --variant pass --receipt <receipt.json>
python3 -m unittest discover -s scripts/quality-proof/tests -v
```

`prove` exits 0 when all gates pass, 3 when valid evidence is rejected or
inconclusive, and 2 on a fail-closed refusal (bad schema, pin/hash/flag
mismatch). `verify-receipt` requires both `--plan` and `--round` (its argparse
marks both required); it checks the exact receipt key set and full gate set,
verifies `receipt_sha256`, and requires the receipt to equal a fresh `prove_round`
of the supplied plan and round. Receipts have a deterministic `receipt_sha256`
over the canonical body and contain no raw token ids or logits.

## Real M5 lane procedure (UNRUN until T3-HW assigns a lane)

This procedure is for the assigned `T3-HW` M5 lane only; do not run it on a
shared or provider Mac, and check that no `darkbloom`/`omlx` process is running
first. Use one GPU job and one process per arm: `Qwen4ExpEnvironment.snapshot`
fixes flags at launch, so never change flags inside a process.

1. Use the real Qwen4-35B-A3B artifact only (`qwen4_moe` / `qwen4_moe_text`);
   the probe selects the fixture `.moeA3B` mode, which requires
   `Qwen4ExpInexactOptIn.qualified(modelType: text.modelType)`, memory PLE
   residency, and the qualified A3B geometry guards (KV heads 2, head dim 256,
   16/24 attention heads, indexer 4/128/ratio 4, linear key head dim 128,
   linear value head dim multiple of 16, one MTP layer, linear + sparse layer
   types). Flash-Next configs (`qwen4_exp` / `qwen4_exp_text`) are refused.
   Prepare a real-token corpus following the schema above (three or more
   documents, at least 32,768 scored tokens, late-bucket contexts above 8,192,
   and at least one sample position in each bucket). Document lengths must fit
   the probe fixture cap (`DARKBLOOM_QWEN4_QUALITY_PROOF_MAX_LENGTH`, default
   12288, maximum 16384). Set `DARKBLOOM_QWEN4_QUALITY_PROOF_KV_BYTES` if the
   default 4 GiB diagnostic KV grant is not enough for the chosen lengths.
2. Build the test binary with the normal mlx gate prefix (`MLX_ENABLE_TF32=0`,
   `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`, one suite at a time, debug/QoS
   `taskpolicy -b nice -n 19` and `-j 4`). Compute and pin `round/pins.json`.
3. Create `plan.json` with the candidate flag list, intended chip, lane name
   from T3-HW, pins, thresholds, and `logit_samples`. Set
   `candidate.model_type` to the effective text model type that the fixture
   reports (`configuration.textConfig.modelType`, e.g. `qwen4_moe_text` for a
   wrapper config with top-level `qwen4_moe`); `compute_pins` derives
   `pins.model_type` from `text_config.model_type` (defaulting to the
   out-of-scope `qwen4_exp_text` when missing), validates it against the
   registry, and the probe refuses any mismatch with the fixture effective
   type or an unqualified type.
4. Run each arm as its own process with `swift test --filter
   Qwen4InexactQualityProofProbeTests` and the common environment (leave
   `DARKBLOOM_QWEN4_PLE_RESIDENCY` unset or `memory`; the A3B fixture refuses
   SSD residency):
   `MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1
   DARKBLOOM_QWEN4_QUALITY_PROOF_PROBE=1 DARKBLOOM_QWEN4_REAL_MODEL=<dir>
   DARKBLOOM_PREFIX_CACHE=0 DARKBLOOM_PREFIX_CACHE_MEMORY=0
   DARKBLOOM_QWEN_MTP_MAX_DRAFT=5
   DARKBLOOM_QWEN4_QUALITY_PROOF_PLAN=<plan.json>
   DARKBLOOM_QWEN4_QUALITY_PROOF_TOKENS=<round/tokens.json>
   DARKBLOOM_QWEN4_QUALITY_PROOF_PINS=<round/pins.json>
   DARKBLOOM_QWEN4_QUALITY_PROOF_ARM=<candidate|legacy|control>
   DARKBLOOM_QWEN4_QUALITY_PROOF_OUT=<round/<arm>.json>` plus explicit flag
   values for all three registry flags: candidate sets the planned flag(s) to
   `1` and every other registry flag to `0`; legacy and control set all three
   to `0`. Run legacy and control as separate identical processes to prove the
   control arm is bit-exact.
5. Run `prove --plan ... --round ... --out <receipt.json>` and
   `verify-receipt --receipt ... --plan ... --round ...`. Attach the receipt
   and lane logs to the report. Keep the round directory out of git.

The probe writes teacher-forced per-position NLL/argmax/top-two records and
full-vocabulary float32 logit samples, reports host chip and invocation
counters, and refuses synthetic plans/tokens, a host chip mismatch, a plan
model type mismatch, an unqualified model type, or a missing/off-host M5 lane
or missing `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`. It requires explicit values
for all three registry flags. The harness's synthetic tests cover every gate,
receipt-forgery and refusal path offline; the real-model receipt is UNRUN
until a T3-HW lane assignment exists.

## Limitations

- This lane proves quality neutrality only; speed, throughput, cache-hit and
  contention proof stay with the separate ABBA/campaign lanes.
- Sampled logit error covers the positions pinned in `logit_samples`, not
  every position; NLL/perplexity covers every scored corpus position.
- First greedy divergence is derived from teacher-forced argmax comparisons,
  not a separate free-running decode trace.
- Weights are never changed: both arms share one model directory and the same
  pinned weights/config/index/tokenizer hashes, and the harness refuses a pin
  mismatch.
