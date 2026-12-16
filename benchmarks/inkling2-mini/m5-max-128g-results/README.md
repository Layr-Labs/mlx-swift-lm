# M5 Max 128 GiB Receipts (Pending — PR #611 Remains in Draft)

Validation so far is **M4 Max only** (synthetic unit/GPU prewarm tests and model-free harness `--self-test` / `describe`). **PR #611 stays in Draft** until real-weights JSONL logs from bare-metal **Apple M5 Max (128 GiB)** comparing `origin/main` against the merged PR 1–5 Inkling 2 Mini stack are captured and attached here:

- `parity-pr5-m5max.log` — `parity-suite` (greedy `adaptive` & `fixed7`, sampled `t=0.6`/`t=1.0`, bit-exact `logprobs`, prefix-cache `cold`/`warm-same`/`warm-branch`, long-context `1152`/`2304`/`4352`, vision-mixed `Inkling2VLM`).
- `killswitch-sibling1.log`, `killswitch-ptok64.log`, `killswitch-l0on.log`, `killswitch-prewarm1.log` — `diag-parity` opt-in & kill-switch matrix (aligning with PR 1–5 default-OFF switches).
- `single-main-m5max.log` vs `single-pr5-m5max.log` — thermally-controlled `bench-single`.
- `concurrency-main-m5max.log` vs `concurrency-pr5-m5max.log` — thermally-controlled `c=1,2,4,8` `concurrency-suite` with per-request DSpark-vs-target token parity and active-speculation assertions.

**M5 Ultra status:** Bare-metal **M5 Ultra `c=1/2/4/8` has not been tested yet** and remains a separate pre-promotion rollout gate.
