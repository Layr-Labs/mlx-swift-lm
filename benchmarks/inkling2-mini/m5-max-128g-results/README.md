# M5 Max 128 GiB Receipts (Pending — PR #611 Remains in Draft)

Validation so far is **M4 Max only** (synthetic unit/GPU prewarm tests and model-free harness `--self-test` / `describe`). **PR #611 stays in Draft** until real-weights JSONL logs from bare-metal **Apple M5 Max (128 GiB)** are captured and attached here:

- `parity-pr5-m5max.log` — `parity-suite` (greedy `adaptive` & `fixed7`, sampled `t=0.6`/`t=1.0`, bit-exact `logprobs`, prefix-cache `cold`/`warm-same`/`warm-branch`, long-context `1152`/`2304`/`4352`, vision-mixed `Inkling2VLM`).
- `killswitch-sibling1.log`, `killswitch-ptok64.log`, `killswitch-l0on.log`, `killswitch-prewarm1.log`, `killswitch-prewarm-killed.log` (`DARKBLOOM_PREWARM_ALL=1 DARKBLOOM_TTFT_SHAPE_WARMUP=0`) — `diag-parity` opt-in & kill-switch matrix (aligning with PR 1–5 default-OFF switches).
- `single-baseline-m5max.log` vs `single-pr5-m5max.log` — thermally-controlled `bench-single` (because `Inkling2ParityBench` is introduced in PR #611, baseline logs are captured either with PR 1–5 switches at default-OFF on the PR #611 build or by running the standalone `Inkling2ParityBench.swift` driver temporarily overlaid onto `origin/main`; each log's `BENCH_LABEL` records the exact git SHA and env flags).
- `concurrency-baseline-m5max.log` vs `concurrency-pr5-m5max.log` — thermally-controlled `c=1,2,4,8` `concurrency-suite` (`SWEEP_KIND=both`) with per-request DSpark-vs-target token parity (`token_parity_checked: true`) and active-speculation assertions.

**M5 Ultra status:** Bare-metal **M5 Ultra `c=1/2/4/8` has not been tested yet** and remains a separate pre-promotion rollout gate.
