# M5 Max 128 GiB Receipts (Pending)

This directory holds raw JSONL logs captured by `Inkling2ParityBench` on bare-metal **Apple M5 Max (128 GiB)** comparing `origin/main` against the merged PR 1–5 Inkling 2 Mini stack before PR 5 moves out of Draft:

- `parity-pr5-m5max.log` — `parity-suite` (greedy `adaptive` & `fixed7`, sampled `t=0.6`/`t=1.0`, bit-exact `logprobs`, prefix-cache `cold`/`warm-same`/`warm-branch`, long-context `1152`/`2304`/`4352`, vision-mixed `Inkling2VLM`).
- `killswitch-sibling1.log`, `killswitch-ptok64.log`, `killswitch-l0on.log`, `killswitch-prewarm1.log` — `diag-parity` opt-in & kill-switch matrix (aligning with PR 1–5 default-OFF switches).
- `single-main-m5max.log` vs `single-pr5-m5max.log` — thermally-controlled `bench-single`.
- `concurrency-main-m5max.log` vs `concurrency-pr5-m5max.log` — thermally-controlled `c=1,2,4,8` `concurrency-suite`.
