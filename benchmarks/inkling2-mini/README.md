# Inkling 2 Mini parity and concurrency

`Inkling2ParityBench` is a standalone executable; no serving target depends on it. Build with `swift build -c release --product Inkling2ParityBench`. Run `--self-test` and `describe` without a model first. Set `INKLING2_MODEL_DIR` to a local NVFP4 checkpoint including the inline drafter, tokenizer and processor configuration. Record the checkpoint, executable and Metal hashes.

```sh
.build/release/Inkling2ParityBench parity-suite
SWEEP_KIND=both CONCURRENCY_LEVELS=1,2,4,8 .build/release/Inkling2ParityBench concurrency-suite
DARKBLOOM_INKLING2_SIBLING_VERIFY=0 .build/release/Inkling2ParityBench diag-parity
DARKBLOOM_INKLING2_PAGED8=0 .build/release/Inkling2ParityBench diag-parity
DARKBLOOM_CBV2_PAGED_PTOK_TARGET=64 .build/release/Inkling2ParityBench diag-parity
DARKBLOOM_TTFT_SHAPE_WARMUP=0 .build/release/Inkling2ParityBench bench-single
DARKBLOOM_PREWARM_PROMPT_ROWS=64,512,2048 .build/release/Inkling2ParityBench bench-single
```

Require successful exit plus exact per-request tokens and active speculation for each paired concurrency level. Single-arm sweeps cannot establish parity. Keep vision enabled. Compare matched code and math prompts using the same decode timing formula. Capture the `drafter_load` elapsed time and memory separately from TTFT. Compare a separate signed control to catch shared target drift.

DSpark prewarm defaults on; either `DARKBLOOM_PREWARM_ALL=0` or `DARKBLOOM_TTFT_SHAPE_WARMUP=0` disables the extension. Prompt buckets are empty by default. At most four unique positive buckets up to 2048 rows are accepted. The feature input and output together are limited to 48 MiB per bucket. This is a payload limit, not a process peak guarantee. No global cache trim is issued by these hooks.

The donor's M5 Max logs cover an earlier configuration. M5 Ultra c=1/2/4/8 and the integrated default settings require new receipts.
