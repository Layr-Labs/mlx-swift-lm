### Inkling 2 Mini prewarm and verification

Eligible DSpark loads warm additional kernel shapes by default. Set `DARKBLOOM_TTFT_SHAPE_WARMUP=0` or `DARKBLOOM_PREWARM_ALL=0` to disable them. `DARKBLOOM_PREWARM_PROMPT_ROWS` accepts up to four distinct buckets of 1–2048 rows. The standalone `Inkling2ParityBench` checks per-request target and DSpark outputs across concurrency levels.
