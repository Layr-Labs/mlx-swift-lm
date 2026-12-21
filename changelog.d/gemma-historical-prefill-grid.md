### Gemma historical text checkpoints preserve the cold prefill partition

Set `DARKBLOOM_GEMMA_HISTORICAL_RESTORE=0` to require fixed-grid eligibility again. Inactive stores remain detached.

- Width-one, target-only Gemma 4 26B-A4B text serving with native paged KV saves and restores complete prefill boundaries on a fixed text grid. Configurations with an optional larger solo stripe decline `completePrefixCache` instead of binding an inactive cache tier. Concurrent, MTP, and lossy-checkpoint serving restores ordinary historical prefix checkpoints (reversing the `0.10.27` regression that suppressed Gemma 4 donations under default serving). A fixed-grid reader also recomputes when an archive lacks matching geometry.
