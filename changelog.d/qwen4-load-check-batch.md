### Faster Qwen4 load checks

- The plane head's load-time bit checks wait for the GPU once per 16 probes instead of after each one. Every probe and comparison is kept. `DARKBLOOM_QWEN4_CHECK_BATCH=1` waits after each probe.
