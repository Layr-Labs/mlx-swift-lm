### DeepSeek-V4: opt-in NAX prefill indexer scores

- `DARKBLOOM_DEEPSEEK_INDEXER_NAX=1` (or `true`, `yes`, `on`) opts
  DeepSeek-V4 prefill (`L > 1`) into the in-tree M5 tensor-unit kernel for
  pooled index scores (`GLM5NextPrefillIndexScoreKernel`). The kernel sums
  heads in tensor-core order, so scores are tolerance-parity rather than
  bitwise and top-k near ties can change; leave it off until the quality and
  hardware parity checks pass. Unset or off keeps the parent FP32 reference
  score path.
- Tests: `DeepseekV4IndexerNaxGateTests`.
