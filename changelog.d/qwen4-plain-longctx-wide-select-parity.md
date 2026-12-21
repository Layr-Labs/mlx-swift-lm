### Qwen4 plain long-context stack: production WideSelect wiring and empty-value parity

- `Qwen4ExpWideSelect.productionApplies` now implements the documented stack
  lever: when `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE` is unset, empty/whitespace-only or
  omitted (managed forwarding drops empty, whitespace-only and unreviewed values), the default-OFF
  `DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK` selects the wide batched sparse
  selection for exact `qwen4_moe` / `qwen4_moe_text` on Apple M5 Ultra. A
  reviewed `1` takes the W16-02 gate, recognized off words
  (`0`/`false`/`no`/`off`) disable it explicitly, and every other model, chip
  or stack-off value keeps the parent narrow kernels.
- Empty or whitespace-only child values are treated as unset by the SDK
  (canonical Qwen4 rule) where the LaunchAgent drops empty values (`DARKBLOOM_QWEN4_PLAIN_SINGLE_CB`, and the managed
  `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE`), so foreground and installed service
  select the same single-command-buffer, WideSelect and stack paths. Explicit
  non-empty values keep their precedence in both. Scheduling and selection
  only: same kernels, same bits and same tokens.
