### Opt-in wide-window REG_FAST expert GEMMs for Qwen4 MoE prompt stripes

- Add the default-off switch `DARKBLOOM_QWEN4_PFMOE_REG_FAST_WIDE` parsed with
  `Qwen4ExpWave6Gates.optIn` (key absent or any off/unknown value keeps the
  parent schedule byte for byte). With an on word (`1`, `true`, `on`, `yes`,
  `force`, `auto`, `race`) and `DARKBLOOM_QWEN4_PFMOE` not off, Qwen4 A3B
  prompt windows of 769...8192 tokens on tensor units select the small
  schedule family (bm64/bk128), so the existing load-checked REG_FAST
  register kernels serve 4,096-token stripes and their 32-row tile
  descriptors. A 4,096-token route is added to the load-time bit check only
  when the switch is on; any mismatch disables REG_FAST and keeps the checked
  fallback. Prefill only; decode, MTP and other models/chips are unchanged.
  Forwarded through the LaunchAgent passthrough list; provider docs and
  forwarding test included.
