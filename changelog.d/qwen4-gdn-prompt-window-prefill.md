### Qwen4: opt-in one-launch GDN short prompt window (default off)

- Add `DARKBLOOM_QWEN4_GDN_PREFILL_WINDOW=1` (exact `1`, default off) in the SDK.
  One-request Qwen4 (`qwen4L2`) Gated DeltaNet prompt windows of 2...16 rows
  run one launch (`Qwen4ExpGDNWindowPrefill`) instead of the composed conv,
  L2 q/k, gates, stock recurrence and gated-norm chain. The launch writes only
  the final conv and recurrent states, with the same output and state bits by
  static reconstruction (GPU parity run pending).
  Unset or any value other than `1` keeps the parent chain unchanged.
  Docs: `docs/qwen4/gdn-prompt-window-prefill.md`, `docs/qwen4-kill-switches.md`.
