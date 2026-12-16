### CBv2 fixed-grid prefill fair share (opt-in)

- `DARKBLOOM_CBV2_GRID_PREFILL_FAIR_SHARE` (`1`, `true`, `yes` or `on`; unset
  or any other value off) rotates the step's prompt grid slice on a
  company-invariant fixed prefill grid (`fixedPrefillChunkGrid` with
  `disarmsSoloStripe`, e.g. Qwen4-35B-A3B multirow) whose cell fills the step
  token limit. Live plain-text prompt rows (running mid-prefill rows and waiting
  prompts) are served by fewest slices served, ties by arrival order; a
  multi-cell prompt interleaves whole company-invariant grid cells with its
  peers instead of waiting behind the earliest row's entire prompt. Every row
  keeps its own grid cells, so prompt chunk geometry and per-row arithmetic are
  unchanged. While armed, one prompt row receives prompt work per plan, decode
  rows keep their tokens (including speculation width), and a waiting row claims
  its first cell directly on its turn when a slot and KV headroom are free.
  Multimodal, prefix-reuse, demanded-checkpoint, pending-sample, paused,
  cancelled and preempted rows, and plans with an armed block claim, finishing
  claim or admission hold keep the parent path. Off restores the parent plan
  byte for byte. The first-token deadline projection refuses to forecast under
  the switch, so deadline-constrained submits fail closed (`.deadlineUnreachable`)
  while it is on. Tests: `CBv2GridPrefillFairShareTests`.
