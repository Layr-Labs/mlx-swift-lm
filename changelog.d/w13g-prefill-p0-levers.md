## W13G P0 prefill branch levers (default OFF)

Adds strict default-OFF opt-ins ported from unmerged Qwen4 prefill branches,
each with a load-time bit-exact check against its parent kernel, parent
fallback on any mismatch/launch failure, and no new code or load-time work when
off:

- GDN prompt stack: `DARKBLOOM_QWEN4_GDN_HALF_OUT_V2`, `_GDN_HALF_OUT_JOIN`,
  `_GDN_PREFILL_FGATES`, `_GDN_PREFILL_SLIDE_V2`.
- Dense 8-bit prompt projections: `DARKBLOOM_QWEN4_PREFILL_DENSE_TALL`,
  `_PREFILL_DENSE_V2`, `_PREFILL_DENSE_GDN_IN_TILES`.
- Attention/MoE fusions: `DARKBLOOM_QWEN4_QSA_FUSED_GATED`,
  `_MOE_COMBINE_VEC8`.
- Prompt MoE panels: `DARKBLOOM_QWEN4_PFMOE_PANELS` (requires
  `DARKBLOOM_QWEN4_PFMOE_AHEAD`; memory-guarded).

All new keys are documented in `docs/qwen4-kill-switches.md` and
`docs/reference/configuration.md`, and forwarded by the provider LaunchAgent.
