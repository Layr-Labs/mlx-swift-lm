### Gemma 4 decode: fewer launches a layer (opt-in)

All need `DARKBLOOM_GEMMA4_FUSED_NORMS=1`, are off unless set to exactly `1`,
and keep every output bit (`Gemma4FusedNormsTests`).

- `DARKBLOOM_GEMMA4_JOINED_READS`: the attention prologue and the dense MLP's
  GeGLU read their joined projection in place. With several requests its slices
  aren't contiguous, and MLX copied all five of them in every layer. The dense
  projection runs beside the expert routing.
- `DARKBLOOM_GEMMA4_EXPERT_FRONT`: the selected experts' gate and up projections
  and their GeGLU are one launch instead of three (4 bits, up to 63 selected
  experts). The kernel is compared with the separate launches once per geometry
  before its first use; a difference keeps them.
- `DARKBLOOM_GEMMA4_EXPERT_DOWN`: behind that front, the down projection in a
  program a third as long as MLX's `affine_gather_qmv`, checked the same way.

The engine's `[cbv2-ways]` line counts each (`joined-prologue`, `joined-geglu`,
`expert-front`, `expert-down`, by rows).
