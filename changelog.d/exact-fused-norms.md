### Opt in to Gemma 4 decode norm fusion on M5

Set `DARKBLOOM_GEMMA4_FUSED_NORMS=1` to run the post-attention norm,
residual add and the three feed-forward input norms together, then the
branch post-norms, residual and next layer's input norm together. The
runtime measures how the installed MLX rounds its RMSNorm mean and checks
the norm tails against the unfused ops before using them. Unset or `0`
keeps the reference path. See the independent component switches in
`exact-fused-attention-prologue.md`.
