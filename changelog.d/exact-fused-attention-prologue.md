### Gemma 4 paged attention and MoE decode kernels

The fused-norm opt-in also enables the paged attention prologue, expert
routing, GeGLU product and the weighted sum for up to eight selected experts.
Set any of `DARKBLOOM_GEMMA4_FUSED_ATTENTION_PROLOGUE`,
`DARKBLOOM_GEMMA4_FUSED_ROUTING`, `DARKBLOOM_EXACT_GEGLU`, or
`DARKBLOOM_GEMMA4_FUSED_EXPERT_SUM` to `0` to disable that component.
RoPE and softmax measure the installed MLX rounding form. The GeGLU check
compares all bf16/f16 gate bit patterns before enabling its kernel.
