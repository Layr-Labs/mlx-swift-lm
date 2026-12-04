### Opt in to one Gemma 4 q/k/v projection for batched decode

Set `DARKBLOOM_GEMMA4_FUSED_DECODE_QKV=1`, together with
`DARKBLOOM_GEMMA4_FUSED_NORMS=1`, to project an attention layer's queries,
keys and values for 2 to 7 decode rows (2 to 8 in a batch-decode scope) with
one quantized matmul instead of two or three. The fused attention prologue
then reads that matmul's output. MLX computes each output with the kernel and
data of the separate projections, so outputs keep their bits. The switch
applies only on M5 GPUs, to stock affine 4- or 8-bit group-64 projections
whose constants have the activation dtype. Each layer keeps a copy of its
q/k/v weights, built on first use (about 750 MB for Gemma 4 26B's 8-bit
attention). Unset or `0` keeps the separate projections.
