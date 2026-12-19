### Qwen4Exp and DiffusionGemma kernels clear threadgroup scratch before they return

- The Qwen4Exp Metal kernels with threadgroup arrays (sparse QSA attention and
  its decode, split and batched variants, the indexer and selector scores and
  top-k, the decode selector's wide score and two-stage top-k, the fused
  router, the RMSNorm, index-query and QSA QK kernels, the GDN decode step and
  blocked/pipelined prefill, the hyper-connection norm, split, fold and wide
  kernels, the affine QMM, K-split QMV, MoE front and parallel tail, and the
  gather QMM builder and tiles) and the DiffusionGemma soft-embedding kernel
  now zero every threadgroup array once after its last use with the shared
  `threadgroup_clear` helper, so request data does not stay in threadgroup
  memory after the threadgroup exits.
- Each array is `alignas(16)`. Code after a return that only some threads took
  now sits in a guarded block, so every thread reaches the clear and every
  barrier stays uniform. A return remains only where the whole threadgroup
  leaves before it touches threadgroup memory.
- Kernels derived from these sources by exact text substitution keep their
  anchors. Outputs are unchanged.
