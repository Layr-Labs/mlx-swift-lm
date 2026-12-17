### Gemma 4 MTP drafter's dense norm chains run fused

- Opt in with exact `DARKBLOOM_GEMMA4_MTP_DRAFTER_FUSED=1` (unset, `0` or any
  other value keeps the parent path): the Gemma 4 MTP assistant drafter's dense
  shared-KV layers run their norm chains through the existing
  `Gemma4FusedNorms` `attentionTail` and `feedforwardTail(next)` kernels
  (`Gemma4MTPDrafterFused`). The last layer folds `model.norm` into its tail, as
  the target trunk already does. One draft step drops from 29 to 8 norm-chain
  launches (21 fewer: post-attention norm, residual add, pre-feed-forward norm,
  post-feed-forward norm, residual add, layer scalar and next-layer input norm,
  plus the final norm) while attention, the MLP and shared KV stay unchanged.
- Outputs keep the parent's bits: the kernels are the ones `Gemma4FusedNorms`
  already checked against the unfused ops, and the switch reuses that path's
  per-(width, dtype) byte-readiness check on GPU family 17 (M5) where
  `RMSNormMeanForm.measured` is available. Layers must be dense, non-training,
  shared-KV, in decode/verify-shaped rows (at most 16 tokens) with plain
  RMSNorm weights and layer scalars in the activation dtype; any guard or
  readiness failure keeps the unchanged parent loop. With the switch off, no
  new check or warm-up runs. `Gemma4MTPDrafterFusedTests` covers the switch,
  guards, CPU fallback and exact bits; the synthetic
  `scripts/gemma4_mtp_drafter_fused_lab.py` matches the parent on all 9
  dtype/batch cases. M5/real-model timing remains unrun.
