### NAX-gated kernels clear threadgroup scratch before they return

- The expert tile scan (`MiMoV26NAXMetalSources.scanSource`, shared by MiMo,
  ModelOpt NVFP4 and Qwen4 sparse MoE prefill), the ModelOpt NVFP4 and GLM
  MoE prefill routes, the GLM KDA and sparse attention prefill kernels, the
  Nemotron Super chunked SSD scan, the Qwen4 HC prefill, QSA indexer and QSA
  attention NAX kernels, and the Inkling 2 MoE prefill (plans, dequantization
  check, combine and post-MLP combine, scale histogram), prefill GEMM and
  certified router kernels zero their threadgroup arrays after the last use,
  with the shared `threadgroup_clear` helper, so request data does not stay in
  threadgroup memory after the threadgroup exits. The plans also zero their
  tile counts, and the certified router its running total.
- These kernels run only where Neural Accelerators are available. Their
  outputs are unchanged.
