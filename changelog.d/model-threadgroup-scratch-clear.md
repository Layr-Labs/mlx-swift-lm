### MiMo, DeepseekV4, TurboQuant, ParoQuant and weight-only NVFP4 kernels clear threadgroup scratch

- The MiMo decode norms, router, decode-rows merge and split-key attention,
  the DeepseekV4 hyper-connection collapse, the TurboQuant encode, pack and
  flash-attention rotation kernels, the ParoQuant pairwise rotation and the
  ModelOpt weight-only NVFP4 matrix kernel zero their threadgroup arrays
  after the last use, with the shared `threadgroup_clear` helper, so request
  data does not stay in threadgroup memory after the threadgroup exits.
- The TurboQuant single-pass flash kernel declares its array only when the
  `ApplyRotation` template constant is set, and clears it in that branch.
  Outputs are unchanged.
