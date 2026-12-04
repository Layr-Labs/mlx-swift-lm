### Qwen4-35B-A3B runs on the native Qwen4 kernels

- Routed experts: the expert-indexed QMV serves any expert count, so A3B's
  256-expert bank takes it for decode and MTP verify as Flash-Next's does;
  sorted prefill of 2048 or more assignments takes the expert-tile kernel at
  both checkpoints' shapes; the fused weighted unsort covers top-8 at A3B's
  geometry (`Qwen4ExpExpertGeometry`). Verify windows below 64 assignments
  keep each row's serial bits (`Qwen4ExpExpertParityTests`).
- The one-dispatch hyper-connection projection takes its low rank and width
  from the banks (A3B: 256 rows over K 8192) (`Qwen4ExpHCHybridTests`).
- Native sparse attention serves 16 query heads (GQA 8) as well as 24 (GQA
  12): Steel, strided, parallel-score, compact and scalar kernels
  (`Qwen4ExpSparseGQATests`).
- Flash-Next keeps every kernel name and source text; the tests pin the
  sources by checksum. Kill switches are unchanged.
