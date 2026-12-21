# Splash provenance and licenses

The QSA row-list Metal kernels in this tree are adapted from Splash 1.9.0 at
commit `5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd`
(https://github.com/incoai/splash). Splash is distributed under the Apache
License 2.0; the full license text is retained in
[splash-Apache-2.0.txt](splash-Apache-2.0.txt).

| Source | Author / license | Adaptation |
|---|---|---|
| `runtime/metal/kernels/common/matmul_lanes.h` | Splash contributors; Apache-2.0 | `MatmulLaneQuads` lane layout and the row sum/max shuffle helpers used by the fused list-union attention kernel. |
| `runtime/metal/kernels/common/sparse_chunk_tile.h` | Splash contributors; Apache-2.0 | Sparse chunk tile structure: M fused rows, entry-list step walking, tensor-unit QK/PV descriptor layout, strided key loading, staged value matrix, `resolve`-style entry history guarding, and output-row write pattern. |
| `runtime/metal/kernels/common/chunk_attention_tile.h` | Splash contributors; Apache-2.0 | Weight reduction across SIMD groups, row sums, online reference/rescale and output-row normalization structure. |
| `runtime/metal/kernels/shared/sparse_attention.metal` | Splash contributors; Apache-2.0 | Block-list history-word masking, SIMD prefix sum and ascending `(block << row_bits) \| row_bits` entry packing used by the per-4-row list builder. |

The adapted code is rewritten for DarkBloom's strided bf16 KV views and
4-row bitmap/list path. No Splash pages, quantization scales, NVFP4 paths,
attention gates, split/reduce kernels or page-table code are included in v1.
Adapted source files identify their Splash origin in their headers
(`Qwen4ExpQSARowLists.swift`, `Qwen4ExpQSARowListAttend.swift`).

Splash's own third-party notices remain applicable to Splash; none of those
third-party components are copied here. Splash numerical, quality and
performance results are not acceptance evidence for this adaptation.
