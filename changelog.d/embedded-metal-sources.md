### Compile the runtime Metal sources into the binary

- The paged-attention kernels and the native Qwen4 kernel preambles that
  `MLXFast.metalKernel` compiles at run time now come from sources built into
  the binary (`EmbeddedMetalSources.swift`, generated from the `.metal` files by
  `scripts/embed-metal-sources.py`). No process reads a kernel source from a
  file, and the lookup that searched the app's resources, the executable's
  directory, other bundles and development build directories is gone.
- `EmbeddedMetalSourceDigests.pagedAttentionSHA256` gives the SHA-256 of the
  paged-attention source a binary compiles, so a launcher can name it.
- `Qwen4ExpMetalHeaders.quantizedHelpers` is the one cut of the quantized
  preamble that native Qwen4 kernels compile (it was repeated in three
  kernels). A test checks that this preamble declares no threadgroup arrays.
- The `.metal` files still ship as package resources, unchanged, for release
  checks; nothing compiles them from there.
