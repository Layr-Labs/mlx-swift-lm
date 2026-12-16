### Gemma 4 prefill: row-mapped NAX for affine group-32 experts

- The guarded Gemma 4 row-mapped NAX prefill route (`Gemma4RowMappedNAX`) now
  accepts affine 4-bit group-32 (QAT-lattice) expert banks when exact
  `DARKBLOOM_GEMMA4_NAX_GROUP32=1` is set before launch. Gate/up banks use
  `[128, 704, 352]` uint32 weights and `[128, 704, 88]` bf16 scales/biases;
  the down projection uses `[128, 2816, 88]` uint32 weights and
  `[128, 2816, 22]` bf16 scales/biases, and the route keeps a separate
  `gemma4_affine4_row_mapped_staged_group32` Metal kernel. Default stays off:
  unset, `0` or any value other than `1` keeps the parent group-64-only
  behavior unchanged, and `DARKBLOOM_GEMMA4_NAX_ROW_MAP=0` still disables the
  whole route. Compile failure or a non-NAX device (including M3) falls back to
  the stock core path. No numeric drift is expected; no M5 measurements have
  been taken yet. See
  `docs/benchmarks/gemma4-row-mapped-nax-group32-2026-12-16/README.md`.
