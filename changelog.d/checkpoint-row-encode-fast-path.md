### Opt-in vectorized quantized checkpoint row export

- `DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE=1` (or `true`/`yes`/`on`) switches
  the quantized complete-checkpoint row encoder to a vectorized path:
  eight-lane FP16/BF16/FP32 widening, vector group bounds with the parent
  first-zero sign rule, and eight-lane divided, rounded, clamped and packed
  codes. Stored bytes, refusals, manifests, on-disk formats and cache identity
  are unchanged. Default off keeps the parent row-encode call for every row.
  Exact rollback is unsetting the variable; applies to paged and contiguous
  quantized checkpoint export (including SSD saves).
