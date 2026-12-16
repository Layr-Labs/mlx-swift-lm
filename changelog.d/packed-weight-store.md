### Packed quantized weight store (opt-in)

- `DARKBLOOM_PACKED_WEIGHTS=1` (default off; `DARKBLOOM_PACKED_WEIGHTS_PATH`
  overrides the `model.wpack` path) lets `loadWeights` read a model's final
  post-sanitize parameter tensors from a page-aligned read-only `.wpack` pack
  instead of materializing every safetensors tensor. The same bytes, shapes and
  dtypes are installed, so tokens and cache identity are unchanged.
- Packs store hot tensors first and routed-expert banks / row lookup tables
  after them. Page-multiple tensors are wrapped zero-copy over the mapping;
  lazy ranges get `MADV_RANDOM`, the hot region gets one `MADV_WILLNEED` hint.
  Qwen4 (`qwen4_moe*`, `qwen4_exp*`) and Gemma4 (`gemma4*`) are the qualified
  model types; every other type, missing/corrupt/mismatched pack, excluded
  component load or I/O failure falls back to the stock loader.
- Offline conversion and inspection: `PackWeights <model-directory> <output.wpack>`
  and `PackWeights --summary <model.wpack>`.
- `docs/packed-weights.md` records the format, residency plan, code-derived
  Qwen4/Gemma4 inventories, quality/parity gates, M5/BIG-05 qualification plan,
  risks and rollback. Unit tests cover format/validation/residency/eligibility;
  an integration parity test proves packed bytes and forward output match the
  stock loader when the source payload is replaced.
