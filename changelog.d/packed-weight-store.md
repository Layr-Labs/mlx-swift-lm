### Packed quantized weight store (opt-in)

- `DARKBLOOM_PACKED_WEIGHTS=1` (default off; `DARKBLOOM_PACKED_WEIGHTS_PATH`
  overrides the `model.wpack` path) lets `loadWeights` read a model's final
  post-sanitize parameter tensors from a page-aligned read-only `.wpack` pack
  instead of materializing every safetensors tensor. The same bytes, shapes and
  dtypes are installed, so tokens and cache identity are unchanged.
- Packs store hot tensors first and routed-expert banks / row lookup tables
  after them. Page-multiple tensors are wrapped zero-copy over the mapping;
  lazy ranges get `MADV_RANDOM`, the hot region gets one `MADV_WILLNEED` hint.
  Qualified model types are exactly `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`,
  `qwen4_exp_text`, `gemma4` and `gemma4_text` (`gemma4_unified` is excluded).
  Missing/corrupt/mismatched/out-of-inventory packs, a post-bf16 pack loaded
  without `DARKBLOOM_BF16_WEIGHTS` unset or `1`, excluded component loads and
  I/O failures fall back to the stock loader before mapping; eligibility
  declines are silent. Pack identity compares `config.json` and safetensors
  headers/sizes, not payload bytes, so a same-layout foreign pack is not
  distinguishable and the weight-digest gate is required. A failure that still
  surfaces later in sanitization or strict parameter update is not retried on
  the stock loader.
- Offline conversion and inspection: `PackWeights <model-directory> <output.wpack>`
  and `PackWeights --summary <model.wpack>`.
- Payload checksums and parity probe: the converter hashes each tensor payload
  while streaming it (`payloadDigest`) and stores a canonical manifest SHA-256
  (`weightsDigest`) in the header, backfilling the fixed-width JSON header in
  place on the same single pass. `PackWeights --verify <model.wpack>` re-hashes
  every payload read-only in bounded chunks and recomputes the manifest digest;
  `PackWeights --digest <model.wpack>` prints it; `PackWeights --checksum
  <model-directory>` prints the byte-exact SHA-256 digest of the loaded model's
  final parameters through the standard loader, so stock and packed runs must
  match. Legacy packs without checksums still load; `--verify` requires them.
- `docs/packed-weights.md` records the format, residency plan, code-derived
  Qwen4/Gemma4 inventories, quality/parity gates, M5/BIG-05 qualification plan,
  risks and rollback. Unit tests cover format/validation/residency/eligibility;
  an integration parity test proves packed bytes and forward output match the
  stock loader when the source payload is replaced.
