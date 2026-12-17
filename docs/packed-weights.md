# Packed quantized weight store (`.wpack`)

Last updated: 2026-12-16.

`DARKBLOOM_PACKED_WEIGHTS=1` lets `loadWeights` read a model's final parameter
tensors from a page-aligned read-only pack instead of copying all safetensors
tensors into MLX-owned memory. It is default off: with the switch unset or off
the stock loader runs unchanged. The pack is an inference-time weight source,
not a new numeric format and not KV quantization (`docs/runtime-kv-quantization.md`);
every tensor byte, dtype and shape is the one the stock loader installs, so
there is no arithmetic change, no token divergence and no cache identity change.

Scope gate: only `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_text`,
`gemma4` and `gemma4_text` model directories use a pack; `gemma4_unified` is a
different model type and is not qualified. Every other model type,
excluded-component load (anything other than on-first-use), absent pack, pack
version/page-size mismatch, config/safetensors-header/inventory mismatch, or
pack I/O failure declines the pack and falls back to the stock loader.
Eligibility declines (switch off, unqualified type, excluded components,
non-default component loading, absent pack) do not log. A candidate pack that
fails validation, identity, inventory or I/O logs one line on standard error
and falls back to the stock loader.

## Baseline and target (code-derived)

The stock loader evaluates every selected safetensors tensor into a fresh MLX
buffer (`loadModelCheckpoint`), then model sanitizers fuse tensors by
concatenation (for example Qwen4 `switch_mlp` gate/up) and keep the fused
parameters resident for the life of the model. Routed-expert banks and row
lookup tables are resident even though a decode token reads only its selected
experts and token rows.

Approximate inventories from the model configurations and the quantization
policies in the tree (exact byte totals come from `PackWeights --summary` on the
served checkpoint):

| Model | Hot (every-token) | Lazy (expert banks + lookup) | Lazy share | One decode token's expert bytes |
|---|---|---|---|---|
| Qwen4-35B-A3B | ~2.81 GB | ~21.74 GB | ~88.5% | ~0.68 GB (8/256 experts x 48 layers) |
| Gemma4 26B-A4B | ~1.33 GB | ~13.98 GB | ~91.3% | ~0.80 GB (8/128 experts x 30 layers) |

Qwen4 estimate uses the test A3B geometry (48 layers, hidden 2048, 256 experts
top-8, moe intermediate 512, shared 512, 4-bit g64 experts, 8-bit g64 dense and
embedding, 6-bit g64 head) for SSD-PLE mode (`qwen4_exp*` defaults), where the
PLE n-gram table stays on its own external residency path and is not in the
pack's parameter inventory. A memory-PLE checkpoint (`qwen4_moe*` defaults)
keeps the n-gram shards in `model.parameters()`; the pack then includes them in
its lazy region, so its file grows by the table size. Gemma4 estimate uses 30
layers, hidden 2816, 128 experts top-8, moe intermediate 704, dense
intermediate 2112, 4-bit g64 QAT checkpoint, tied embedding and the 262144 x
7680 per-layer embedding table.

Targets for the `.28` proof lane: exact weight digest and token parity, cold
load and first-token time reduced by eliminating the eager load copy for short
prompts, process footprint reduced from the full model size to hot + touched
lazy pages, and decode/prefill throughput at parity or better after warm-up
because the tensor bytes and kernels are identical. Any throughput regression
or mismatch fails the pack.

## Format

`.wpack` v1 is a single file, by default `model.wpack` in the model directory
(override with `DARKBLOOM_PACKED_WEIGHTS_PATH`):

- `[0..8)` magic `WPACK001`; `[8..12)` little-endian format version 1;
  `[12..20)` little-endian JSON header length.
- UTF-8 JSON header: model type, source metadata, `config.json` digest,
  `postBF16Conversion`, ordered source-shard identities (`name`, `byteCount`,
  SHA-256 of the length prefix plus safetensors JSON header), `weightsDigest`
  (canonical SHA-256 over the sorted tensor manifest: name, dtype, shape, byte
  count and per-tensor payload digest), and tensor entries (`name`, safetensors
  dtype, shape, page-aligned offset relative to the data region, byte count,
  residency, `payloadDigest` = SHA-256 of the exact payload bytes).
  `payloadDigest` and `weightsDigest` are optional in the decoder so `.wpack` v1
  packs written before checksums existed still load; the writer always emits
  them and `PackWeights --verify` requires them.
- The writer computes each `payloadDigest` while streaming the payload to disk
  and backfills the final header in place at the same encoded length (every
  digest is fixed-width lowercase hex), so conversion is single-pass and the
  stored digests cover the exact bytes written. Inter-tensor zero padding is
  not hashed.
- Zero padding to the 16 KiB pack page size, then tensor payloads at
  page-aligned relative offsets, each payload padded to the next page.

The writer orders hot tensors first and lazy tensors after them, each group in
name order. The hot region is contiguous so the loader can issue one read-ahead
hint without touching page tables.

Residency plan (`PackedWeightLayoutPlanner`, model-specific):

- Lazy: stacked routed-expert banks (`shape.count == 3`, leading expert axis,
  under `.switch_mlp.`, `.switch_glu.` or `.experts.`, leaf `weight`/`scales`/
  `biases`), Gemma4's per-layer input embedding table (`embed_tokens_per_layer`)
  and Qwen4 n-gram PLE lookup shards (`ngram_embedding`).
- Hot: everything else, including routers, shared experts, dense MLP,
  attention/GDN projections, norms, `lm_head` and `embed_tokens` (it is tied to
  the head on some checkpoints and then read in full every token).

## Loader mapping

`PackedWeightLoader` opens the pack once (`O_RDONLY`; header read, mapping and
copied tensor reads use that validated descriptor), validates the header and
file bounds, compares the pack's model type, config digest and source-shard
identities with the directory, checks the selected tensor inventory against the
model's parameter keys, and maps the file `PROT_READ | MAP_SHARED`. The
identity compares shard headers/sizes and `config.json`, not source payload
bytes (see Risks). It then builds the `ModelCheckpoint` directly from the mapped
pages:

- Tensors whose byte count is a multiple of the pack page size keep a
  zero-copy `MLXArray` over the mapping (`MLXArray(rawPointer:...)`), which
  MLX's Metal allocator wraps with a no-copy buffer. This is the path for
  large matrices, expert banks and page-multiple tables; their payloads do not
  duplicate into per-model buffers and their clean file-backed pages are not
  charged to the process footprint.
- Other tensors (small norms, scales/biases not page-multiple) are copied into
  MLX-owned arrays as before. The mapping is shared and released after the last
  wrapped array is freed.
- `madvise(MADV_RANDOM)` is applied to lazy ranges, and one
  `madvise(MADV_WILLNEED)` hint to the contiguous hot region. These are hints
  only; no page-table warm-up or self-check runs.
- Before mapping, the loader declines a pack written after bf16 conversion
  unless `DARKBLOOM_BF16_WEIGHTS` is unset or exactly `1` (the stock
  conversion's only enabling values), declines a pack with no resident n-gram
  shards when the constructed model needs them (a memory-PLE Qwen4 loading an
  SSD-PLE pack), and declines a pack whose selected tensors miss a model
  parameter key or add an unexpected key (a quantization companion
  `<path>.scales`/`<path>.biases` is accepted only beside a model `<path>.weight`).
  A pack written without bf16 conversion still goes through the stock
  conversion step when that step is enabled at load.
- Sanitization, quantization wiring and strict parameter update are the stock
  `loadWeights` steps. The pack stores post-sanitize, post-dtype-conversion
  module parameters (fused gate/up banks, renamed modules, bf16 scales), so
  sanitizers see the final names and do not concatenate or recast large tensors.
  For the default bf16-converted pack the saved bytes are already bf16, so the
  fp16-to-bf16 conversion step is a no-op; a pack written with
  `DARKBLOOM_BF16_WEIGHTS=0` still passes through that step when it is enabled
  at load.

## Conversion and use

```
swift build --product PackWeights
.build/debug/PackWeights <model-directory> <model.wpack>
.build/debug/PackWeights --summary <model.wpack>
.build/debug/PackWeights --verify <model.wpack>
.build/debug/PackWeights --digest <model.wpack>
DARKBLOOM_PACKED_WEIGHTS=0 .build/debug/PackWeights --checksum <model-directory>
DARKBLOOM_PACKED_WEIGHTS=1 .build/debug/PackWeights --checksum <model-directory>
DARKBLOOM_PACKED_WEIGHTS=1 <serving process>
```

## Checksum and parity proof (W2-18)

- Conversion prints the pack's `weights_digest`; `--verify` opens the pack
  read-only (`PackedWeightFile`/`PackedWeightVerifier`), streams every tensor
  payload through SHA-256 with `pread` in bounded chunks without mapping or
  loading the tensor into memory, compares each payload digest with the header,
  recomputes the canonical manifest digest and exits non-zero on any mismatch.
  `--digest` prints the stored canonical digest; `--summary` reports
  `checksums=present|missing`.
- `--checksum <model-directory>` loads the model through the standard
  `loadModelContainer`/`loadWeights` path, honors `DARKBLOOM_PACKED_WEIGHTS`, and
  prints the byte-exact canonical SHA-256 digest over the loaded model's final
  parameters (sorted name, dtype, shape, raw payload bytes; same canonical
  manifest as the pack header). Run it with the switch off and on against the
  same checkpoint and pack: identical `weights_digest`, tensor count and payload
  bytes prove the pack installed byte-identical parameters. This replaces the
  floating-point tensor-sum `BenchLoad --checksum` as the parity oracle.
- Neither conversion nor verification writes the checkpoint or pack; the
  parity integration test asserts shard bytes and pack bytes are unchanged after
  conversion/verification and that a one-byte payload tamper fails verification.

The converter loads the model with the stock loader (`DARKBLOOM_PACKED_WEIGHTS`
must be unset), serializes `model.parameters().flattened()` in sorted order and
records the source header identities, the config digest and whether bf16
conversion was enabled. Convert through the same model factory/wrapper,
`config.json`, weight selection and PLE residency mode that will serve the
pack: the pack stores that model instance's final module keys (for example
`Gemma4Model` has `language_model.model.*`, while a bare `gemma4_text` model
has `model.*`). Run conversion on the same checkpoint directory that will serve
the pack; changing any shard header, size or `config.json` declines the pack.
The pack contains only the model tensors, so the checkpoint directory (config,
tokenizer, PLE shard files) must stay in place.

The separate `PackWeights` executable is not part of `mlx-server`; tests and
serving do not require it.

## Evidence (device-only, this branch)

- Unit tests (`Tests/MLXLMTests/Unit/Common/PackedWeightStoreTests.swift`,
  Swift logic only): format round-trip, hot-before-lazy ordering, page
  alignment, validation/identity rejection including missing config digest or
  empty shard inventory, model-inventory guard (missing keys, unexpected keys,
  quantization companions), bf16 conversion gate, single-descriptor reads and
  mapping after path removal, residency plan for Qwen4 and Gemma4,
  eligibility/fallback matrix and switch parsing. Checksum cases pin payload
  SHA-256 and the canonical weights digest against independent known-answer
  vectors, verify chunked streaming reads, detect payload/header tampering and
  malformed digests, require checksums on legacy packs while still loading them,
  ignore padding bytes, and prove writer failures leave no partial pack.
- Integration parity test
  (`Tests/MLXLMTests/Integration/PackedWeights/PackedWeightParityTests.swift`):
  loads a tiny model with the stock loader, converts it to a pack, zeroes the
  safetensors payload while keeping its header and size (so source identity
  still matches), and asserts the packed load reproduces every parameter byte
  and the forward output bit for bit while the stock load sees the zeroed
  payload. It also checks bf16-gate and resident-PLE declines, a corrupt pack
  and an incomplete pack inventory decline to the stock loader. It compares the
  converter header checksum with the byte-exact digest of the baseline and
  packed-loaded model parameters, and verifies a tampered pack copy fails. This
  test needs MLX arrays and the Metal library; run it on the M3/M5 lane.
- Standalone host harness (scratch, not committed): 144 MiB synthetic pack
  (16 MiB hot, 128 MiB lazy). Format checks pass; open + map 0.3-1.4 ms;
  touching the hot tensor and then one lazy tensor faulted 1024 pages per
  16 MiB tensor (4 KiB harness stride) on demand, while `phys_footprint` grew
  only 16-32 KiB for the hot tensor and 0-16 KiB for the lazy one on this warm
  page cache; the stock copy path added about 151 MB (144 MiB) of owned memory
  and took 16.4-19.4 ms warm. This is a warm-page-cache synthetic host
  measurement, not M5/GPU or production evidence.

## Quality gate and M5/BIG-05 qualification plan (unrun)

The pack changes no arithmetic when bytes match; the gate proves the bytes and
the load path:

1. Convert on the M5 lane for both pinned checkpoints through the same factory
   the provider uses; record `PackWeights --summary` (tensor count, hot/lazy
   bytes, header/page overhead, zero-copy vs copied tensors) and the
   converter's source identities.
2. Weight parity: `PackWeights --verify <model.wpack>` (offline, read-only
   checksum of every payload and the canonical manifest), then
   `PackWeights --checksum <dir>` twice on the same host and checkpoint, with
   `DARKBLOOM_PACKED_WEIGHTS=0` and `=1`; the byte-exact `weights_digest`,
   tensor counts and payload bytes must be identical and equal the header
   `weights_digest`. Compare `model.parameters()` raw bytes key by key
   (including dtypes/shapes) in a test run with the source payload mutated to
   prove the pack path actually ran.
3. Token parity: use SW-42's `scripts/qualify-pin-abba.py` / provider parity
   gate (greedy and sampled fixed seeds, B=1-4, plain and MTP, delayed
   arrivals, restored prefixes) with the pack arm pinned; every token hash and
   prompt digest must match the stock arm. Record metallib, binary and weight
   hashes as SW-42 requires.
4. Memory: measure `phys_footprint`, MLX active/peak memory, wired memory and
   system free/compressed memory after load and after a 2k-token decode and a
   long prefill; record expert-bank touched-page counts. Expected: footprint
   drops from full model to hot + touched lazy pages; no pressure eviction
   churn during decode.
5. Speed: ABBA same-host same-weights at 4K-200K prompts, B=1-2, plain and
   MTP, at least two runs per cell: cold open->first token, prefill and decode
   tok/s. Gate: parity or better within noise; any decode regression fails.
6. Fallback/rollback: with `DARKBLOOM_PACKED_WEIGHTS` unset, and with the pack
   removed or truncated, the stock loader loads and produces the stock digest.
   Run a provider canary on one Mac with the switch on and one reviewed model;
   rollback is `DARKBLOOM_PACKED_WEIGHTS=0` plus removing `model.wpack`.

## Risks, limits and rollback

- Default off and exact stock fallback. With the switch off no pack file is
  opened, stat'd or hashed; only the environment lookup runs.
- Mapping is read-only (`PROT_READ`). Inference reads parameters only; training
  or LoRA updates that mutate loaded weights in place are not supported by a
  packed model. A write would fault, so packed loading is for inference.
- Source identity hashes safetensors headers, sizes and `config.json`, not the
  tensor payloads (same trust model as the stock loader, which does not hash
  payloads either). A checkpoint whose bytes change without changing headers or
  size is not detected, and a foreign or stale pack with the same config and
  shard headers/sizes can pass identity and serve its own bytes. The pack
  header now records per-tensor `payloadDigest` and `weightsDigest`, but the
  loader deliberately does not verify payload checksums at load time (that
  would read the whole pack and defeat lazy zero-copy mapping). Verify the pack
  offline with `PackWeights --verify` on the exact served pack and run the
  `PackWeights --checksum` stock-vs-pack weight-digest gate before serving.
  Legacy packs without checksum fields still load under the switch but fail
  `--verify` with a missing-checksum error.
- Pack identity does not encode the model wrapper class or the environment
  quantization override table; the pack stores the final parameter keys and
  dtypes of the model that converted it. Converting and serving through the
  same factory entry and config, and running the weight-digest gate, is
  required. The loader declines mismatches it can see (model type, config,
  shard headers/sizes, bf16 setting, missing Qwen4 PLE shards, missing or
  unexpected parameter inventory) and falls back before mapping. A mismatch
  that still surfaces later in sanitization, shape/dtype checks or strict
  parameter update is not retried on the stock loader, so the weight-digest
  gate remains mandatory.
- Model sanitizers run on the pack's final, already-sanitized keys. For the six
  qualified types their re-keying/fusion rules are idempotent on final module
  names (Qwen4 wrapper preserves `language_model.model.*`, its fusion helper
  reports already-fused `.switch_mlp.gate_up_proj` tensors as fused, and Gemma4
  sanitizers recognize `language_model.model.*` and `.experts.switch_glu.*`),
  but only the synthetic parity test exercises this path here; the M5 gate
  must run the real Qwen4 and Gemma4 sanitizers against a pack.
- Clean file-backed pages are evictable; if the system evicts touched expert
  pages, the next access faults them back from storage. Residency accounting
  and admission should include mapped pages (ARCH-03 owner) rather than treating
  a low process footprint as free RAM. Page-fault latency for cold long
  prefills is why the M5 gate measures prefill as well as decode.
- `MADV_WILLNEED` on the hot region can start I/O; it is a hint. If a
  checkpoint's hot region is larger than expected, the hint warms pages the
  kernel already caches or reads in parallel.
- Page alignment adds up to one page per tensor of file slack (reported as
  `overhead_bytes`), and tensors whose byte count is not a page multiple are
  copied at load instead of wrapped.
- `model.wpack` file I/O and mapping failures decline to stock; if a model
  directory contains a stale pack for an updated checkpoint, identity checks
  decline it. The pack file must be installed atomically (the writer uses a
  temp file and rename) and must not be truncated in place while mapped: the
  single descriptor keeps validation, mapping and copies on one inode, so a
  concurrent path replace does not change the validated inode, but an in-place
  truncate can still fault a mapped page.
- Provider forwarding: the SDK switch is an environment variable. A provider
  service must forward it through its LaunchAgent allowlist at a reviewed value
  before production use; that wiring is a separate provider-repo change.
