### Add opt-in shared copy-on-write radix prefix cache

- `PagedKVBackend` accepts `sharedRadixPrefixCache` (default off, mutually
  exclusive with `residentPrefixCache`). Shared nodes own one page reference and
  reservation charge per canonical chunk, adopters reserve only the private
  suffix, and eviction is leaf-first LRU over unpinned leaves.
- Canonical chunk identity binds a geometry digest (page/chunk size, every
  layer's attention/storage key, dtype/window/quantization), the prompt
  contract, model scope and owner salt through a disjoint block-hash domain.
  Nil geometry keeps historical hashes byte-identical.
- Adds zero-copy live fork (`forkSharedRadixPrefix`), checkpoint-prefix
  publication (`publishSharedRadixPrefix`) and bounded capacity relief through
  the existing `CBv2PagedPrefixSharingBackend` engine seam. Fork is limited to
  unquantized causal full-attention native layouts; other layouts fail closed
  to ordinary materialization. No engine-loop, kernel or model changes.
- With the cache off, the parent block index and pool paths are unchanged. SDK
  tests, harness/mutation evidence and the `.28` canary/qualification plan are
  documented in `docs/shared-kv-radix-prefix-cache.md`.
