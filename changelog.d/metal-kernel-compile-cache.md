### Metal kernel compile and warm-up cache architecture (opt-in, default off)

- Adds a bounded, thread-safe custom Metal kernel cache (`MetalKernelCache.swift`)
  keyed by a deterministic source-digest identity plus call options, with
  single-flight builds, LRU eviction and hit/miss/join/eviction receipts.
- Adds cached prepared launches (`MetalKernelLaunchKey` + `MLXFastKernel.prepare`)
  and a process-wide warm-up registry with bounded receipts
  (`MetalKernelWarmupRegistry.swift`).
- `DARKBLOOM_QWEN4_METAL_KERNEL_CACHE` is default off and requires an explicit
  on word, `qwen4_moe` / `qwen4_moe_text`, and an M5-family GPU. It routes the
  Qwen4 pipelined decode scores/values kernels through the shared cache and
  prepared launches, and routes the existing Qwen4 MTP load-time warm-ups
  through the registry. With the switch off, the parent static caches, direct
  launches and parent warm-up bodies run unchanged. Tokens are unchanged.
- Unit tests (`MetalKernelCacheTests`) cover the pure cache/gate/registry logic.
  SwiftPM/Metal build, GPU parity and M5 qualification are UNRUN here.
