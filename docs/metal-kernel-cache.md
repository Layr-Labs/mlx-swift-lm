# Metal kernel compile and warmup cache

Last updated: 2026-12-16

`DARKBLOOM_QWEN4_METAL_KERNEL_CACHE` is a default-off architecture for sharing
compiled custom Metal kernels, prepared launch configurations and bounded
load-time warm-up receipts. It targets `qwen4_moe` and `qwen4_moe_text` on
M5-family GPUs (`Apple M5`, `Apple M5 Pro`, `Apple M5 Max`, `Apple M5 Ultra`).
Other models and chips keep the parent path. No kernel arithmetic, template,
grid, threadgroup, output shape or dtype is changed, so tokens are unchanged.

## Problem

Before this change, Qwen4 custom kernels kept process-static dictionaries
(`Qwen4ExpDecodePV` `kernels` / `scoreKernels`) and rebuilt `MLXFastKernel`
launch configurations on every call. Those dictionaries were unbounded, keyed
only by `gqa`, and did not record compile hits, misses, duplicate builds,
evictions or warm-up time. Load-time warm-ups in `Qwen4ExpTextModel.prepare()`
and `Qwen4ExpInlineMTPAssistant.load(...)` ran directly with no shared receipt.

## Architecture

- `Libraries/MLXLMCommon/MetalKernelCache.swift` (Foundation only)
  - `MetalKernelSourceDigest` hashes the header and source with a deterministic
    length-prefixed FNV-1a pair.
  - `MetalKernelIdentity` joins the name, source digest, input/output names,
    `ensureRowContiguous`, `atomicOutputs`, mutable/fenced inputs, math mode and
    device key.
  - `MetalKernelLaunchKey` joins the kernel identity with canonical template
    entries, grid, threadgroup, output shapes, output dtypes, `initValue` bit
    pattern and verbosity.
  - `MetalKernelCompileCache` is a bounded LRU cache. Its first call for a key
    builds outside the lock; concurrent callers for the same key join that one
    flight instead of building a rival kernel. Failures are not cached. Growth
    is bounded by `capacity`; receipts report hits, misses, builds, joins,
    failures, evictions, resident/peak counts and build nanoseconds.
  - `MetalKernelCacheGate` parses the switch: only an explicit on word (`1`,
    `true`, `yes`, `on`, trimmed and case-insensitive) requests it. The switch
    is off by default; disabled or unknown values stay off.
- `Libraries/MLXLMCommon/MetalKernelWarmupRegistry.swift` (Foundation only)
  - Named warm-up plans run at most once per process. A duplicate or concurrent
    call is skipped and counted. A plan failure is contained to its plan.
  - Each plan emits one bounded, low-cardinality receipt line to stderr:
    `[qwen4-metal-kernel-cache] plan=<id> status=<completed|failed> entries=<n>
    elapsed_ms=<ms> cache ...`. Receipt storage is capped.
- `Libraries/MLXLMCommon/MetalKernelRuntime.swift` (MLX/MLXFast adapter)
  - Owns one kernel cache (64 entries) and one prepared-launch cache (512
    entries). `apply` builds a `MetalKernelLaunchKey`, calls
    `MLXFastKernel.prepare(...)` once per key and reuses the bound `Launch`.
  - With the switch off the caller never reaches this runtime; the switch check
    returns before querying the Metal device.

## Dispatch sites

- `Qwen4ExpDecodePV.scoresKernel` / `valuesKernel` parent dictionaries remain
  untouched for the off path. With the switch on,
  `cachedScoresKernel(gqa:)` / `cachedValuesKernel(gqa:)` obtain a handle from
  `MetalKernelRuntime` using the source-digest identity. The kernels are only
  reached through the existing `qwen4_moe` `applies` / `qkApplies` gates.
- `Qwen4ExpParallelQSA.attend` uses the cached handle plus prepared launch for
  the pipelined scores kernel and the pipelined values kernel when the switch
  is on, and the exact parent call otherwise.
- `Qwen4ExpTextModel.prepareConcurrentMTPKernels()` and
  `Qwen4ExpInlineMTPAssistant.prepareMTPModuleKernels()` route their existing
  bounded warm-up bodies through `MetalKernelWarmupRegistry` when the switch is
  on; the bodies and switches are unchanged. With the switch off the wrappers
  call the parent body directly. Plan ids include the model type.

## Switch and rollback

| switch | default | on value | reach |
|---|---|---|---|
| `DARKBLOOM_QWEN4_METAL_KERNEL_CACHE` | off | `1`, `true`, `yes`, `on` (trimmed, any case) | `qwen4_moe`, `qwen4_moe_text` on M5-family GPUs |

Rollback: unset or set the switch to any off value (`0`, `false`, `no`, `off`).
All call sites take the parent branch before constructing a source-digest
identity, compiling a cached kernel, preparing a launch, or running the warm-up
registry wrapper. The parent static dictionaries, direct kernel launches and
parent warm-up bodies are byte-for-byte preserved. The switch is read once per
process like the other Qwen4 switches.

## Verification and limits

- Unit tests: `Tests/MLXLMTests/Unit/Common/MetalKernelCacheTests.swift` (pure
  Swift logic, `.unit` tag, no GPU/Metal library) cover switch parsing, model
  and chip gates, source/signature identity separation, launch key separation,
  LRU eviction, single-flight concurrency, error handling, warm-up dedup,
  failure containment, receipt formatting and bounded receipt storage.
- GPU/kernel build and M5 measurements are **UNRUN**: this unit has no
  T3-HW lane. Before enabling anywhere, qualify on an assigned M5 lane with
  token-exact parity against the switch off (plain vs MTP, B=1-4, delayed
  arrivals, restored prefixes), check hit/miss/join/eviction receipts on real
  decode traffic, and compare cold-start warm-up time and steady decode.
- `MLXFastKernel.prepare` and the cached `Launch` bind the same template, grid,
  threadgroup, output shapes, output dtypes, `initValue` and verbosity as the
  parent call. Cached launches hold the actual MLX kernel objects and are
  bounded by the 512-entry LRU; kernel objects are bounded by 64 entries.
- The Qwen4-only kernel dispatch gate is enforced by the existing call-site
  model-type checks; warm-up plans check the exact model type in the gate. Do
  not widen the gate to another model or chip without its own qualification.
- Provider LaunchAgent forwarding of `DARKBLOOM_QWEN4_METAL_KERNEL_CACHE` is a
  separate d-inference change; this document is SDK-only.
