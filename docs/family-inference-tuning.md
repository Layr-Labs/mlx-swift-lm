# Family inference tuning (Inkling 2, GLM5 Next, Muse Glimmer, MiMo V2.6, DeepSeek V4)

Last updated: 2026-12-16.

These are default-off, environment-selected tuning switches for the five
families. Unset variables (or removing the change) keep the parent values
byte for byte; every switch is read once per process at first use. For the
numeric switches, zero, negative and unparseable values also keep the parent
value. Set the variables in the serving process's environment before the first
model load. None of these switches changes a token, a kernel's arithmetic, or a
cache identity: the command-buffer switches change only how Metal operations
are partitioned into command buffers, and the DeepSeek V4 switch caches a
branch that already depends only on a loaded parameter.

## Switches

| switch | family | parent (unset) | effect |
|---|---|---|---|
| `DARKBLOOM_INKLING2_MTP_MAX_DRAFT` | Inkling 2 DSpark | whole checkpoint block (clamped in the drafter) | positive integer caps the loaded serving drafter's maximum draft tokens; unset, `0`, negative or unparseable keeps the parent value |
| `DARKBLOOM_GLM5NEXT_DECODE_CB_OPS` | GLM5 Next | `100` operations | positive integer operations per command buffer for plain decode steps; unset, `0`, negative or unparseable keeps `100` |
| `DARKBLOOM_GLM5NEXT_MTP_CB_OPS` | GLM5 Next | `100` operations | positive integer operations per command buffer for MTP rounds whose rows are decode and verification rows; unset, `0`, negative or unparseable keeps `100` |
| `DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS` | Muse Glimmer | `100` operations | positive integer operations per command buffer for plain decode steps; unset, `0`, negative or unparseable keeps `100` |
| `DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS` | Muse Glimmer | no limits (MLX's defaults) | positive integer operations per command buffer for speculative rounds; unset or non-positive keeps the parent path (no speculative limits) |
| `DARKBLOOM_MIMO_V26_DECODE_CB_OPS` | MiMo V2.6 | no limits (MLX's defaults) | positive integer operations per command buffer for plain decode steps; MiMo V2.6 has no decode command-buffer conformance in the parent, so unset or non-positive keeps the parent path |
| `DARKBLOOM_MIMO_V26_MTP_CB_OPS` | MiMo V2.6 | no limits (MLX's defaults) | same for MTP rounds |
| `DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE` | DeepSeek V4 | off | `1`, `true`, `yes` or `on` caches `attn_sink.sum().item(Float.self) != 0` per attention module until a parameter update touches `attn_sink`; any other value keeps the per-forward host read |

The existing Inkling 2 command-buffer switches (`DARKBLOOM_INKLING2_DECODE_CB_OPS`,
`DARKBLOOM_INKLING2_MTP_CB_OPS`, default `400`) remain the Inkling 2
command-buffer tuning surface and are unchanged.

Command-buffer values form `GPU.CommandBufferLimits(operations: n, megabytes: 1 << 20)`:
the input bound is effectively unbounded, so only the operation count commits
a command buffer, as in Inkling 2 and Gemma 4. **Large operation counts raise
peak GPU memory** because more operations stay in flight before a commit; start
from the listed candidates (400/1000) and measure peak memory before raising
them. The engine applies these limits only to plain decode steps
(`decodeCommandBufferLimits`) and to speculative rounds whose rows carry at
most eight tokens (`speculativeCommandBufferLimits`); prefill chunks and longer
rows keep MLX's defaults. MLX's per-device defaults commit every 40 to 50
operations or 40 to 50 M distinct input elements, which a decode step's expert
banks and 64 MiB KV segments cross.

## DeepSeek V4 attention-sink flag

The parent computes `attn_sink.sum().item(Float.self) != 0` at four attention
sites every forward. `.item(Float.self)` evaluates the reduction on the GPU
and synchronizes the host before the graph is built, once per attention layer
per token, even though `attn_sink` is a loaded parameter. With
`DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE=1` the first forward computes the same
boolean and caches it under a per-module lock; parameter updates through
`update(parameters:)` on the model, inner model, block, MTP block or attention
module invalidate the cache when a key names `attn_sink`. The branch, `nil`
versus `attn_sink.asType(q.dtype)` selection, and all arithmetic are unchanged.
With the switch unset the helper executes the parent expression on every call.

## Semantics and rollback

- **Default off:** all variables unset (or off words for the boolean switch)
  reproduce the parent values: GLM5 Next `100`/`100`, Muse Glimmer `100`/nil,
  MiMo V2.6 nil/nil, Inkling 2 the checkpoint draft block, DeepSeek V4 the
  per-forward host read. Zero, negative and unparseable numeric values also
  keep the parent value.
- **Exact rollback:** unset the variables and restart the serving process, or
  `git revert` the change. There is no persistent state and no cache identity
  change; command-buffer partitioning does not change results, DeepSeek V4
  keeps the same branch, and Inkling 2 verification remains row-exact for any
  depth.
- **Provider forwarding:** these are SDK environment switches. The provider's
  LaunchAgent allowlist decides whether a serving process receives them; a
  reviewed serving profile that treats runtime overrides as disqualifying
  applies its existing rule. This repository does not mutate any provider
  configuration.

## Code map

- `Libraries/MLXLLM/Models/FamilyInferenceTuning.swift`: shared parsers.
- `Libraries/MLXLLM/Models/Inkling2/Inkling2DSparkCBv2.swift`: draft cap read
  in `Inkling2DSparkDrafter.load(directory:target:)`.
- `Libraries/MLXLLM/Models/GLM5NextDecodeCommandBuffers.swift` and
  `GLM5NextMTPExecution.swift`: GLM5 Next decode and MTP limits.
- `Libraries/MLXLLM/Models/MuseGlimmer/MuseGlimmerDecodeCommandBuffers.swift`
  and `MuseGlimmerCBv2Adapter.swift`: Muse Glimmer decode and speculative
  limits.
- `Libraries/MLXLLM/Models/MiMo/MiMoV26DecodeCommandBuffers.swift`: MiMo V2.6
  adapter conformance and limits.
- `Libraries/MLXLLM/Models/DeepseekV4Tuning.swift`, `DeepseekV4.swift` and
  `DeepseekV4MTP.swift`: DeepSeek V4 sink flag cache, lock and
  parameter-update invalidation.

## Tests and bench

- `Tests/MLXLMTests/Unit/Models/FamilyInferenceTuningTests.swift`: pure-Swift
  tests of every parser and key, including unset, positive, zero, negative and
  unparseable values for each family.
- `Tests/MLXLMTests/Kernel/LLM/DeepseekV4SinkCacheTests.swift`: checks the
  disabled path reads the array every time, the enabled path caches, the lock
  interface, and real tiny-model `update(parameters:)` invalidation through the
  top-level model and block observer paths plus cached/direct logit parity.
- Existing family suites continue to check the unset parent values:
  `Inkling2MTPCommandBufferTests`, `GLM5NextMTPTests`, `MuseGlimmerCBv2Tests`,
  `MuseGlimmerMTPTargetTests`.
- `scripts/family_tuning_bench.py` measures model-level switches through its
  own local `mlx-server` process per profile and writes JSONL TTFT, decode rate
  and response text SHA-256 parity samples. `mlx-server` uses the
  single-request `MLXModelContainerEngine` and does not reach the CBv2/MTP/native
  adapter paths for Inkling 2, GLM5 Next, Muse Glimmer or MiMo V2.6; the script
  refuses those families, which need a CBv2 engine benchmark runner. The
  protocol, harness scope and UNRUN hardware status are in
  `docs/benchmarks/family-inference-tuning-2026-12-16/README.md`.
