### Family inference tuning switches (default off)

- Added default-off, read-once environment switches for the Inkling 2, GLM5
  Next, Muse Glimmer, MiMo V2.6 and DeepSeek V4 families. Unset variables keep
  the parent values exactly.
- GLM5 Next and Muse Glimmer decode and MTP command-buffer operation limits are
  tunable (`DARKBLOOM_GLM5NEXT_DECODE_CB_OPS`, `DARKBLOOM_GLM5NEXT_MTP_CB_OPS`,
  `DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS`, `DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS`);
  their parent values stay 100 operations for decode, GLM5 Next 100 for MTP and
  Muse Glimmer no speculative limits.
- MiMo V2.6 gains opt-in decode and MTP command-buffer limits
  (`DARKBLOOM_MIMO_V26_DECODE_CB_OPS`, `DARKBLOOM_MIMO_V26_MTP_CB_OPS`) on its
  CBv2 adapter; unset keeps the parent path with no limits.
- The Inkling 2 serving drafter accepts a draft cap
  (`DARKBLOOM_INKLING2_MTP_MAX_DRAFT`); unset keeps the checkpoint block.
- DeepSeek V4 can cache its attention-sink flag
  (`DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE=1`) instead of reading
  `attn_sink.sum().item(Float.self)` in every attention forward; the cache uses
  a per-module lock, parameter updates on the model, block or MTP block
  invalidate it, and unset keeps the parent host read.
- Tests: `FamilyInferenceTuningTests` (unit) and `DeepseekV4SinkCacheTests`
  (kernel, including real tiny-model update/invalidation and logit parity);
  bench harness `scripts/family_tuning_bench.py` scoped to model-level
  DeepSeek V4 through `mlx-server` (CBv2 families need a CBv2 runner). Hardware
  runs are UNRUN without an assigned GPU lane. Docs:
  `docs/family-inference-tuning.md`.
