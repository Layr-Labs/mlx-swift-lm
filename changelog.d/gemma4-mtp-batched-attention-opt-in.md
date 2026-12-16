### Gemma4: opt-in batched paged MTP verify attention

- `DARKBLOOM_GEMMA4_MTP_BATCHED_ATTENTION=1` (or `true`, `yes`, `on`) opts
  Gemma4 paged MTP rectangular verify into one multi-query pass
  (`PagedMTPBatchedColumns`) on full-attention layers (head dim 512, GQA 8);
  sliding-window layers keep the per-column path. Unset or off restores the
  parent per-column attention exactly.
- Tests: `Gemma4MTPBatchedAttentionSwitchTests`.
