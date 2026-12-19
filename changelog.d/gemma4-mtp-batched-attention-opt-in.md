### Gemma4: opt-in batched paged MTP verify attention

- `DARKBLOOM_GEMMA4_MTP_BATCHED_ATTENTION=1` (or `true`, `yes`, `on`) opts
  Gemma4 paged MTP rectangular verify into one multi-query pass
  (`PagedMTPBatchedColumns`) on full-attention layers (head dim 512, GQA 8);
  sliding-window layers still follow `DARKBLOOM_GEMMA4_MTP_RECT_VERIFY`.
  Explicit `DARKBLOOM_GEMMA4_MTP_RECT_VERIFY=0` disables both paths.
- Tests: `Gemma4MTPBatchedAttentionSwitchTests`.
