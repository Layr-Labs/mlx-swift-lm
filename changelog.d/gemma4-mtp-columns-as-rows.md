### Gemma 4 MTP: opt-in columns-as-decode-rows verification dispatch

- `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1` (also `true`, `yes`, `on`; unset
  or any other word keeps the parent path) lets a Gemma 4 CBv2 rectangular MTP
  verification round attend every `(row, column)` pair as a row of one
  segmented paged-decode dispatch per KV-owning layer
  (`PagedLayerCache.attendColumnsAsDecodeRows`) instead of one serial decode
  dispatch per column. Each column attends the same range, partition grid and
  arithmetic as its standalone step; borrowed-KV layers and geometry the guard
  declines keep the parent per-column loop.
- Grammar-constrained rows still compose their per-column masks through the
  ordinary sampler on the rectangular logits. Tests assert oracle tokens for
  grammar-constrained and ordinary ragged rows, grammar internment only on
  committed transitions, and seeded sampled parity with the switch off and on.
  Default off, read once per process; no shared defaults or cache geometry
  change. Provider forwarding (`LaunchAgent` allowlist / `SDKFeatureDefaults`)
  is a separate d-inference follow-up. Physical-M5 byte/token parity and ABBA
  qualification are unrun.
