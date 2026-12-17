### Gemma 4 vision: opt-in position-embedding gather

- `DARKBLOOM_GEMMA4_VISION_POS_GATHER=1` (also `true`, `yes`, `on`; unset
  or any other word keeps the parent path) makes the Gemma 4 vision tower's
  `VisionPatchEmbedder` gather the 2D position embeddings directly from
  `position_embedding_table` with `take` instead of building a one-hot
  `[B, n, 2, positionEmbeddingSize]` matrix (about 206 MB of float32 for a
  280-soft-token image at `position_embedding_size` 10240) and running the
  matmul (about 79 GFLOP). The values match the one-hot matmul: each
  coordinate selects one table row in the table dtype, out-of-range or
  negative coordinates contribute zero, and `padPos` rows are zeroed.
- Scoped to the `gemma4` vision contract (`Gemma4` image/video paths and the
  `perImageVisionFeatures`/`perVideoFrameVisionFeatures` seams); DiffusionGemma
  (`diffusionFeatures`) and `gemma4_unified` keep their own paths. Read once per
  process; no shared defaults, cache identity, or model outputs change.
  Provider forwarding (`LaunchAgent` allowlist / `SDKFeatureDefaults`) is a
  separate d-inference follow-up. Physical-GPU/M5 parity and vision-tower
  timing are unrun.
