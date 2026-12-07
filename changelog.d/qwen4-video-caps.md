### Qwen4 video caps

- `Qwen4ExpProcessor` reads a request's `processing.video` caps as
  `Qwen3VLProcessor` does: `maxFrames` lowers the checkpoint's `max_frames`,
  a target frame count or rate replaces its sampling, and `maxPixels` bounds
  each clip's frames x height x width, never above the checkpoint's bounds.
  Without caps a clip is processed as before (`Qwen4ExpVideoCapsUnitTests`).
