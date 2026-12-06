### Qwen4 image token counts for memory estimates

- `Qwen4ExpProcessor.imageVisualTokens(height:width:processing:)` returns the language-model tokens one still image
  renders under the processor's exact resize (the checkpoint's bounds, or `processing.minPixels` / `maxPixels`), so a
  caller can reserve memory for each image instead of a flat allotment (`Qwen4ExpProcessorTests`).
