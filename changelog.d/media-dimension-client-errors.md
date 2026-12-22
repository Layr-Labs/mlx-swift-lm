### Media dimensions a model cannot take are processor errors

- A still image over the 200:1 aspect ratio on the checkpoint image path
  (`Qwen4ExpProcessor`, the Prism 9B processor, `Qwen3VLMediaProcessor.imageGrid`)
  throws `VLMError.imageProcessingFailure`, as the default Qwen path does. It
  threw the internal `Qwen4ExpMediaGeometry.Failure.invalidGeometry`. 200:1
  itself still works. A pixel budget below the checkpoint minimum, integer
  overflow and an invalid patch size keep their own errors.
- `Gemma4Processor` holds the long side of a thin image or video frame to the
  soft-token budget, as `aspectPreservingTargetSize` and the reference do. Above
  about 280:1 it exceeded the tower's patch budget: a tall image lost its lower
  rows, a wide one its rows past the budget, and above about 2,520:1 a wide one
  failed in the tower.
- `Gemma4Processor` counts the soft tokens of each video frame from that frame's
  own size. It used the first frame's, so a clip that changes its frame size did
  not match the tower's features.
- A video frame that the presentation-time reader of `Qwen3VLProcessor` drops
  twice throws `VideoReaderFailure` with the image generator's error, which says
  whether a retry may read it. It keeps `missingFrame` when there is no error, and
  for an AV1 clip on a Mac without an AV1 decoder.
- MiMo V2.6 planning reports an audio clip that is too short for the frontend, or
  past a plan limit, as `MiMoV26MultimodalError.invalidInput` or `.limit`.
- `Qwen4ExpProcessor.takesVideo` says whether the checkpoint has video settings.
