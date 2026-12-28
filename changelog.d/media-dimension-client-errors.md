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
- `Gemma4Processor` refuses very wide and very tall media in one request
  (`VLMError.imageProcessingFailure`) when padding them to one size takes more
  than 2 GiB and more than four times their own size.
- A video frame that the presentation-time reader of `Qwen3VLProcessor` drops
  twice throws `VideoReaderFailure` with the image generator's error, which says
  whether a retry may read it. The generator reports a damaged sample as a decoder
  malfunction, so an asset reader's error over the same frame decides when the
  generator does not blame the clip.
  It keeps `missingFrame` when no error explains it,
  and for an AV1 clip on a Mac without an AV1 decoder.
- `VideoReaderFailure(explaining:)` reads an AVFoundation error that did not come
  from a reader pass. `isTransient` also covers failures of the Mac itself: memory
  allocation, too many open files, a full disk, a denied sandbox extension, a
  decoder that could not be created, needs Rosetta or stopped answering, and a
  media extension that is off. A missing decoder is still the media's fault, also
  for AV1, which only some Macs decode.
  A reader that cannot start (GLM 5.3, MiMo V2.6), a frame DiffusionGemma cannot
  read, and a clip whose every frame fails in
  `MediaProcessing.asProcessedSequence` now report a transient fault as one. The
  last two also let an asset reader's error decide, so a damaged clip stays the
  media's fault.
- MiMo V2.6 planning reports an audio clip that is too short for the frontend, or
  past a plan limit, as `MiMoV26MultimodalError.invalidInput` or `.limit`. A clip
  that needs more than the machine's memory ceiling is `.reservationRejected`, from
  the new `MiMoV26AudioInputError.memory`, or `.limit` when it needs more than the
  largest Mac has (512 GiB).
- `Qwen4ExpProcessor.takesVideo` says whether the checkpoint has video settings.
- MiMo V2.6 refuses audio samples above 2^32 in magnitude (full scale is 1).
- Inkling 2 reads a NaN pixel of a float image as 0.
