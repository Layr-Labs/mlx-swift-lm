### Media input errors are processor errors

- `VLMError.mediaPlaceholderMismatch` reports a prompt whose media placeholders
  do not pair with the supplied media: another count, or a Qwen video
  placeholder that is malformed or overlaps another. `QwenVL`, the Qwen
  timestamped video prompt and `Inkling2Processor` threw `VLMError.processing`
  for these.
- `Qwen4ExpProcessor` reports a clip it cannot use as `Qwen3VLProcessor` does:
  unreadable track or frame metadata, or frames the in-order reader did not
  produce, is `VLMError.videoNotDecodable`; a frame geometry the resize cannot
  use, or one that changes within a clip, is `VLMError.imageProcessingFailure`.
  It threw the sampler's and geometry's internal failures. A frame the
  presentation-time reader drops twice keeps its retryable failure, and a
  reader that cannot start throws `VideoReaderFailure`, which says whether a
  retry may succeed.
- `VideoMetadata.isSelfContained` says whether every track of an in-memory
  video keeps its sample data in the video's own bytes; a reference movie's
  tracks point at other files.
