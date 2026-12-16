# Checkpoint row encode fast path

Last updated: 2026-12-16.

Quantized complete checkpoints store each key and value row as packed codes
followed by FP32 scales and offsets. Export reads native rows from the page
buffers or auxiliary arrays, converts them to FP32, applies the key rotation,
quantizes each group and validates the reconstruction with the canonical
decoder. That CPU row encoder runs on the checkpoint/SSD write path for every
quantized row (the checkpoint default is `balanced`, k4v4).

`CBv2CheckpointRowEncodeFastPath` opts into a vectorized equivalent of that
encoder:

- `DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE=1` (also `true`, `yes` or `on`,
  trimmed, any case) enables it for the process. Unset, empty or any other
  value keeps the parent row encoder. The switch is read once per process.
  This is an SDK-only switch read from the process environment; the
  d-inference provider does not forward it through its LaunchAgent yet, and
  that forwarding is a follow-up before any turn-on.
- With the switch off, `CBv2NativeCheckpointBatchCoding` calls the parent
  `CBv2PreparedNativeCheckpointRowEncoder.encode(_:into:)` for every row; no
  vector conversion or group bound code runs.
- With the switch on, each row takes `encodeFast(_:into:)`:
  - little-endian FP16, BF16 and FP32 rows widen eight lanes at a time into the
    reusable FP32 row scratch, with the parent scalar loop for the tail and on
    big-endian hosts;
  - finite checks, key rotation and the canonical decoder validation are the
    parent calls, in the same order and on the same bytes;
  - group bounds use eight-lane minimum and maximum. When a bound is zero the
    first zero in the group supplies its sign, matching the parent loop's
    first-element tie rule;
  - `(value / scale - offset).rounded(.toNearestOrAwayFromZero)` runs eight
    lanes at a time, clamped to `0...levels` and packed into the parent
    nibble or byte layout. Scale and offset are still computed and stored by
    the parent scalar expressions first.

Encoded bytes, manifest descriptors, on-disk formats and cache identity do not
change; refusals for non-finite rows, reconstruction outside the native dtype
and invalid row sizes are the parent errors. The feature is SDK-wide quantized
checkpoint export policy, not a model or chip path. Rollback is unsetting
`DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE` (or constructing batch coding with
`fastEncode: false`).

Tests: `Tests/MLXLMTests/Unit/Cache/CheckpointRowEncodeFastPathTests.swift`
covers the environment parser, byte equality with the reference codec across
all four bit-width profiles, FP16/BF16/FP32, widths 64 through 512, key/value
roles and one, two or four coding workers, plus group sizes 32/64/128 and key
rotations 0/32/64/128. Rows the codec refuses (for example near-maximum FP16
keys whose rotated reconstruction leaves the dtype) are checked for refusal
parity on both paths; refusal parity also covers non-finite, near-maximum and
invalid-size inputs.
