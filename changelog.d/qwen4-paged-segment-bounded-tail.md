### Qwen4 paged KV bounded-quantum segment tails (opt-in, default off)

- `DARKBLOOM_QWEN4_PAGED_SEGMENT_TAIL=1` lets eligible unquantized M5
  `qwen4_moe`/`qwen4_moe_text` pools with the 512 MiB segment target split a
  fresh segment demand past one full segment into full segments plus one tail
  padded to a multiple of `maximumUsablePages / 64` usable pages, instead of
  the parent greedy power-of-two tail (one segment per set bit). Segment count
  becomes the minimum `ceil(needed / maximumUsablePages)`: at 65K-223K tokens
  ten QSA layers drop from 15-27 segments per row to 5-18, and gather binding
  passes drop from two to one on the affected boundaries. Unset or any value
  other than `1` (and `DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB=64`) keeps the parent
  layout byte for byte. Padded tails are charged at their padded range (poison
  page + reused class) and add at most `quantum - 1` usable pages per group
  over the parent layout. The paged checkpoint storage plan is built with the
  pool's policy and `PagedKVGroup.planImport` rejects a mismatched staging
  layout; normal EngineV2 imports derive both sides from one pool config, so
  the guard is defense in depth, while provider checkpoint storage identity
  binds `storage.segmentTailPolicy` when non-parent. Provider forwarding via
  `LaunchAgent.inferencePassthroughEnvKeys`; M5 throughput qualification unrun.
