### Qwen4-35B-A3B prefix checkpoints on M5

- **Provider routing:** Ordinary paged A3B can reuse a complete SSD checkpoint
  when the store is enabled and the request qualifies. It has **no RAM L1**,
  even with memory caching enabled. Its recurrent state rules out the
  attention-only page index, and the provider leaves `permitsPagedStorage`
  false. A retained allocation is not a token hit. No fixed latency is implied.
- **SDK routing:** A valid, budgeted hybrid bank can serve eligible contiguous
  unquantized storage or explicitly opted-in unquantized segmented pages without
  step-owned attention, native binding or a page index. With both stores active,
  the longer match wins and RAM wins ties. SSD staging may already have run.
- **Partition:** The company-invariant grid ignores demand and fork hints.
  Only whole cells are reusable. On a 2,048 or 4,096 grid, a 1,500-token donor
  cannot accelerate a 1,800-token request. A durable manifest must prove the
  same grid; an untagged or differently partitioned donor misses. Suffixes use
  ordinary prefill dispatch, including its attention and index scoring policy.
- **Lightning MTP:** The default replay bound is 512 shifted pairs. The v2
  codec stores at most that many pairs plus the frontier; the host observer
  replays the authenticated prompt prefix. Codec ID changes (including tail
  limits) are cold misses. Upgrade from 0.10.26 v1 and rollback from v2 do not
  migrate tensors. See [rollback switches](../docs/qwen4-kill-switches.md).
