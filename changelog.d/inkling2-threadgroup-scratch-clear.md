### Inkling 2 kernels clear threadgroup scratch before they return

- The Inkling 2 decode, layer, expert, router, certified head (including its
  NAX stages), bytes row, DSpark select, exact FP32, counting sort, residual
  mix, stage fusion and vision layer norm kernels prepend
  `ThreadgroupScratch.metalSource` and zero their threadgroup arrays with
  `threadgroup_clear` after their last use, so request data does not stay in
  threadgroup memory after the threadgroup exits. The plan kernel also zeroes
  its threadgroup counter.
- Exits that some threads took early now skip the remaining work instead, so
  every thread reaches the clear. A threadgroup that is not the last to arrive
  skips the final merge, selection or plan, or zeroes its arrays before it
  returns. A gathering expert threadgroup without a work item clears its
  arrays before it returns. Planned launches still return before they touch
  threadgroup memory.
- The paged attention kernels (split, fused, sequential and their
  8-simdgroup forms), the fused routers, the fused mix and down projection,
  the message gate norm and the tiled exact FP32 product zero their arrays
  with element stores (`threadgroup_zero_span`), so their host threadgroup
  byte models stay exact. In the prefill kernel, which needs Neural
  Accelerators, each simdgroup zeroes its own slices of the scratch arrays.
  Outputs are unchanged.
