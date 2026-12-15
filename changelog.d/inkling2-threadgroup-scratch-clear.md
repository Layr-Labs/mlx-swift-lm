### Inkling 2 kernels clear threadgroup scratch before they return

- The Inkling 2 decode, expert, router, certified head, DSpark select, exact
  FP32, counting sort, residual mix, stage fusion and vision layer norm kernels
  prepend `ThreadgroupScratch.metalSource` and zero their threadgroup arrays
  with `threadgroup_clear` after their last use, so request data does not stay
  in threadgroup memory after the threadgroup exits. The plan and fused router
  kernels also zero their threadgroup counters.
- Exits that some threads took early now skip the remaining work instead, so
  every thread reaches the clear. A gathering expert threadgroup without a
  work item clears its arrays before it returns. Planned launches still return
  before they touch threadgroup memory.
- The paged attention split, fused and sequential kernels zero their arrays
  with element stores (`threadgroup_zero_span`), so the threadgroup byte model
  in `Inkling2PagedAttention` stays exact. In the prefill kernel, which needs
  Neural Accelerators, each simdgroup zeroes its own slice of the scratch
  array. Outputs are unchanged.
