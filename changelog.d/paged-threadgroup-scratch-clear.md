### Paged attention clears threadgroup scratch before it returns

- `ThreadgroupScratch.metalSource` adds `threadgroup_clear`, which runs a
  barrier, zeroes whole `alignas(16)` threadgroup arrays with 16-byte stores
  and a byte tail, then runs a second barrier. It also adds
  `threadgroup_zero_span` for arrays that a helper function receives as
  pointers. Other custom kernels can prepend it to their header.
- The paged partition pass (dense, segment and packed bodies), the packed KV
  transfers, the selected-page gather and the rows vector SDPA use it to zero
  their threadgroup arrays after their last use, so request data does not stay
  in threadgroup memory after the threadgroup exits. `pagedattention.metal`
  carries the same text verbatim.
- The selected-block gather kernels zero the threadgroup scalars through
  which lane 0 broadcasts each slot's row lookup, between two barriers at
  their end.
- The partition pass's only early return exits the whole threadgroup before
  it stages queries. Its pointer arrays use element stores, so the
  threadgroup byte model in `PagedAttentionKernel` stays exact. Outputs are
  unchanged.
