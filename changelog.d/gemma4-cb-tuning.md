### Gemma 4: MTP verification decode rows, parallel draft argmax, shared hotpath

- `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1` lets a Gemma 4 CBv2 MTP
  rectangular verification round attend each `(row, column)` pair as an
  independent decode row of one segmented paged dispatch instead of one serial
  decode dispatch per column. Each column attends its standalone range with the
  same partition grid and arithmetic; rows still commit only their accepted
  prefix. Unset keeps the parent per-column loop.
- `DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1` also takes `Gemma4CBv2MTPDrafter`'s
  greedy draft-chain argmax through `CBv2ParallelArgMax.pick` (MLX's ArgMax
  comparator, the same tokens). Unset keeps MLX's single-threadgroup `argMax`.
- `DARKBLOOM_CBV2_STEP_HOTPATH=1` now also reuses the padded float32 zero sink
  array the segmented merge passes when a layer has no sinks (one allocation
  instead of one per layer and step); unset keeps fresh zeros.
- `DARKBLOOM_CBV2_PAGED_SCRATCH_REUSE=1` lets the switched `PagedLayerCache`
  segmented decode and rectangular target-verification sites allocate the merge
  scratch as uninitialized kernel outputs instead of zero-filling `partials`
  and `meta` per layer and step. The merge reads only partitions written by the
  part kernel; paravirtual GPUs and the reference hook keep the parent zero
  fill. The existing multi-query batched-column helper call is unchanged. Unset
  keeps the parent path byte-for-byte.
- Hotpath metadata readers fall back to parent derivation if a pool was built
  with the switch off, and paged caches retain their sinks source array so heap
  address reuse cannot serve stale sinks. `benchmarks/gemma4-cb-tuning-matrix.sh`
  runs the B=1..8 switch matrix with one-GPU-job locking and pins.
