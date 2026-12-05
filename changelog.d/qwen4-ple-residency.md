### Qwen4 n-gram table: memory or SSD residency, GPU row gather, SSD page advice

- `Qwen4ExpPLEResidencyMode` (`.memory`, `.ssd`) is fixed when a Qwen4 model
  is built. It resolves as: `Qwen4ExpPLEResidency.$requestedMode` bound around
  the load, then `DARKBLOOM_QWEN4_PLE_RESIDENCY=memory|ssd`, then the legacy
  `DARKBLOOM_QWEN4_PLE_SSD_OFFLOAD=1|0`, then the type default (memory for
  `qwen4_moe*`, SSD for `qwen4_exp*`). The wrappers use the top-level
  `model_type`. Models report it as `pleResidency`
  (`Qwen4ExpPLEResidencyReporting`). A memory-resident table takes no
  directory lease.
- A resident table gathers its rows on the GPU without reading the n-gram
  ids back to the host (port of oMLX `_windowed_lookup`): one Metal launch per
  head picks each row's shard among the at most 9 its head spans, copies the
  packed row, scales and biases, and one dequantize follows. Prefill, decode
  and MTP capture-verify windows use it. Rows are bit-identical to the
  per-shard lookup and to the SSD gather. `DARKBLOOM_QWEN4_PLE_GPU_GATHER=0`
  restores the host-ID gather; `Qwen4ExpPLEResidentGatherInvocation` counts
  both paths.
- SSD rows: `MADV_RANDOM` on each PLE file mapping and `MADV_WILLNEED` on the
  rows of every copy of at most 8 rows before any copy (oMLX #5225).
  `DARKBLOOM_QWEN4_PLE_MADVISE=0` turns both off.
  Tests: `Qwen4ExpPLEResidentGatherTests`, `Qwen4FactoryResidencyTests`,
  `Qwen4ExpPLEResidencyTests`, `Qwen4ExpSafeTensorMMapTests`.
