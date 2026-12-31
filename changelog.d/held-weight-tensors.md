## Weights kept from the read that verifies them

- `ChunkVerifiedWeightFile.measuringAndHolding` reads each tensor of a
  `safetensors` file into pages of its own while it measures the file. Once the
  caller has accepted the file by its digest (`HeldWeightTensors.open(for:)`), a
  load takes the tensors from there, without a copy, instead of reading the file a
  second time. Tensors the load leaves out (tables that stay on disk, a draft head
  loaded later) are measured and never held. A header that is in doubt, a file that changed since, or a buffer
  Metal does not take over means the ordinary, chunk-checked load of the whole
  model. Nothing uses it unless a caller asks for it.
