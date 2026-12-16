### Gemma 4 MTP drafter: quantized ordered-embedding head

- The MLXLLM Gemma 4 assistant drafter's `use_ordered_embeddings` masked head
  now gathers through the tied `embed_tokens` module instead of its raw
  `.weight`. Quantized E-series drafters carry a `QuantizedEmbedding` whose
  `.weight` is packed `[vocab, hidden * bits / 32]`; the old path reshaped
  packed rows as dense `hidden`-wide rows and failed on those checkpoints.
  Dense drafters keep the same output bytes. Covered by
  `Gemma4AssistantMaskedEmbedderQuantizedTests`. The 26B-A4B assistant config
  (`use_ordered_embeddings=false`) was unaffected.
