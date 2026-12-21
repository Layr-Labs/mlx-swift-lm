### B=3 decode value-partition screening tokens

- `DARKBLOOM_QWEN4_SPARSE_BATCH_OPT` gains two screening tokens outside `all`: `b3parts16` and `b3parts8`. For a Qwen4 A3B B=3 plain-decode (L=1) batched sparse collector whose base value partition is 32, they request 16 or 8 value partitions instead.
- Both are prechecked per kind at model load whenever named (not gated behind another part); an unchecked or mismatched candidate falls back to base 32 and records no activation, and both tokens together or any other geometry leave partitions unchanged.
- Output columns are disjoint and arithmetic is unchanged, so tokens and per-row bits are identical. Activation is counted in `Qwen4ExpSparseBatchOptInvocation.decodePartitionRows`.
