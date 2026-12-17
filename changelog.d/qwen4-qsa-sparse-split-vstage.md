### Qwen4 QSA sparse-attention prefill: opt-in staged values (`DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_VSTAGE`)

The GQA 8 prefill split kernel (`Qwen4ExpQSASparseSplit`) now has an opt-in
variant that stages each simdgroup's selected values key-major into
threadgroup memory in 32-dimension chunks: 16-byte word loads on the aligned
fast path, packed 2-byte-aligned raw loads on the strided/slow path. The P . V
recurrence reads the same value fragments in the same key order, so the output
matches the parent split kernel by construction; GPU parity tests are included
and remain UNRUN until a T3-HW lane runs them. The threadgroup arrays are
16-byte aligned and the direct-K (`SPARSE_SPLIT_K=direct`) `Ks` slot is padded
to 16 bytes. Off by default (`DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_VSTAGE` accepts
an on word only); with the switch off the parent split kernel runs unchanged,
and `DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT=0` disables both.
