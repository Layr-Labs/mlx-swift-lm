### Qwen4 QSA sparse-attention prefill: opt-in staged values (`DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_VSTAGE`)

The GQA 8 prefill split kernel (`Qwen4ExpQSASparseSplit`) now has an opt-in
variant that stages each simdgroup's selected values key-major into
threadgroup memory in 32-dimension chunks with 16-byte word loads, then reads
the same value fragments for the unchanged key-order P . V recurrence. Every
value element is converted and multiplied in the same order, so the output is
bit-identical to the parent split and key-major Steel kernels. Off by default
(`DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_VSTAGE` accepts an on word only); with the
switch off the parent split kernel runs unchanged, and
`DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT=0` disables both.
