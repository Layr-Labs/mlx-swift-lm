### Qwen4 kernel choices fixed on M5 Ultra

- On an M5 Ultra a built-in table (`Qwen4ExpKernelTable`) decides between Qwen4 kernels that passed their bit checks. Nothing is timed at load, so every launch serves with the same kernels. A choice without a measured winner keeps the original kernel. Other GPUs still time what the shared entries don't cover. `DARKBLOOM_QWEN4_KERNEL_CHOICE_TABLE=0` restores the timing.
- The table also covers the choices that had their own timing code: the prompt mixers' down, inject and up-tail kernels, the prompt expert variants and the sparse attention split.
