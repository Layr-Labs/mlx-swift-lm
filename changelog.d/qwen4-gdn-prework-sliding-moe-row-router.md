### Opt-in sliding GDN prework and row-owned MoE prefill router for Qwen4

- **`DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING=1`** (exact `1`, default off):
  `Qwen4ExpGDNPrefillPrework` launches `Qwen4ExpGDNPrefillPreworkSliding`,
  a prompt-window prework kernel where one thread owns four channels across
  eight consecutive rows, keeps its four conv taps and three-row conv window
  in per-thread local arrays, vector-loads four channels where strides allow
  (scalar input loads otherwise) and vector-stores to the contiguous outputs.
  The conv accumulation, SiLU, L2 norm and q scale are the
  parent kernel's. The first call per head geometry probes both kernels on a
  fixed 17-row window and falls back to the parent launch on any mismatch.
  With the switch unset or off, no sliding code runs and the parent kernel
  launch is unchanged. M3 Ultra lab (loaded host): exact bits vs parent at
  S=17–2,048 across contiguous, row-strided and channel-strided views;
  prework stage 1.2–1.6x at S=1024–2048 and up to 2.1x (channel-strided
  fallback path) in the latest run, earlier runs up to 2.6x at S=2048–4096;
  M5 unrun.
- **`DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER=1`** (exact `1`, default off):
  `Qwen4ExpSparseMoePrefill` routes its bf16 `[1, rows, 256]` probabilities
  through the row-owned two-stage top-8 tournament kernel
  (`qwen35A3BRowOwnedRoute`) instead of `qwen35A3BStockRoute`. The same ids,
  order and normalized route-score bits; guards fall back to the stock route
  for other shapes or dtypes. With the switch off the stock route runs
  unchanged. M3 Ultra lab: 1.10–1.45x faster router stage for 64–2,048 rows
  across runs, exact bits incl. uniform ties at 33–2,048 rows; M5 unrun.
- Tests: `Qwen4ExpGDNPrefillTests` and `Qwen4DecodeMoEGDNTests` cover switch
  parsing, guards, invocation counts, route parity and full-block prefill
  bits. Both switches are documented in `docs/qwen4-kill-switches.md`.
