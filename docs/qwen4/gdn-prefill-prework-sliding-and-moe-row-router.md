# Qwen4 GDN prework sliding kernel and MoE prefill row-owned router (opt-in)

Two default-off exact opt-ins for Qwen4 prompt windows, both documented in
`docs/qwen4-kill-switches.md` under "Added with lane merges".

## `DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING=1`

`Qwen4ExpGDNPrefillPrework` (`Qwen4ExpGDNPrefill.swift`) reads the switch
once at first use (`Qwen4ExpGDNPrefillPreworkSliding`, exact string `1` after
trimming; every other value, unset included, keeps the parent). With the
switch on and the `qwen4L2` 128-wide bf16 head geometry, the prework runs
`Qwen4ExpGDNPrefillPreworkSliding.launch`: one thread owns four channels for
eight consecutive rows, caches its four conv taps and the three preceding rows
as its conv window in per-thread local arrays, vector-loading `vec<T, 4>` where
the input or state last stride is 1 and the row stride is a multiple of 4
(scalar input loads otherwise), and vector-storing `vec<T, 4>` to the
contiguous outputs. Conv accumulation order, the
sigmoid (`metal::precise::exp`), L2 sum order, epsilon, rsqrt and the q scale
are the parent kernel's.

The first apply per head geometry runs a 17-row probe comparing the sliding
kernel with `Qwen4ExpGDNPrefillPrework.legacyLaunch` (the unmodified parent
kernel) bit for bit on a fixed seeded strided input; any mismatch, or a head
width other than 128, keeps the parent kernel and logs one fallback line.

With the switch off, `Qwen4ExpGDNPrefillPrework.apply` calls
`legacyLaunch` directly: no probe, no sliding kernel compile or launch, the
parent kernel's bytes. The parent kernel source is unchanged.

M3 Ultra lab (Python MLX 0.32.0.dev compiling the Swift file's exact Metal
source and header against the parent kernel; host load average ~119): exact
bit parity at S=17, 18, 19, 33, 64, 300 and 2,048 on contiguous, row-strided
(fused projection slice) and channel-strided views. Prework stage timings are
load-sensitive: 1.35x at S=512, 1.24x at S=1024, 1.63x at S=2048 and 1.00x
at S=4096 in the latest run (earlier runs measured 1.5–1.7x at S=512–1024
and 2.2–2.6x at S=2048–4096). The Swift parity tests exist but were not run
on this host (see report SW-25). M5 qualification: unrun.

## `DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER=1`

`Qwen4ExpSparseMoePrefill` (`Qwen4ExpSparseMoePrefill.swift`) reads the switch
once at first use (`Qwen4ExpSparseMoeRowRouter`, exact string `1`). At the
`moe.router` substage, after the dense bf16 gate and precise softmax, when
the switch is on and the probabilities are bf16 `[1, rows, 256]` with
`rows > 0`, it calls `qwen35A3BRowOwnedRoute(probabilities, rows: rows)`
(the existing decode row-owned tournament kernel) instead of
`qwen35A3BStockRoute(probabilities, topK: 8, normalize: true)`. Other shapes
and dtypes fall back to the stock route. With the switch off the stock route
runs unchanged and no row-owned route code runs.

M3 Ultra lab (existing row-owned kernel vs stock `argPartition` route on
random and tied bf16 probability rows): exact ids, order and normalized score
bits at rows 33, 300 and 2,048; router stage 1.10–1.45x faster across lab
runs (about 0.03–0.09 ms per router stage at rows 64–2,048, 0.3 ms class
per layer). The end-to-end prefill stages remain dominated by the expert
gather QMMs. M5 qualification: unrun.
