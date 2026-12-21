Add an opt-in per-chip proof gate for NAX/M5 kernels. `DARKBLOOM_NAX_CHIP_ENABLEMENT=1`
requires a valid qualification record in `DARKBLOOM_NAX_PROOF_LEDGER` for the exact
GPU architecture (`applegpu_gNN<variant>`), OS major, kernel and the kernel's full
registered model scope; unknown chips, missing/invalid ledgers, partial model scopes
and unproven kernels fall back to the parent path. Unset (default) keeps every parent
predicate unchanged. The probe reports parent switch/hardware fallback in
`effectiveEnabled`. Includes `NAXKernelEnablement`, `nax-proof-probe` (offline report,
file-only ledger validation, unqualified template, `--require-proof`) and CPU unit tests;
M5 hardware proof runs remain UNRUN until an assigned T3-HW lane runs them.
