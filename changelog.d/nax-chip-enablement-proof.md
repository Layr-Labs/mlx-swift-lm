Add an opt-in per-chip proof gate for NAX/M5 kernels. `DARKBLOOM_NAX_CHIP_ENABLEMENT=1`
requires a valid qualification record in `DARKBLOOM_NAX_PROOF_LEDGER` for the exact
GPU architecture (`applegpu_gNN<variant>`) and OS major, kernel and model type; unknown
chips, missing/invalid ledgers and unproven kernels fall back to the parent path.
Unset (default) keeps every parent predicate unchanged. Includes `NAXKernelEnablement`,
`nax-proof-probe` (offline report, ledger validation, template, `--require-proof`) and
CPU unit tests; M5 hardware proof runs remain UNRUN until an assigned T3-HW lane runs them.
