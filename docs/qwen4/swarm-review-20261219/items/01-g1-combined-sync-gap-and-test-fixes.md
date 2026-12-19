# Item 1 — G1 combined 9f0a7789 sync-gap fix + test-only expectation fixes

**Reviewed patches:**

- `patches/g1-combined-9f0a7789/combined-9f0a7789-sync-gap-fix.patch` — SHA-256
  `39f7cdf54904f761760c72d1043eebd25f45c8ace41ee7cfe1ab2b0f40a4950d` (1 file, 2 hunks, +7/−2 in
  `Libraries/MLXLLM/Models/Qwen4ExpMTP.swift`; project-root path shown as
  `libs/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4ExpMTP.swift`; base file SHA-256 `920d82b2…` ->
  patched `1fea30eb…`; base combined `9f0a7789` fresh tree only).
- `patches/g1-combined-9f0a7789/combined-9f0a7789-prefoldtest-compile-fix.patch` — SHA-256
  `f831346fcbf604a1f6bcf9c279c836fa3e14437e1c49a6180c1da48c7ee467a9` (1 test file:
  `Tests/MLXLMTests/Qwen4ExpMTPPrefoldTests.swift`; test-only; no product change).
- `patches/g1-combined-9f0a7789/combined-9f0a7789-lightningtest-expectation-fix.patch` — SHA-256
  `27abd59d2ab350ec692d24e5bf40aaacde9fef7d1971bf7f27005253df6093af` (1 test file:
  `Tests/MLXLMTests/Qwen4ExpLightningMTPTests.swift`; test-only; no product change).

**G7 verdicts on exact SHAs:**

- `39f7cdf5` — PASS static + compile-smoke for H0 build queue only (23:49:24Z, report
  `G1-COMBINED-SYNC-GAP-FIX-STATIC-AUDIT-2347Z.md`, SHA-256
  `d9e519677a4b09e396ad72f0ca8cd818b3c4d2dae7885596d88e20da49ec40cc`). Handoff `5687ae22…` 12/12
  OK; dry-run/temp apply `--fuzz=0` rc0 byte-match; compile-smoke rc0, log SHA-256 `44611de6…`,
  398 sources, 0 errors. Not runtime/endpoint-verified; no headline/L0/clean-MTP claim.
- `f831346f` — G7 PASS **TEST-ONLY** (prefold test patch). No product change.
- `27abd59d` — G7 PASS **TEST-ONLY** (G7 00:56Z verdict; patched
  `Qwen4ExpLightningMTPTests.swift` SHA `207c40a7…`, handoff `8288b07e…` 9/9 hashes verified; test
  expectation 7/6 + raw `"6"==6` + invalid cases; product `39f7cdf5` file `1fea30eb…` unchanged).
  Both test-only verdicts are recorded in the updated G7 manifest SHA-256
  `79ee7003c3c02a47da65764839783c52aafb3ca9fb992646c267324bb561897a`. **Test-only PASS is not
  evidence that the suites ran or passed**; targeted suites and locked cohort-OFF proof remain
  pending (v2 triage: metallib path + stale Lightning expectations).

**SDK scope (this repository):** all three patches contain only SDK files and use project-root
relative `libs/mlx-swift-lm/...` paths. SDK files: `Libraries/MLXLLM/Models/Qwen4ExpMTP.swift`,
`Tests/MLXLMTests/Qwen4ExpMTPPrefoldTests.swift`, `Tests/MLXLMTests/Qwen4ExpLightningMTPTests.swift`.
They do not apply as-is at SDK repo root; stripping the `libs/mlx-swift-lm/` prefix produces a new
patch SHA that requires G7 re-audit before claiming G7 review. No provider/root-doc files are in
these three patches. Base: lab combined `9f0a7789` fresh tree only; not public SDK `main`.

**PR label:** G7 static + compile-smoke only for product `39f7cdf5`; prefold and Lightning patches
are test-only PASS; H0 build PASS for the combined product patch, targeted suites running/pending;
no runtime/clean-cell/headline/L0 claim.

## Problem

Combined binary `9f0a7789` contains the W7D version of the `MTP_FULLSEQ_SDPA` cohort/prefold
mechanisms. It lacks the guarded `syncOffset` before the second `prefoldVerifyWindows` harvest
loop (combined base line 4311) and clears `directOffsetNeedsSync = false` unconditionally in the
trim rollback loop (line 4507). G7 ruled the combined `MTP_FULLSEQ_SDPA=ON`/cohort arms HOLD
(correctness/race risk) and the unconditional rollback write violates OFF purity. All combined
cells are HOLD-affected screening-only until this fix is built and verified. Two test-only
patches separately repair prefold-test compile expectations and stale Lightning MTP test
expectations identified during the test triage.

## Change and switches (default OFF)

- Sync-gap hunk 1: before the second harvest loop in `prefoldVerifyWindows`, add
  `if Qwen4ExpMTPFullSeqSDPA.modeEnabled { Qwen4ExpMTPFullSeqSDPA.syncOffset(layer) }`.
- Sync-gap hunk 2: gate `(row as? CBv2FullSequenceKV)?.directOffsetNeedsSync = false` under the
  same `modeEnabled` check.
- Uses existing strict parser `DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA` (unset/0/false/off/no => OFF).
  No new keys or defaults. When OFF neither new operation runs; no allocation, warm-up, precheck
  or logging; rollback restores the base file byte-for-byte (`920d82b2…`). Mirrors canonical G1
  `0b81e1df` lines 4261/4458.
- Prefold test-only patch updates `Qwen4ExpMTPPrefoldTests.swift` expectations without touching
  product code.
- Lightning test-only patch updates `Qwen4ExpLightningMTPTests.swift` expectations to 7/6, raw
  `"6"==6`, and invalid cases; no product change.

## Tests, builds and pinned evidence

- G7 product static + compile-smoke PASS (398 sources rc0, log `44611de6…`); G9 H0 build PASS
  **2026-12-19T00:22:43Z** (`G1_COMBINED_SYNC_GAP_BUILD_OK`), elapsed 989.17 s; binary SHA-256
  `426ea3387d7ddd175d282de0ed4494b8196664d50ffbed0b8532ca4f9ec34643` (186,224,712 B); tree
  `wave7-combined-g1syncgap`; base file `920d82b2…`/patched `1fea30eb…`; build log SHA-256
  `391a873d182222c27585e0955945d534650fa8eb92e4bc90350c4b1577963b40`; pins
  `g1syncgap-build-pins.txt`; Swift-only patch, so deploy keeps parent metallib `4e0909f6…` and
  profile `962ad157…` (built bundle metallib `52f1033d…` not deployed). Source: G9 pins + W12H
  00:24Z update; build evidence, not runtime evidence.
- Test-only patches: G7 PASS TEST-ONLY only; **no suite execution is claimed here**. G1 targeted
  tests started 00:22:56Z (10 runs; W7DPurity OFF, MTPPrefold OFF/ON, LightningMTP, ContextCopy,
  CBv2 MTP smoke/parity/accounting, RowBudget, HoldCap). Status at 00:25Z: running, not finished;
  v2 triage identified a metallib path issue and stale Lightning expectations, with separate
  test-only fixes prefold `f831346f` and Lightning `27abd59d`. Pending: locked OFF canonical
  `92c2ec52` parity with provider-env-observed ABSENT cohort/FULLSEQ/width keys; ON-arm repeated
  cohort parity; strict accounting; lock/quietness; global targeted suites.

## Before / After (label: static/compile-smoke audited; H0 build; runtime pending)

| Aspect | Before (combined `9f0a7789`) | After (`39f7cdf5`) | Label |
|---|---|---|---|
| Second prefold harvest sync (`MTP_FULLSEQ_SDPA` ON/cohort) | No guarded `syncOffset` before harvest | Gated `syncOffset` added | G7 static + compile-smoke PASS |
| Rollback clear `directOffsetNeedsSync` | Cleared unconditionally (leaks under OFF) | Cleared only when `modeEnabled` | G7 static PASS |
| Default-OFF behavior | Parent | No new code runs; base file restored | Static OFF-purity audited |
| Test expectations (prefold / Lightning) | Prefold compile expectations / stale Lightning 7/6, raw "6", invalid cases | Test-only patches `f831346f` / `27abd59d`; no product change | G7 PASS TEST-ONLY; suites not yet evidenced |
| H0 build | No fix binary | BUILD_RC=0 00:22:43Z, binary `426ea338…` | Build evidence |
| Runtime parity/clean cells | Combined cells HOLD-affected screening only | No clean cells yet | Pending |

## Known HOLDs and risks

- Not runtime/endpoint-verified; targeted tests not yet complete at this write.
- Test-only patches do not prove suites pass; global targeted suites + locked cohort-OFF proof
  remain pending.
- Clean combined-cell claims remain blocked until locked cohort-OFF parity and ON-arm proof pass;
  do not enable `MTP_FULLSEQ_SDPA` broadly.
- No QSA log change (log-only difference noted by G7, out of scope).

## Rollback

Leave `DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA` unset (OFF). No new keys/defaults; OFF executes none of
the new code; reverting the patch restores base file SHA-256 `920d82b2…` byte-for-byte. Test-only
patches can be reverted independently without product effect.

## Target status

Correctness prerequisite for clean combined cells. No performance target claimed or met; no
headline/L0.
