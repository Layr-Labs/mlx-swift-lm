# Qwen4-Swarm SDK reviewed progress — 2026-12-19

**Publication package for G7-reviewed Qwen4-Swarm progress relevant to the MLX Swift LM SDK. This
PR adds documentation and exact reviewed patch bytes only.** It does not apply any patch to
product code, changes no defaults, touches no production flags or weights, and contains no
binaries, weights, secrets, tokens, discovery files, env receipts or raw evidence logs.

> **Global review label (G7):** G7 review applies to these exact full patch SHAs only; not
> runtime/endpoint-verified, not default-enabled, no headline/L0/clean-MTP claim; pending gates
> listed. Any SDK subset, path-stripped or rebased patch produces a new SHA and requires G7
> re-audit before any PR body calls it G7-reviewed.

## Target status

Owner hard targets (2026-12-18): M5 Ultra **3 concurrent at all contexts up to 300K, hard minimum
250 tok/s per stream decode (ideally ≥750 agg)**; M5 Max single-stream minimum **250 tok/s** with
the same baseline requirements (production weights/flags/streaming/parity); also zero scenarios
<150 tok/s, taper ≤5% at 300K and flat through ≥50K, realistic code/prose/math, plain and MTP,
endpoint-proven.

**None of the targets is met by the reviewed evidence in this package.** All runtime evidence is
screening/HOLD-affected only; static-only patches are unbuilt/unrun; no item supports clean-MTP,
headline, L0 or endpoint-qualified claims. See `items/10-supporting-screening-evidence.md` for
the supporting tables and `items/` for per-item status.

| Target | Best reviewed evidence (all screening/lab unless noted) | Status |
|---|---|---|
| Ultra 3-conc ≥250 tok/s/stream at all contexts up to 300K | W12A/W11C screening 4K–16K dec mean max 138.9/min 136.1; W13A best per-stream min during overlap 116.9 (4K), 96.97 (16K), 64.21 (50K), 27.2 (300K); best single stream 187.80; best agg 343.15 | **Unmet** |
| Ultra 3-conc agg ≥750 | Best screening agg 343.15 (W13A); W9F PF3 scheduler-only agg 418–420 (every stream <150/<200) | **Unmet** |
| M5 Max single-stream ≥250 | W12C H1 screening: MTP fixed-D3 max 197.44 cold (4K code), 0/19 ≥250, 13/19 <150; plain 20/20 <150, max 114.07 cold / 62.03 hot | **Unmet** |
| Zero scenarios <150 | Plain 300K 119–120 (W12D); 3-conc 300K streams ~27; plain base5 131K–300K 137.5–148.9; W12C plain 20/20 <150, 13/19 MTP <150 | **Unmet** |
| Taper ≤5% at 300K, flat ≥50K | W12D MTP 300K 218–239 vs 4K 284 → −20 to −23%; W13C code 4K→300K −18.0%, prose −10.6%, math −13.3%; W13A H3 4K→300K mean −38.7%; W12C code cold −70.4% | **Unmet** |
| Clean-MTP / endpoint-proven / L0 / headline | All runtime datasets HOLD-affected or lab screening; static-only patches unbuilt | **None** |

## Review authority

G7 (IMP-1995) consolidated PR-readiness review manifest, 2026-12-19T00:22–00:23Z, updated
00:56Z, SHA-256 `79ee7003c3c02a47da65764839783c52aafb3ca9fb992646c267324bb561897a` (the update
adds G1 test-only verdicts; the earlier manifest SHA cited in Layr-Labs/d-inference#3070 was
`80a9cd51…`; reviewed full patch bytes are unchanged). G7 SDK PR applicability guidance 00:55Z,
SHA-256 `522fc40d3c3e48052f71993b14b82f1a551cb18b8741c5dbcce2c0c90863a89f`, directs this
package to stay **docs/handoff-only with exact reviewed patch bytes** and not publish an applied
branch from combined `9f0a7789` SDK source. The exact full patch SHAs below are the only code SHAs
approved for publication here. Any different rebased, SDK-subset or path-stripped SHA requires G7
re-audit before publication. The files under `patches/` are byte-for-byte copies of the reviewed
patch artifacts; `patches/SHA256SUMS` verifies all 17.

| # | Item | Exact G7-reviewed patch SHA-256 | G7 verdict on exact SHA | G7 report SHA-256 | Details |
|---|---|---|---|---|---|
| 1 | G1 combined 9f0a7789 sync-gap fix | `39f7cdf54904f761760c72d1043eebd25f45c8ace41ee7cfe1ab2b0f40a4950d` | PASS static + compile-smoke for H0 build queue only | `d9e519677a4b09e396ad72f0ca8cd818b3c4d2dae7885596d88e20da49ec40cc` | `items/01-g1-combined-sync-gap-and-test-fixes.md` |
| 1 | G1 prefold test-only fix | `f831346fcbf604a1f6bcf9c279c836fa3e14437e1c49a6180c1da48c7ee467a9` | PASS **TEST-ONLY** | Manifest `79ee7003…` (00:56Z) | `items/01-g1-combined-sync-gap-and-test-fixes.md` |
| 1 | G1 Lightning test-only expectation fix | `27abd59d2ab350ec692d24e5bf40aaacde9fef7d1971bf7f27005253df6093af` | PASS **TEST-ONLY** (patched test `207c40a7…`; handoff `8288b07e…` 9/9; product `39f7cdf5` file `1fea30eb…` unchanged) | Manifest `79ee7003…` (00:56Z) | `items/01-g1-combined-sync-gap-and-test-fixes.md` |
| 2 | W11C build-fix scheduler policy | `b34618155dd0ea015dff35dd93f712b676c1a86b2c338211441306aeb2a4e822` | PASS static default-OFF; 29/29 H2/H3 cells HOLD-affected screening-only PASS | `b919030161d4ab5872272e47cf7e813690feb2891694b84e5931d573f9fb3d5b`, `589f2f5c0da8fc2d44b2c5ff3459c5fbed0618af44f8ca737059e3534e594f46` | `items/02-w11c-prefill-decode-policy.md` |
| 3 | W12A rebased combined (W11C+W9F+W8D) | `ba3f790171233a7badd347be8a621030b5f4562570f271e89581eab076f60745` | PASS static with compile gate (targeted tests pending) | `4ff2cefd83b1a70de6ff1c6415e6203c65ab795b84ef9efdd94cd292cd65cd8f` | `items/03-w12a-combined.md` |
| 4 | W12K 01+02 QSA follow-ups (03 held/excluded) | `4ef1bb6fd751e5bd52d70c00363791b8d3df0b371b2e285e9e6890744ed5eb1c` | PASS screening-only / static-equivalence; 03 FAILED/HOLD-DROP | `e763421dfa0be69d2676a99b249076d4b1b2c4932014d7315bc45d75eecea13d`, `e861717aa7b5277c5fdc188327f5c703f3749ce8f5cad87da61df24801a7d8df` | `items/04-w12k-qsa-followups.md` |
| 5 | W13G rev2 P0 prefill branch ports | `4f227b457238df60ff4ee4e49ba2888d1fda5a68bc348c3804423aaabf48bac8` (00-all); `a8f79564503292b82386e392c27d8286de4db199bf45ca893be56a433dbf2130`, `58db6248bf2348cdcfe87338a7f253d2da510a35c6c53d9ffef57577a34e3f3a`, `67f0aadbd2aa94909fc15a6024abd388a5e780f212cfaa725d6686770e0263b0`, `49bc813c704106443e7565d1f9dd0c804a7b61ef645109f6b1d16c3997ec2fae`, `27f89fa6a960d6993ba5517a66c967e7e69f021e2f57868388cbc8e54c562fb6` (01–05) | PASS rev2 static default-OFF/scope/memory-guard/tests for H0 build queue | `3462fe3a7252e9a0869ccba4a85f9eb851663fa77063388615cc9761fe501ec9` | `items/05-w13g-prefill-levers.md` |
| 6 | GDN-6 / W8C requant SDK library patch (frozen) | `5e30cdc42f939a29057def1ea1bcdcd31e8dfcefa1b44180c6b4abe1a1c8c214` (lib; provider `624b39cc…` and rootdocs `c60f4d2a…` in Layr-Labs/d-inference#3070) | PASS static-only on frozen SHAs; **mechanism hard gate FAIL/NO-GO reported 00:27Z** | `f3b495b314478cc2e8abde1e5d0226af1a31a3c4900cd378f60e97933c469299`, `091385c3b786207d6f7332d2bfdd3a98e7697551ff566d1fdabd3d4317db6f24` | `items/06-gdn6-w8c-requant.md` |
| 7 | P1 merged plain stack + buildfix | `e142cc48992a11744acb8d11887c468f8ef31a6d213ed048fd88de006f2a0989` + `d1ba9992fa736f680685baf6657fa155e1867266a0874bc9bd2dc8aa3ba74975` | PASS static on corrected P1 for H0 compile/build queue only under Lead scalar-fix compile-smoke waiver | `0e11a8e2af26951e0e9ae6d37cd352571052851a2d7ee11e5a1931b4e12c6548` | `items/07-p1-merged-plain-stack.md` |
| 8 | W13F M5 Max g17s fastpath | `4bdedaf2c7185859f40b05f48e1ef1bd376d8db60968bb2446ca5be5fb514b03` | PASS static default-OFF/scope/tests for G9 build queue only | `3d51e7208b807b3b0817809fe139b37c85c75596bac650ef4af5a59df4097f45` | `items/08-w13f-g17s-fastpath.md` |
| 9 | d1a018a canonical default-OFF port | `0b81e1df889d1cbc203b348101cea2c639d35a2b2765bcf136219faff11c71df` | PASS static default-OFF for fresh frozen canonical Wave6 H0 build/test only | `190a5b4f4790f1341c5753074fd45bffb402d124ffd557a087066872ee74e3b6` | `items/09-d1a018a-canonical-port.md` |

Supporting screening evidence (not PR code items): `items/10-supporting-screening-evidence.md`.
The full provider-side record and auxiliary GDN-6 provider/rootdocs patches are in public draft PR
Layr-Labs/d-inference#3070.

## What this PR adds and why one SDK progress PR

- `README.md` — this overview, review authority, target scorecard, SDK file map, exclusions,
  sanitization and validation.
- `items/` — per-item Problem, SDK scope, Change/switches (default OFF), G7 verdict, pinned
  evidence, Before/After tables (labeled screening/static), HOLDs/risks, Rollback and Target
  status.
- `patches/` — exact G7-reviewed full patch files plus `SHA256SUMS`; no patch is applied to
  product code in this PR.

This PR stays documentation-and-patch-only per the G7 SDK applicability guidance (00:55Z and
00:56Z): the reviewed patches were authored against a lab review baseline that is **not** in the
public SDK repository (`Layr-Labs/mlx-swift-lm` `main` at
`80b18f4238b7cd1fc797264d8df8aedfde8141ae`; public branch
`feat/w2-77-mlx-allocator-governor-20261216` at `a3a104ad` also lacks the Wave6/W7 combined
baseline). Combined-family patches use lab combined `9f0a7789` (provider base line `57df1f8f4d`
plus SDK `a3a104ad` plus Wave6/W7 combined
`9f0a7789d6c53d00f8ba72c51d3d3feba03eebe1996754121fd40f5c2e884e4c`); `d1a018a` is against the
frozen canonical Wave6 base `39848abf…` only; GDN-6 adds W7L Path-D on that frozen base. Applying
any patch directly to SDK `main` fails context checks; pushing an applied branch built from
combined SDK source would publish unreviewed base context; splitting SDK files or stripping the
project-root prefix changes the patch SHA and requires G7 re-audit. This single draft progress PR
carries the exact reviewed patch bytes with the SDK file map and base context, and leaves every
product path unchanged. No merge is requested.

## SDK file map and applicability

All patches under `patches/` are byte-for-byte reviewed full patches. Mixed patches include
project-root paths (`libs/mlx-swift-lm/...`) and provider/root-doc files; provider files are kept
as exact evidence only and belong to the provider repository, not the SDK. No subset or
path-stripped patch is published here.

| # | Patch group | Files total / SDK | Path root and baseline | SDK files and provider/root-doc split |
|---|---|---|---|---|
| 1 | G1 sync-gap `39f7cdf5` + prefold `f831346f` + Lightning `27abd59d` | 3 / 3 | Project-root `libs/mlx-swift-lm/...`; base combined `9f0a7789` | SDK only: `Libraries/MLXLLM/Models/Qwen4ExpMTP.swift`, `Tests/MLXLMTests/Qwen4ExpMTPPrefoldTests.swift`, `Tests/MLXLMTests/Qwen4ExpLightningMTPTests.swift` |
| 2 | W11C `b3461815` | 14 / 9 | Project-root `libs/mlx-swift-lm/...`; base combined `9f0a7789` | SDK 9 (CBv2 contracts/budget/engine/scheduler + policy tests + changelog + kill-switch docs); provider/root 5 (`EngineV2Factory+Configuration.swift`, `LaunchAgent.swift`, two forwarding tests, `docs/reference/configuration.md`) |
| 3 | W12A `ba3f7901` | 20 / 14 | Project-root `libs/mlx-swift-lm/...`; base combined `9f0a7789` | SDK 14 (Qwen4Exp/BatchedQSA, six CBv2 files, two scheduling tests + W8D test, two changelogs, kill-switch docs); provider/root 6 (factory, LaunchAgent, three forwarding tests, root configuration doc) |
| 4 | W12K `4ef1bb6f` | 6 / 6 | Project-root `libs/mlx-swift-lm/...`; base combined `9f0a7789` | SDK only: QSA/indexer/Nax/two-pass top-K + two test files; no provider/docs |
| 5 | W13G `4f227b45` (00-all) + pieces 01–05 | 17 / 14 | Project-root `libs/mlx-swift-lm/...`; base combined `9f0a7789` | SDK 14 (nine Qwen4Exp prefill files, `CBv2Qwen4CausalSoftmax.swift`, `PagedLayerCache.swift`, gate parser test, changelog, kill-switch docs); provider/root 3 (`LaunchAgent.swift`, `KillSwitchForwardingTests.swift`, `docs/reference/configuration.md`) |
| 6 | GDN-6 / W8C library `5e30cdc4` — **STOPPED / NO-GO** | 4 / 4 | SDK-root relative; frozen canonical Wave6 `39848abf…` + W7L Path-D | SDK only: `Libraries/MLXLLM/Models/Qwen4Exp.swift`, `Libraries/MLXLLM/Models/Qwen4ExpWeightRequant.swift`, `changelog.d/w8c-gdn-weight-requant.md`, `docs/qwen4-kill-switches.md`. Provider `624b39cc` and rootdocs `c60f4d2a` are in Layr-Labs/d-inference#3070 |
| 7 | P1 `e142cc48` + buildfix `d1ba9992` | 27 / 22 + 1 / 1 | Project-root `libs/mlx-swift-lm/...`; base combined `9f0a7789` | SDK 22 (nine Qwen4Exp/W7F model files, `CBv2Qwen4Gathered.swift`, `LayerCacheV2.swift`, `PagedLayerCache.swift`, five test files, four changelogs, kill-switch docs) + buildfix 1 SDK file (`Qwen4ExpQSA.swift`); provider/root 5 (LaunchAgent, three forwarding tests, root configuration doc) |
| 8 | W13F `4bdedaf2` | 12 / 6 | Project-root `libs/mlx-swift-lm/...`; base combined `9f0a7789` | SDK 6 (`Qwen4ExpDecodeSelector.swift`, `CBv2Qwen4Gathered.swift`, `Qwen4ExpInexactOptIn.swift`, G17S test, SDK changelog, kill-switch docs); provider/root 6 (`LaunchAgent.swift`, forwarding test, root changelog, architecture/configuration/model support docs) |
| 9 | d1a018a `0b81e1df` | 7 / 7 | SDK-root relative; fresh frozen canonical Wave6 `39848abf…` only (never combined/W7D) | SDK only: four draft/depth/QMV/MTP/PlaneHead files, `PagedDirectVectorSDPA.swift`, `FullSequenceKV.swift`, `Qwen4ExpD1A018APurityTests.swift` |

Per-item files list the exact SDK paths and full context. Mixing provider and SDK files in one
exact patch is preserved as evidence; do not apply a mixed patch as-is in this SDK repo.

## Base and provenance

- PR branch base: `Layr-Labs/mlx-swift-lm` `main` at
  `80b18f4238b7cd1fc797264d8df8aedfde8141ae` (public fork of `ml-explore/mlx-swift-lm`).
- Review manifest base and per-patch bases: see `items/` for each patch's exact base tree and
  pinned file SHA-256 (`920d82b2…` -> `1fea30eb…` for the G1 product hunk file, etc.).
- Public SDK `main` and `feat/w2-77` do not carry the combined Wave6/W7 lab baseline; SDK-root
  relative d1a018a targets fresh frozen canonical Wave6 only, and GDN-6 adds W7L Path-D on frozen
  Wave6 and is STOPPED.
- All review verdicts are static/offline or screening-only. No endpoint/runtime/headline/L0
  qualification exists for any item.

## Do not publish as PASS / excluded failed or superseded SHAs

These were **not** copied into `patches/` and must not be cited as PASS:

- W12K patch 03 `GDN_SPLIT_QUARTERS` `a85f879f22e3f8edeb54ac143891fb4b9b2a55fd41c2928e7cab40dbab37e4a4`
  — GPU bit-exact test failed (1-ulp bf16 geometry non-associativity); HOLD-DROP, excluded.
- P1 original `b977b901…` — compile-failed; PASS rescinded.
- W11C original `b3930cdd…` — compile-failed; superseded by `b3461815…`.
- W12A original `c1637b55…` — HOLD; superseded by `ba3f7901…`.
- W13G rev1 `099186be…`/`02526bb7…` — HOLD; superseded by rev2 SHAs.
- W13F `cff0f585…` — superseded by `4bdedaf2…`.
- W8C `bf3447b0…`/`1a5d21b8…` — superseded by frozen `5e30cdc4…`/`624b39cc…`/`c60f4d2a…`.
- P1 follow-up `e2aade48…` — not in the P1 build SHA; not published here.

## Sanitization

- No secrets, tokens, API keys, local bearer discovery files, env receipts, private weights,
  build binaries, raw logs, external IPs or internal hostnames are included or referenced.
- Only code diffs (patch files), docs and sanitized summary tables are present. Lab lanes are
  identified only by neutral labels (H0–H4); machine usernames, paths and hostnames are omitted.
- Patch files were scanned for secret/path patterns; only benign Swift log interpolation strings
  (`token=\(...)`) appear. Local operators should verify `patches/SHA256SUMS` before use.

## Validation performed for this PR

- `shasum -a 256 -c patches/SHA256SUMS` — 17/17 OK (all patch bytes match G7-reviewed full SHAs).
- G7 manifest file SHA-256 verified as
  `79ee7003c3c02a47da65764839783c52aafb3ca9fb992646c267324bb561897a`; G7 SDK guidance verified as
  `522fc40d3c3e48052f71993b14b82f1a551cb18b8741c5dbcce2c0c90863a89f`.
- New paths are covered by the existing `fork.yaml` `docs/qwen4/**` glob; no `fork.yaml` change
  was needed. See PR notes for the local fork-diff and docs checks.
- No Swift builds, tests, GPU cells or runtime claims are made by this PR: the patches are not
  applied here; build/test evidence is cited from pinned G9/W12G/W13 reports above. No Swift
  files changed, so Swift format/unit-test checks are not exercised by this PR.
- Every commit is signed and verified on GitHub; docs/handoff-only additions, exact reviewed patch
  bytes preserved.

## Known HOLDs and next gates (summary)

- All runtime evidence is screening/HOLD-affected; combined `9f0a7789` cells carry cohort env
  `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=5` (and variants); clean reruns require G1 `39f7cdf5`
  built + locked cohort-OFF provider-env-observed proof.
- G1: static/compile-smoke PASS + H0 build PASS; prefold `f831346f` and Lightning `27abd59d` are
  G7 PASS TEST-ONLY, not evidence suites ran; targeted suites running and locked
  parity/accounting/quietness pending.
- W11C: targeted tests pass; clean combined fix + canonical runner SHA preservation pending.
- W12A: 8-suite targeted tests pending; no clean cells.
- W12K: rebuild without 03 + formal TEST_RC=0 after P1; M5 NAX ScoreHist unit test; production
  parity + numeric L1 + forwarding/docs/cache identity pending.
- W13G: unbuilt; H0 build/tests, locked GPU parity/TTFT, numeric L1 ≥32,768 or production proof,
  cache/default-OFF rollback ruling, panels memory guard pending.
- GDN-6: **STOPPED at mechanism hard gate FAIL/NO-GO** (reported 00:27Z, two H4 runs); no
  Stage-1/full L1; G7/Lead recording pending; reopen only with new kernel work/brief.
- P1: unbuilt; tests/compile gate, M=7 follow-up, numeric L1/bit parity, pooled fence, locked
  OFF/ON pending.
- W13F: unbuilt; kernel bit-identical proof + endpoint parity + L1 fallback; H1 only after owner
  quiesce/unlock.
- d1a018a: unbuilt; fresh frozen canonical Wave6 only; never stacked on combined; combined
  `MTP_FULLSEQ_SDPA` ON/cohort HOLD fixed separately by G1 `39f7cdf5`.

## Engagement with G7/G9/W12H/Herdy

- G7 provided the consolidated PR-readiness manifest, the 00:55Z SDK applicability guidance and
  the 00:56Z Lightning test-only verdict; this package uses those labels as authority. G7
  provided no SDK repo push or applied code branch, per its guidance.
- G9/W12H supplied build pins and test status (G1 sync-gap build PASS 00:22:43Z, tests running;
  W12A tests queued; W13G/d1a018a/W13F/P1 pending).
- W12H confirmed sanitized inventory and no secrets/weights in the bundle; W12H/Herdy did not open
  PRs, push or merge. Provider-side auxiliary patches and full evidence record are in public draft
  PR Layr-Labs/d-inference#3070.
