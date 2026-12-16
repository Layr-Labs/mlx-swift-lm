# Qwen4 context-copy drafter: qualification harness and runbook

> Last updated: 2026-12-16

Status: **harness and runbook only; no real-model measurement has been run.**
`Qwen4ExpMTPContextCopy` is already default-on for `qwen4_moe` targets in the
SDK, and its acceptance and speed are unmeasured. This page records the
implementation and guards as of base `feat/w6-mega-mlx-overhaul-20261216`
(`5db148fc4c9c3dd30a05aa94f416bac548a2b543`), defines the minimal paired ABBA
measurement, and documents `scripts/bench-qwen4-context-copy.py`. It changes no
production behavior, default or switch.

## Current implementation and scope gate

| Concern | Contract | Source |
|---|---|---|
| Drafter | 3-gram index over committed host tokens; longest backward match up to 64 tokens over the 32 newest occurrences of the tail's 3-gram; proposes the tokens that followed the earlier match. Enters at a 12-token match, copies at least 2 tokens, up to the caller's limit. Four copied rounds with zero accepted drafts pause copy for 8 proposals. Pure `propose`; `record` is idempotent at a position, ignores gaps, and rebuilds on a changed token. Under `.exact` acceptance (the built-in default for every model; `DefaultSamplerV2` keys draws per output index), target verification reproduces plain MTP-off tokens exactly for greedy and fixed-seed sampled rows (`CBv2QwenMTPIntegrationTests.targetPrefixExactness` asserts greedy and temp 0.7/topP 0.9/topK 8 seed 42); only `.typical` acceptance is non-exact (greedy rows still accept exactly under either rule). | `Libraries/MLXLLM/Models/Qwen4ExpMTPContextCopy.swift:20-132`; `DefaultSamplerV2.swift:364-368`; `CBv2QwenMTPIntegrationTests.swift:2188-2232` |
| Default and switch | `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY` is parsed by `parseSwitch` (trim/lowercase: `1/true/yes/on` = true, `0/false/no/off` = false, unset/blank/garbage = nil). `usesContextCopy = override ?? isMoETarget(modelType:)` and `isMoETarget` is `hasPrefix("qwen4_moe")`. Unset: **on for `qwen4_moe`/`qwen4_moe_text`**, off for Flash-Next (`qwen4_exp*`). An on/off word forces every Qwen4 target. Read once per process (`static let`); each arm needs a fresh process. Not part of `prefixCheckpointCodecID`, so cache identity does not distinguish the arms. | `Libraries/MLXLLM/Models/Qwen4ExpMTP.swift:1275-1287, 2139-2157`; `Qwen4ExpMTP+PrefixCheckpoint.swift:45-51` |
| Draft cap | `qwen4_moe*` targets cap a round at 3 draft tokens (`qwen4MoEMaximumDraftTokens`); Flash-Next/default is 4; `DARKBLOOM_QWEN_MTP_MAX_DRAFT=1...5` overrides. `copiedDraftCount` takes `min(limit, maximumDraftTokens)`. | `Qwen4ExpMTP.swift:1037-1069, 2127-2132` |
| Depth policy | `CBv2MTPRoundDriver.marginalDepth` asks `copiedDraftDepth` first; a non-nil copied count becomes the round depth (bounded by offered depth, remaining tokens and verification limit), bypasses the cost curve/probe, and records `controllerFallbacks["context_copy"]`. The path only runs when the controller offers depth > 0 (`usesMarginalPolicy`, non-exploration). For B>1, `batchMarginalDepth` never calls `copiedDraftDepth`; copy only changes acceptance at batch, not depth. | `Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/CBv2MTPRoundDriver.swift:1014-1081, 1130-1177`; `EngineLoopV2+MTPPlanning.swift:398-424` |
| Hooks | Host tokens are observed at prefill, decode and verify (`observeCommittedHostTokens`) and recorded into the copy index. `prepareRoundCopyIfNeeded` runs at the first draft step (and row step in cohorts); copied tokens are emitted directly with no head chain; finalize reports `observe(accepted:)`. Discarded rounds do not call `observe`. | `Qwen4ExpMTP.swift:2116-2137, 2190-2201, 2344-2380, 2414-2423, 2458-2466, 2903-2905, 2946-2959`; `EngineLoopV2+MTPExecution.swift:182-219, 814-831`; `EngineLoopV2+MTPFinalize.swift:607-628, 706-727` |
| Cost accounting | A round with a pending copy proposal is excluded from prefill/cost samples unless `DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES=1` (default false). Copied rounds still contribute to `rounds`, `proposedTokens`, `acceptedTokens` and `emittedTokens`, but do not train request acceptance (`observeRequestAcceptance` skipped). | `Qwen4ExpMTP.swift:923-938, 2144-2150`; `EngineLoopV2+MTPFinalize.swift:711-727`; `EngineLoopV2+MTPExecution.swift:829-831` |
| Admission state | `stateAllocationSpecs(contextCopy: true)` declares 160 bytes/token (`contextCopyBytesPerToken`) for the host index. The legacy `stateBytesPerToken` fallback and `materializedBytes` do not include it. | `Qwen4ExpMTP.swift:1317-1326, 1641, 1695-1757` |
| Provider forwarding | `d-inference` registers the switch as `.zero`, `onByDefault: false`, non-capacity: an installed LaunchAgent forwards only exact `0` (the parent path, keeping reviewed serving profiles); an explicit `1` or `unset` default is a foreground benchmark/env posture. | `d-inference provider-swift/Sources/ProviderCore/Config/Qwen4KillSwitches.swift`; `LaunchAgent.swift`; `docs/reference/configuration.md` |
| Existing tests | Logic and miniature-model tests only, no real-model acceptance or speed test: `Tests/MLXLMTests/Qwen4ExpMTPContextCopyTests.swift` (proposal, threshold, gaps/idempotence, pause, tiny `qwen4_moe_text` assistant drafts copy with cap 3, `qwen4_exp_text` keeps the head chain), `CBv2QwenMTPIntegrationTests.swift` (`copiedDraftsSetTheRoundDepth`), `Qwen4ExpMTPPrefoldTests.swift` (`cohortChainedStepsFollowEachRowsContextCopy`), `Qwen4ExpMTPStateSpecsTests.swift` (160 B/token spec), provider `Qwen4KillSwitchesTests.swift`. | `Tests/MLXLMTests/` |

### Static findings to watch during measurement (not fixed here)

These come from source review at the base above; none changes committed tokens
under `.exact` acceptance (the default). `.typical` acceptance is non-exact and
does not guarantee token parity for sampled rows.

1. **Prefix restore drops copy history — confirmed on the production warm
   restore path.** `snapshotRequestState` saves caches, backlog and frontiers,
   not the copy index; `restoreRequestState` creates an empty
   `Qwen4ExpMTPContextCopy` and resets `maximumHostToken`. Production prefix
   checkpoint warm restore (`restorePrefixCheckpoint` -> `makeRequestState()`)
   goes through this path; the snapshot/restore methods themselves have no
   other production callers. `record` drops positions beyond the recorded
   count, so tokens observed at an absolute position > 0 after a restore are
   not indexed. A restored-prefix request therefore silently runs without
   context-copy drafts (tokens unchanged, speed policy reset). Fix separately
   (persist/rebuild the copy state on checkpoint restore/snapshot) with a
   snapshot/restore test; measure cold requests first and warm restored
   prefixes after the fix. Cold-only gains cannot justify default-on.
2. **Pause advances only when a draft round starts (scope-limited).**
   `notePausedProposal` runs from `prepareRoundCopyIfNeeded`; depth-0 plain
   spans do not decrement the 8-proposal quiet window. No copy runs while
   paused either way, so no behavioral defect; at most the pause lasts a
   little longer than intended.
3. **Control tokens are indexed for copy (not a defect).**
   `observeCommittedHostTokens` filters control tokens for
   `maximumHostToken` only; a repeated control sequence can propose drafts,
   but the target verifies every token, so correctness is unchanged and the
   cost is bounded wasted draft work.
4. **Admission under-pricing outside the default posture (P3).** With
   `DARKBLOOM_QWEN4_MTP_STATE_SPECS=0` or context copy forced on for
   Flash-Next, the 160 B/token copy index is not in `stateBytesPerToken`.
5. **B>1 and policy interactions.** `marginalDepth` is per row and batch depth
   takes the minimum, but `batchMarginalDepth` never calls
   `copiedDraftDepth`, so B>1 context copy does not pick depth from copy
   (fixed-depth configurations likewise); it only changes acceptance there.
   `hasPendingPrefillForCostAccounting` calls `propose` on cost checks:
   bounded at 32 candidates x 64 tokens and pure, but it is host work per
   check.
6. **21-bit 3-gram key packing.** Keys alias if a token id reaches 2,097,152;
   current Qwen4 ids (below about 248,320) fit.

Acceptance wording: `.exact` acceptance is the built-in rule for every model
and is token-exact for both greedy and fixed-seed sampled rows: the target
verifies drafts and the keyed sampler (`DefaultSamplerV2.swift:364-368`, keyed
per output index) makes MTP-on == MTP-off; `CBv2QwenMTPIntegrationTests.targetPrefixExactness`
asserts this for greedy and temp 0.7/topP 0.9/topK 8 seed 42. Only `.typical`
is non-exact: greedy rows still accept exactly under either rule, but sampled
rows under `.typical` are not token-identical. The provider resolves
`[backend] mtp_acceptance*` config to `exact` by default; benchmark-only
`DARKBLOOM_MTP_ACCEPTANCE=exact|typical[:delta]` can override it, so the
harness scrubs inherited `DARKBLOOM_*` (including `DARKBLOOM_MTP_ACCEPTANCE`
and `DARKBLOOM_QWEN_MTP_MAX_DRAFT`) and records the scrubbed keys; keep the
acceptance rule identical across both arms.

## What already exists to measure it

- `d-inference` `darkbloom benchmark --runtime-generation --runtime-mtp
  --kv-backend paged --model qwen4-35b-a3b --runtime-prompt-file <file>`
  drives the production CBv2 slot with the embedded Qwen4 MTP head and prints
  a JSON report on stdout (`ProviderBenchmark/RuntimeGenerationBenchmark.swift`).
  The report carries `generatedTokens` (exact token ids), `text`,
  `finishReason`, `promptTokens`, `promptTokenCount`, `completionTokenCount`,
  `firstTokenMilliseconds`, `totalMilliseconds`, `mtpRequested`, `mtpActive`,
  `verifiedModelAggregateSHA256`, `runtimeIdentity`, and `mtpMetrics` with
  `rounds`, `proposedTokens`, `acceptedDraftTokens`, `committedTokens`,
  `acceptanceByPosition`, `conditionalAcceptance`, `depthSelections`,
  `controllerFallbacks` (including `context_copy`), `costInputs`,
  `totalRoundWallTimeNanos` and verification mode.
- Adding `--runtime-concurrency 1` uses the single-request warmed path
  (`RuntimeConcurrencyBenchmark.swift`): one warmup batch on the same prompt
  with a 32-token quota, then the measured batch; per-row `generatedTokens`,
  `firstTokenMs`,
  `decodeTokensPerSecond` and `earlyTokenMs`. Its `mtpMetrics` are cumulative
  for that cell's engine, so they include the warmup batch.
- The bench harness under `darkbloom-megaswarm/harness/bench/` covers ABBA,
  manifests, guards and output hashes, but its `decode-mtp` suite assumes a
  Gemma assistant directory and only pairs plain vs MTP; it has no
  context-copy switch arms or prompt strata. `BenchCBv2` campaign mode is
  Qwen3.5/3.6-only and does not install the Qwen4 inline assistant. Neither is
  changed here.
- Release telemetry exposes no dedicated copied-round counter other than
  `controllerFallbacks["context_copy"]` / `mtp_controller_fallbacks_total{reason="context_copy"}`
  and `mtp_rounds_total` / accepted / proposed. `DARKBLOOM_QWEN4_MTP_ROUND_LOG=1`
  prints one line per round with `copied=<bool>` and `kept=<n>` on **DEBUG**
  builds only (release refuses it); use it only as a behavior witness, never
  for speed claims.

## Harness: `scripts/bench-qwen4-context-copy.py`

Python 3 standard library only. For every prompt it runs a fresh process per
arm per ABBA position, checks exact token identity across all arms and repeats,
derives acceptance/timing metrics, and writes raw reports plus a summary.

Arms:

- `default`: `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY` unset (the shipped behavior
  for `qwen4_moe*`: context copy on).
- `off`: `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY=0` (parent head-only MTP drafter;
  provider rollback value).

The harness scrubs every inherited `DARKBLOOM_*` variable (including
`DARKBLOOM_MTP_ACCEPTANCE`, `DARKBLOOM_QWEN_MTP_MAX_DRAFT` and the copy
switch), forces `MLX_ENABLE_TF32=0` (a conflicting `--env` value is
rejected), records scrubbed keys and applied `--env`, and refuses `--env`
entries for the copy switch. The process guard inspects
`ps -axo pid=,comm=,args=`, matches only provider/oMLX executable names (not
paths containing the word, `darkbloom-work` log files, or benchmark scripts),
excludes the guard's own ancestors, and refuses to run on a match unless
`--allow-contended`; it also refuses when the shared bench lock
`$TMPDIR/darkbloom-gpu-bench.lock` is held or when `--host-lock` exists. It
wraps each command with `taskpolicy -b nice -n 19` when available.

Prompt and run validation: prompt files are resolved to absolute paths before
any `--cwd` change (so a relative `--prompt` or `--prompts-dir` is safe),
and stratum/prompt ids must match `[A-Za-z0-9][A-Za-z0-9._-]*` so
`--stratum` cannot escape `--out-dir`. Each cell records the prompt file
SHA-256 separately from the provider's prompt token hash (one never overwrites
the other). A run is valid only when the benchmark exits 0, JSON parses,
`modelID` equals `--model`, `resolvedBackend` equals `--expect-backend`
(default `paged`), `verifiedModelAggregateSHA256` is present,
`mtpRequested`/`mtpActive`/`mtpMetrics.active` are true, rounds > 0,
proposedTokens > 0, generated tokens > 0, decode TPS > 0 and TTFT > 0.
Manifest-level constancy across all parseable runs also requires identical
model id, weight hash, resolved backend, KV quantization and
`runtimeIdentity`. Failed or unparseable cells are kept as invalid records,
do not enter stats or parity comparisons, and still produce a partial summary
(exit 3) rather than discarding completed cells. The copy witness gate fails
when the default arm records zero `context_copy` rounds or the off arm records
any positive count; pass `--no-require-copy-witness` only to downgrade a zero
default-arm witness to a recorded warning.

Prompt files: `<prompts-dir>/<stratum>__<id>.txt` (UTF-8, up to 4 MiB, chat
message text; the provider applies the Qwen4 template). Suffix intake
post-processing must not be used to game copy share; use ordinary user turns.
Suggested strata (at least 20 prompts each for the full run; 4 per stratum is
a useful pilot):

| stratum | example content |
|---|---|
| `copy-quoted` | long quoted document, then ask for an edit or continuation that repeats it |
| `code-edit` | file with a repeated function body plus a patch instruction |
| `repeated-table` | repeated table/CSV/JSON schema rows to transform |
| `agentic-tool` | multi-step agentic transcript with repeated tool outputs |
| `free-text` | essay/Q&A prose; regression guard (expect near-zero copy proposals) |
| `thinking` | reasoning/notation-heavy task (if the prompt enables thinking) |

Ordering: each cycle runs `default, off, off, default` (ABBA) and odd cycles
`off, default, default, off` (BAAB). `--cycles 1` gives 4 runs per prompt.
`--max-tokens` defaults to 256 (keep within 128-512; limit is at least 16).
Sampling defaults to greedy. For fixed-seed sampled cells pass
`--bench-cmd` with the concurrency benchmark's `--runtime-temperature`,
`--runtime-top-p`, `--runtime-top-k` and seed flags; keep the exact same
command for both arms. Under `.exact` acceptance (the default) fixed-seed
sampled cells must also be token-identical across arms and repeats; see the
parity oracle below.

`--mode concurrency` (default) uses `--runtime-concurrency 1`: warmed timing
and explicit `decodeTokensPerSecond`; acceptance metrics include the warmup
batch. `--mode generation` uses the single-request report: exact per-request
MTP metrics, no warmup batch, decode TPS derived as
`(completionTokenCount - 1) / (totalMilliseconds - firstTokenMilliseconds)`.
Use concurrency for the timing decision and generation for a per-request
acceptance witness.

Self-test (no model, GPU or provider build):

```bash
python3 scripts/bench-qwen4-context-copy.py --self-test
```

It runs 80 assertions against synthetic concurrency and generation reports,
including ABBA/BAAB order, provider CLI argument order, parity, mismatch
rejection, MTP-inactive rejection, guard process matching (provider binaries vs
log paths and benchmark scripts, ancestor exclusion), env scrubbing of
inherited `DARKBLOOM_*` and MTP controls, model/backend/weight validation,
invalid-run exclusion from stats and parity, zero-copy witness gate and
downgrade, failed-cell partial summary, prompt/stratum path safety + output
confinement, relative
prompt resolution with `--cwd`, host/manifest/provenance pins, bootstrap CIs,
peak-RSS capture, host-lock and timeout handling, and privacy-filtered summary
records (actual output: `self-test OK: 80 checks passed`).

Example pilot command (once the companion provider binary and a cleared lab
config at `/path/lab-provider.toml` exist):

```bash
python3 scripts/bench-qwen4-context-copy.py \
  --prompts-dir "$WORK/prompts" \
  --out-dir "$WORK/out" \
  --darkbloom-bin "$DINF/provider-swift/.build/release/darkbloom" \
  --config "$WORK/lab-provider.toml" \
  --source-repo "$DINF" --weights-path "$WORK/weights/qwen4-35b-a3b" \
  --metallib "$WORK/metallib.metallib" \
  --model qwen4-35b-a3b --max-tokens 256 --cycles 1 \
  --mode concurrency --render-date 2026-12-16 \
  --home "$WORK/home" --host-lock "$HOME/w6-mega/.host.lock"
```

Outputs: `reports/<stratum>__<id>__<arm>__c<cycle>__<pos>.json` (raw provider
reports), `logs/`, `runs.jsonl`, `env.json` (manifest: host chip, memory,
OS, loadavg, uptime, thermal, free disk, per-run loadavg, guard status, pins
(script/source repo git SHAs, weights path, metallib SHA-256, binary/config/
script SHA-256), weights aggregate hash, `runtimeIdentity` (binary and
metallib SHA-256), constancy checks, env controls, command template, provider
peakMLXMemoryBytes max and harness peak-RSS max), `summary.json` and
`summary.md` (parity verdict, per-stratum and paired ratios with 95%
bootstrap CIs, per-arm medians/CIs/dispersion, derived concurrency e2e TPS,
TTFT, acceptance rate, accepted/committed per round, copy-round witness,
statistics/decision_ready, invalid runs). Peak MLX memory comes only from the
runtime-generation report (the concurrency schema has no such field and
records null); the harness also captures subprocess peak RSS via
`/usr/bin/time -l` (macOS) or `-v` (Linux) when available. **Privacy:**
`reports/`, `runs.jsonl` and `logs/` retain token IDs/text and provider
prompt token IDs; `env.json` records `--env` values; summary records omit
`generated_tokens`, `prompt_tokens` and `text`. All outputs are lab-private;
do not publish them, and never pass credentials via `--env`. Exit codes: 0 ok,
2 usage, 3 invalid run (MTP inactive, validation/constancy/copy-witness
failure or provider cell failure), 4 token-identity mismatch, 5 guard/lock,
6 benchmark launch/timeout failure.

## Qualification protocol

1. **Hardware and weights.** M5 numbers come only from M5 hardware; preferred
   lab lane is `m5u-sandiego` (M5 Ultra 256 GiB) with the production
   Qwen4-35B-A3B 4-bit + embedded MTP snapshot (`qwen4-35b-a3b`,
   `EigenLabs/Qwen4-35B-A3B-MLX-4bit-mtp` or its qualified alias). Confirm
   the exact snapshot path and hash on the host; the provider report's
   `verifiedModelAggregateSHA256` pins the weights for the run. M3 Ultra is
   correctness-only (no NAX; never M5 performance evidence). All M5 lanes and
   this M3 are currently shared: M3 has Swift compiler processes from other
   builds and live `darkbloom` cluster services; M5 lanes are used by parallel
   queues and must be cleared by the owner/Captain. Do not stop owner services
   or start a second GPU/Swift job.
2. **Preflight gate (per host).** Confirm no provider or oMLX process runs
   (inspect `ps -axo pid=,comm=,args=` by executable name; a bare
   `pgrep -fl "darkbloom|omlx"` also matches `darkbloom-work` paths and log
   filenames, so check the process names and the harness's own guard output);
   for a real run the harness guard must report clear. The harness records
   `uptime`, `pmset -g therm`, free disk, loadavg, repo/binary/config/script/
   metallib SHA-256 and weights path when `--source-repo`, `--weights-path`
   and `--metallib` are passed; verify weights hash from the provider report
   (`verifiedModelAggregateSHA256`). Own scratch directory
   (`~/darkbloom-work/<issue>/` on remote hosts), private `HOME`, one GPU
   job per Mac, honor any host lock (`~/w6-mega/.host.lock`) and the shared
   `$TMPDIR/darkbloom-gpu-bench.lock`. Never point a provider at the
   production coordinator.
3. **Companion provider build (not done for this branch).** The benchmark
   driver lives in the companion `d-inference` provider; build a release
   `darkbloom` in an owned `d-inference` worktree with initialized submodules
   and a source-matched metallib, and create a lab `provider.toml` whose
   model cache/search path resolves the Qwen4 snapshot (`-c <lab.toml>`). This
   is a heavy Swift/Metal build: do it only in a cleared build window. The
   companion SDK pin must include the base above (context-copy code is already
   present in `#610`/base).
4. **Smoke and witness.** Run one prompt with `--cycles 1`, confirm
   `mtpRequested=true`, `mtpActive=true`, `mtpMetrics.rounds>0`,
   `proposedTokens>0`, `resolvedBackend=paged`, and that `summary.json`
   reports constancy over model/weights/backend/KV/runtime identity; on a
   quote-heavy prompt expect `controllerFallbacks.context_copy > 0` in the
   default arm and 0 in the off arm. The harness gates this by default
   (`copy_witness.ok`); a zero default-arm witness fails the run (exit 3)
   because it means the copy path was not shown to fire. A debug-build
   `DARKBLOOM_QWEN4_MTP_ROUND_LOG=1` probe (tiny repeated text) can additionally
   count `copied=true` lines as a behavior witness; it is not a speed
   measurement.
5. **Parity oracle (pass/fail).** For every prompt, all valid arms and
   repeats must produce identical `generatedTokens` arrays, `finishReason`,
   completion count and prompt-token hash (and identical `promptTokens` when
   present). Any difference fails the run (exit 4); record first differing
   index and tokens. 100% identity is expected under `.exact` acceptance (the
   default) for greedy **and** fixed-seed sampled rows: the target verifies
   every draft and the sampler is keyed per output index
   (`CBv2QwenMTPIntegrationTests.targetPrefixExactness` asserts greedy and
   temp 0.7/topP 0.9/topK 8 seed 42). Only `.typical` acceptance is non-exact:
   greedy rows still accept exactly under either rule, but sampled rows are not
   token-identical. The harness scrubs inherited `DARKBLOOM_MTP_ACCEPTANCE`;
   run the parity gate under the provider's default `.exact` rule (or pass
   `DARKBLOOM_MTP_ACCEPTANCE=exact` identically to both arms) and pass the same
   sampling temperature/top-p/top-k flags via `--bench-cmd` for both arms. Do
   not use token identity as a gate under `.typical`.
6. **Sample sizes and timing.** Pilot: 4 prompts/stratum x 6 strata x 4 runs =
   96 process cells. Full: 20 prompts/stratum x 6 x 4 = 480 cells (add
   `--cycles 2` for ABBA+BAAB counterbalancing if time allows). Each cell
   loads the model in a fresh process (the switch is read once per process),
   so budget load time per cell (tens of seconds, model-cache dependent) plus
   128-512 tokens of decode; run the pilot first. Keep prompt lengths within a
   stratum comparable. Use a fixed `--render-date` across arms.
7. **Decision rule (pre-registered, statistical).** The harness measures cold
   requests only: the provider benchmark runs with prefix cache disabled, and
   restored-prefix requests currently lose copy history (finding 1). Cold-only
   gain is **not sufficient** to justify default-on. A formal decision requires
   the full run (`>=20` prompts/stratum; pilot n=4 is directional only, and
   `summary.json` marks `statistics.decision_ready=false` until every stratum
   meets 20) and 95% percentile bootstrap CIs (2000 deterministic resamples)
   over prompt-level paired ratios, reported with medians, per-arm dispersion
   and prompt counts. Keep context copy default-on only if:
   (a) token identity is 100% across every valid cell and repeat under
   `.exact` acceptance, including greedy and fixed-seed sampled cells;
   (b) non-inferiority on prose: on `free-text` and `thinking`, paired decode
   TPS ratio median >= 0.98 and its lower 95% CI bound >= 0.95 (pre-declared
   non-inferiority margin), with paired TTFT ratio median <= 1.02 and upper
   95% CI bound <= 1.05;
   (c) benefit on copy strata: at least two pre-declared copy-heavy/agentic
   strata (`copy-quoted`, `code-edit`, `repeated-table`, `agentic-tool`) show
   paired decode TPS median >= 1.05 with lower 95% CI bound > 1.00 (or a
   paired acceptance increase whose 95% CI excludes zero); apply Holm-Bonferroni
   correction to any per-stratum significance claim, and do not decide from a
   single stratum or a post-hoc subset;
   (d) after the prefix-restore fix, a warm-prefix measurement shows no
   regression on restored requests; and
   (e) prose CI half-width is <= 0.02; if wider, collect more prompts before
   deciding rather than treating noise as a result.
   Otherwise roll back with the provider kill switch
   `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY=0` (installed service forwards exact
   `0` and keeps reviewed serving profiles). No code default changes are made
   by this branch.

## Expected factor, bounds and risks

- Context copy is capped at 3 drafts per round for `qwen4_moe*`
  (`min(limit, maximumDraftTokens)`), so it can only raise acceptance toward
  the depth-3 MTP verify ceiling (about 2.04x at 100% bandwidth); it is not a
  64-row lookup or 11x edit path. Measured Qwen4-35B-A3B MTP port figures
  reported in prior recon: 1.4-1.7x over plain decode; private Qwen4 challenge
  MTP depth 3: 1.604x composite / 1.892x decode. Offline synthetic simulation
  of the exact proposer over synthetic token streams (ESTIMATED, not a model
  run) gives copy-round shares of about 0.43 (copy-heavy quote), 0.23 (code
  edit), 0.28 (reasoning), 0.19 (agentic), 0.11 (table) and 0.10 (free text),
  with copy-round acceptance 0.71-0.94 and 3.1-3.8 tokens per copy round:
  incremental decode gain roughly 1.00-1.17x on copy-heavy/edit strata and
  near 1.00x on prose; aggregate gain depends on real traffic share and may be
  small. Treat these as expectations to test, not results.
- Risks: free-text verification cost of low-acceptance copied drafts and
  policy interaction; restored-prefix requests losing copy history (finding 1
  above, confirmed on the production `restorePrefixCheckpoint` ->
  `makeRequestState()` path); cost/depth estimator effects if copy
  rounds are counted vs excluded (`DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES` variants); host
  index memory admission; timing noise from one model load per process and
  from shared-host load; provider benchmark prefix cache is disabled, so
  warm-prefix behavior is not covered; copy switch absent from
  `prefixCheckpointCodecID`; B>1 `batchMarginalDepth` never calls
  `copiedDraftDepth`. Only a cleared lab run plus a warm-prefix measurement
  after the R1 fix answers whether default-on is a net win.

## Exact commands (design-only; blocked until a lane is clear)

Companion-provider benchmark invocation (the script builds this itself):

```bash
darkbloom benchmark -c "$WORK/lab-provider.toml" \
  --runtime-generation --runtime-mtp --runtime-concurrency 1 \
  --kv-backend paged --model qwen4-35b-a3b --max-tokens 256 \
  --runtime-prompt-file "$WORK/prompts/copy-quoted__01.txt" \
  --runtime-prompt-date 2026-12-16
```

M5 (`m5u-sandiego`) after owner/Captain clearance, read-only preflight first:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 m5u-sandiego '
  hostname; sysctl -n machdep.cpu.brand_string; sw_vers; uptime; df -h ~ | tail -1;
  ps -axo pid=,comm=,args= | awk '\''$2 ~ /(^|\/)(darkbloom|darkbloom-[^\/]*|oMLX|omlx)$/ {print}'\'';
  pmset -g therm | head -20'
```

The awk/ps printout must be empty (or only the preflight shell itself); the
harness repeats this guard by exact executable name and fails with exit 5 on a
match.

Then in an owned directory on that host, create `$WORK` first, copy this
script and the prompt strata into it, build/prepare the companion provider
release binary and lab `provider.toml` (absolute model cache path), stage a
source-matched metallib, verify the Qwen4 snapshot hash, and run:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 m5u-sandiego \
  'mkdir -p ~/darkbloom-work/p11-qwen4-draft/prompts'
scp -o BatchMode=yes scripts/bench-qwen4-context-copy.py \
  m5u-sandiego:darkbloom-work/p11-qwen4-draft/
scp -o BatchMode=yes -r "$WORK/prompts/." \
  m5u-sandiego:darkbloom-work/p11-qwen4-draft/prompts/
```

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 m5u-sandiego '
  set -euo pipefail
  WORK=~/darkbloom-work/p11-qwen4-draft
  HOSTLOCK=~/w6-mega/.host.lock
  DINF="$WORK/wt/dinf"
  WEIGHTS_PATH="$WORK/weights/qwen4-35b-a3b"
  METALLIB="$WORK/metallib.metallib"
  [[ ! -e "$HOSTLOCK" ]] || { echo "T3-HW host lock held"; exit 9; }
  mkdir -p "$WORK"/{home,out,prompts,logs}
  export MLX_ENABLE_TF32=0 HOME="$WORK/home"
  unset DARKBLOOM_MTP_ACCEPTANCE DARKBLOOM_QWEN_MTP_MAX_DRAFT DARKBLOOM_QWEN4_MTP_CONTEXT_COPY || true
  if taskpolicy -b nice -n 19 python3 "$WORK/bench-qwen4-context-copy.py" \
    --prompts-dir "$WORK/prompts" --out-dir "$WORK/out" \
    --darkbloom-bin "$DINF/provider-swift/.build/release/darkbloom" \
    --config "$WORK/lab-provider.toml" \
    --source-repo "$DINF" --weights-path "$WEIGHTS_PATH" --metallib "$METALLIB" \
    --model qwen4-35b-a3b \
    --max-tokens 256 --cycles 1 --mode concurrency --render-date 2026-12-16 \
    --home "$WORK/home" --lock-file "${TMPDIR:-/tmp}/darkbloom-gpu-bench.lock" \
    --host-lock "$HOSTLOCK" >"$WORK/logs/run.log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  cat "$WORK/logs/run.log"
  exit "$rc"'
```

Set `DINF`, `WEIGHTS_PATH` and `METALLIB` to the actual staged provider
checkout, Qwen4 snapshot and source-matched metallib before running; the
harness records those paths/SHAs in `env.json` under `pins` (plus host
uptime, thermal, free disk and loadavg).
Notes: capture `HOSTLOCK` before `export HOME` (the lock is under the login
home, not the private benchmark HOME); redirect the harness output to the log
and `cat` it afterwards so `set -o pipefail` is not defeated by a `tee` pipe
and the harness exit code propagates; run one GPU job per Mac and do not start
a second run while another provider/benchmark job or the host lock is active
(the harness guard/ps and lock are a second line of defense, not permission to
overlap). The harness itself scrubs all inherited `DARKBLOOM_*`, so the
`unset` line is belt-and-suspenders.

M3 (this local Mac) is usable only if the guard is clear in a free window and
weights/config are staged; run the same script directly (never report M3 TPS
as M5 evidence). Check the process list by executable name rather than a bare
`pgrep` pattern, because `darkbloom-work` paths and log names false-positive;
the harness performs the authoritative guard:

```bash
WORK=~/.capy/work/P11-QWEN4-DRAFT/run
ps -axo pid=,comm=,args= | awk '$2 ~ /(^|\/)(darkbloom|darkbloom-[^\/]*|oMLX|omlx)$/ {print}'
python3 ~/.capy/work/mega/wt/mlx-p11-qwen4-draft/scripts/bench-qwen4-context-copy.py \
  --prompts-dir "$WORK/prompts" --out-dir "$WORK/out" \
  --darkbloom-bin "$DINF/provider-swift/.build/release/darkbloom" \
  --config "$WORK/lab-provider.toml" --model qwen4-35b-a3b \
  --max-tokens 256 --mode generation --render-date 2026-12-16
```

Related: [qualification scope](qualification.md), [kill switches](../qwen4-kill-switches.md).
The companion provider's `docs/reference/qwen4-35b-a3b-support.md` documents
`darkbloom benchmark` and the Qwen4 serving path.
