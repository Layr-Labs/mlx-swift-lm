# .28 big-bet qualification and proof lane

> Last updated: 2026-12-16

This document defines the repeatable qualification procedure and the standard-library Python
harness under `scripts/qualification/` for the `.28` big bets: Qwen4 throughput, Gemma 4
cache-hit, and shared-Mac contention/TTFT. It proves a candidate at an exact pinned identity with
ABBA blocks, token-exactness, feature-route assertions, cache-hit assertions, contention grid
metrics, and a generated `.28` qualification matrix.

The lane composes existing tools instead of duplicating them:

- **mlx engine receipts** come from `BenchCBv2` campaign receipts (`Sources/BenchCBv2Core/`). The
  harness validates those receipts, asserts the pinned build revision/metallib/binary/weights/prompt,
  and adds ABBA ordering, gates, and summaries.
- **provider + SDK pin ABBA** is owned by SW-42 (`d-inference scripts/qualify-pin-abba.py`) and is
  tracked as a required external evidence cell in the matrix.
- **platform offline candidate harness** is owned by SW-49 (`darkbloom-platform tools/tenx-bench`).
  The matrix records its recorded-log limits and does not treat recorded-log reanalysis as new
  hardware evidence.
- **end-to-end latency trace** is owned by SW-47 (`darkbloom-platform coordinator/cmd/latency-report`).

No production write, running-service request, flag mutation, merge, tag, or deploy is performed by
this lane. The qualification scope is hard-limited to Apple M5 Max and Apple M5 Ultra hardware (`Apple
M5 Max`/`Apple M5 Ultra` exact chip names); other hardware, non-M5 lab probes and recorded logs are
outside this lane's plans/registry and require a separate scope. M5 numbers come only from M5
hardware; recorded logs are never treated as new hardware evidence.

## Files

| Path | Role |
| --- | --- |
| `scripts/qualification/qualify.py` | CLI entry point (`validate-plan`, `plan`, `pins`, `doctor`, `run`, `summarize`, `matrix`) |
| `scripts/qualification/qualify/plan.py` | Plan schema, strict validation, ABBA schedule |
| `scripts/qualification/qualify/identity.py` | Host doctor guards and repo/binary/revision/metallib/weights/prompt pinning |
| `scripts/qualification/qualify/receipts.py` | BenchCBv2 campaign receipt and command-driver metrics validation |
| `scripts/qualification/qualify/runner.py` | Guarded ABBA execution, lane lock, private result layout, fail-closed abort |
| `scripts/qualification/qualify/stats.py` | Paired log-ratio statistics, gates, confounds, verdicts, summary render |
| `scripts/qualification/qualify/matrix.py` | `.28` big-bet qualification matrix from registry plus run summaries |
| `scripts/qualification/big-bets-28.json` | The three top bets, targets, sources, required cells, blockers |
| `scripts/qualification/prompts/qualification-prompt.txt` | Short deterministic campaign smoke prompt (>80 tokens after chat templating; SHA-256 pinned by each plan) |
| `scripts/qualification/prompts/qualification-prompt-4k.txt` | Checked-in 5,000-word deterministic long prompt for 4K-context campaign evidence (word count is approximate; use its tokenizer count in the plan prompt bucket) |
| `scripts/qualification/make_prompt.py` | Deterministic prompt generator at a requested word count (8K/16K/32K/64K targets, hard cap 40,000 words; approximate token count; each output pinned by SHA-256 in its plan) |
| `scripts/qualification/tests/test_qualify.py` | Offline unit/integration tests with synthetic fixtures only |

## Pinned identity

Plans declare `machine.chip_prefix`, which must be exactly `Apple M5 Max` or `Apple M5 Ultra`; the
host chip captured by the run must equal it and is recorded in the manifest, every sample and the
summary/matrix. Plans and matrix summaries on any other chip (including `Apple M5`, M3, or a
non-matching M5 variant) are refused by plan, identity and matrix validation. The matrix registry
carries the same hard scope in `required_chip_prefixes`.

Plans also declare a prompt token bucket with `prompt.min_tokens`/`prompt.max_tokens` integers in
`80...70000` (`min_tokens <= max_tokens`); the tokenized `promptTokenIDs` length in every campaign
receipt and `prompt_tokens` in every throughput/parity command output must fall inside that bucket.
The registry additionally requires at least 4,096 prompt tokens for the Qwen4 campaign cell, and the
matrix marks a cell `NOT_VALIDATED` when its recorded prompt token count is below that minimum.

Every executed receipt is accepted only if all of these pins match before and during the run:

- **SDK commit**: clean worktree (`git status --porcelain --untracked-files=all` empty) whose HEAD
  equals `sdk.commit`; the `BenchCBv2 --print-revision` build stamp must be a clean hex prefix of it
  (a `-dirty` or `unknown` stamp is refused).
- **MLX Swift core commit**: `sdk.mlx_swift_commit`, written into the receipt's `mlxSwiftRevision`.
- **Bench binary**: SHA-256 of the release `BenchCBv2` binary.
- **Metallib**: digest over every listed file (`sha256(file)` plus basename, sorted, written as
  `"<sha256>  <basename>\n"` lines and SHA-256'd); every listed file path is also kept and rechecked.
- **Model**: directory revision plus the digest over all `*.safetensors` shards (streamed per-file
  SHA-256 and relative path, sorted); file size and modification time are rechecked after each
  sample.
- **Prompt**: SHA-256 of the prompt file, the tokenized prompt IDs recorded in the receipt, and the
  planned prompt token bucket (`min_tokens <= len(promptTokenIDs) <= max_tokens`; reported as
  `prompt_tokens` in summary/matrix).

`doctor` refuses GPU execution when any provider/running-service process (`darkbloom`, `darkbloom-dev`,
`omlx`, `mlx-server`, ...) or other heavy build/test process is present, when 1-minute load per core is
above 0.5, when free disk (measured on the home volume) is below 20 GiB, or when AC power is not
confirmed (`pmset` must report AC). There is no bypass flag. GPU cells (all `benchcbv2-campaign` cells)
require `--exclusive-gpu-lease`. `benchcbv2-campaign` cannot be marked `cpu-light`.
`command` cells marked `cpu-light` may run with `--allow-busy-cpu` only when the doctor failure is
host load: provider/running-service and other heavy build/test blockers are always refused even with
`--allow-busy-cpu`. The flag, the host failures and the per-sample acknowledgement are recorded in
the manifest, sample and summary; non-acknowledged busy runs refuse. Host snapshots and load are stored
with every sample and checked for load drift (>50%) and arm load imbalance (>20%).

The lane lock is host-global (default `~/.capy/work/bigbet-qualification-lane.lock`, override with
`--lane-lock-path` or `QUALIFY_LANE_LOCK`), not per run directory: two fresh run directories on the
same host cannot both hold the lane. The lock file records the owning out-dir/pid/host and is released
in a `finally`; a live same-host owner keeps it, a dead same-host pid or old heartbeat on another host
is reclaimed as stale. `BenchCBv2 --gpu-lock-owner` is recorded as provenance only and is not the lock.

## Build and pin a lane

Build the release benchmark binary and full Metal library on the dedicated lane (never on a host with
running providers; use background QoS and one job at a time), then pin them:

```bash
taskpolicy -b nice -n 19 swift build -c release --product BenchCBv2 --jobs 4
scripts/build-metallib.sh /path/to/mlx.metallib
scripts/stage-test-metallib.sh /path/to/mlx.metallib .build/release
python3 scripts/qualification/qualify.py pins \
  --repo . \
  --bench-binary "$PWD/.build/release/BenchCBv2" \
  --metallib .build/release/mlx.metallib \
  --model /path/to/verified/model/snapshot \
  --model-revision <40-64-hex-model-revision> \
  --mlx-swift-commit <40-64-hex-mlx-swift-core-commit> \
  --prompt scripts/qualification/prompts/qualification-prompt-4k.txt > pins.json
```

Hashing a large model snapshot reads every weight shard once. `pins` prints the exact pin block to
copy into a plan; it never invents missing hashes.

## Plan format

A plan is JSON with `schema_version: 1`, `plan_id`, optional `description`, `machine`
(`chip_prefix` exactly `Apple M5 Max` or `Apple M5 Ultra`), `sdk`, `model`, `prompt` (`path`, `sha256`,
`min_tokens`, `max_tokens`), and `cells`. Paths must be absolute.
Placeholder/repeated 64-hex hashes, unknown keys, non-release builds, dirty/unpinned states, and
unresolved command templates are rejected. Every ready cell requires `blocks` >= 3, nonempty
`expect_route_contains` on both arms, and the required gates for its kind:

- `throughput` / `parity`: `min_speedup` (>= 1.0);
- `cache-hit`: `min_speedup` (>= 1.0), `min_hit_ratio` in (0, 1], `min_cache_speedup` (>= 1.0);
- `contention`: `min_speedup` (>= 1.0), `max_worst_token_gap_ms` > 0, `min_overlap_ratio` in (0, 1],
  `min_solo_regression` in (0, 1].

The CI lower bound is always enforced on the primary speedup; there is no `require_ci_lower` bypass.
Any campaign arm with `mtp_depth > 0` must use profile `decode` or `full` and must set explicit
`output_parity` (`fast` or `byte-exact`); non-MTP arms must leave `output_parity` null. `benchcbv2-campaign`
cells must use `resource: gpu`; only `command` cells may be `resource: cpu-light`.

```json
{
  "schema_version": 1,
  "plan_id": "big-bets-28-m5",
  "description": "Qwen4 throughput ABBA on the assigned M5 lane",
  "machine": {"chip_prefix": "Apple M5 Max"},
  "sdk": {
    "repo": "Layr-Labs/mlx-swift-lm",
    "commit": "<40-64-hex commit>",
    "mlx_swift_commit": "<40-64-hex core commit>",
    "bench_binary": "/abs/path/.build/release/BenchCBv2",
    "bench_binary_sha256": "<64-hex>",
    "metallib_paths": ["/abs/path/.build/release/mlx.metallib"],
    "metallib_sha256": "<64-hex>",
    "build_configuration": "release"
  },
  "model": {
    "path": "/abs/path/model",
    "revision": "<40-64-hex model revision>",
    "weights_sha256": "<64-hex>"
  },
  "prompt": {
    "path": "/abs/path/scripts/qualification/prompts/qualification-prompt-4k.txt",
    "sha256": "<64-hex>",
    "min_tokens": 4096,
    "max_tokens": 70000
  },
  "cells": [
    {
      "id": "qwen4-campaign-abba",
      "bet": "qwen4-throughput",
      "kind": "throughput",
      "driver": "benchcbv2-campaign",
      "blocks": 6,
      "warmup_samples": 1,
      "primary_metric": "decode_tps",
      "gates": {"min_speedup": 1.15, "max_peak_memory_ratio": 1.05},
      "arms": {
        "A": {
          "profile": "stock",
          "mtp_depth": 0,
          "env": {},
          "expect_route_contains": ["decode=pinned-default", "mtp=disabled"]
        },
        "B": {
          "profile": "decode",
          "mtp_depth": 3,
          "prefill_chunk": 512,
          "output_parity": "fast",
          "env": {"DARKBLOOM_CBV2_MTP_WIDTH_LEARNING": "1", "DARKBLOOM_CBV2_MTP_EARLY_DRAFTS": "1"},
          "expect_route_contains": ["inline-mtp", "rounds="]
        }
      }
    }
  ]
}
```

Environment overrides are limited to `DARKBLOOM_*`, `MLX_*`, `GEMMA4_*`, `QWEN4_*`, `MTP_*` and
`CBV2_*` keys, reject secret-like keys, and reject `DYLD_*`/`MTL_*`/`METAL_*`/`HOME`/`PATH` overrides.
Inherited `DARKBLOOM_*`, `MLX_*`, `DYLD_*`, `MTL_*` and `METAL_*` variables are cleared before every
sample. Feature-route strings such as `expect_route_contains` are mandatory where a switch must be
proven to have engaged; a missing substring fails the `feature_engaged` gate.

## Drivers and cell contracts

### `benchcbv2-campaign` (Qwen4 throughput / parity)

The harness runs the exact release `BenchCBv2` campaign command with `--mode perf --steps 1024
--kv-gb <cell kv_gb, default 16> --receipt <fresh path>`, the arm's profile/MTP/chunk/stripe/parity
flags, pinned model revision, `--mlx-swift-revision`, and a nonempty `--gpu-lock-owner`. Campaign
receipts require exactly 1024 generated tokens, `phaseMetrics.promptTokens == len(promptTokenIDs)`, and
a token count inside the plan's prompt bucket (80 to 70,000-token chat prompt). The checked-in short
prompt is only a >=80-token smoke prompt; `qualification-prompt-4k.txt` is a checked-in 5,000-word
prompt for 4K-context evidence, and `make_prompt.py --words N --out FILE` deterministically generates
prompts at word-count targets (8K/16K/32K/64K; hard cap 40,000 words, because token count is not
measured by the generator and longer prompts can exceed the 70K-token campaign cap). Word counts are
approximate token targets: pin each generated file's SHA-256 and its tokenizer-count bucket in the
plan, and the receipt/registry prompt-token checks enforce the bucket and the 4,096-token campaign
minimum. Longer 100K-200K context evidence beyond 70K prompt tokens comes from the provider pin ABBA
prefill cells (SW-42), not this campaign.

The validator mirrors the Swift receipt checks (`schemaVersion: 2`, provenance hex ranges, token
counts, phase timestamps, profile/geometry/parity fields) and adds:

- token digest across arms and repeats: every sample must emit the same `generatedTokenIDs` digest and
  `promptTokenIDs` digest;
- MTP activity: with `mtp_depth > 0` the receipt must carry the matching `outputParity`,
  `verificationRoute`, and `inline-fixed-k<depth>,verify=...,rounds>0,proposed>0,emitted>0` route;
  with `mtp_depth == 0` MTP must be `disabled`;
- metrics: `decode_tps` from generated tokens after the first, `prefill_tps`, `ttft_ms`, and positive
  `peak_memory_bytes`.

### `command` contract (Gemma cache-hit and contention/TTFT)

Command drivers receive two substituted argv placeholders: `{context}` (absolute path to a JSON
context with plan hash, cell/arm/kind, sample index, and pinned identity digest) and `{out}` (path
where the driver must write one JSON metrics object). The command runs in the run directory with the
same scrubbed environment and arm overrides. The output must be exactly:

```json
{
  "schema_version": 1,
  "cell": "<cell id>",
  "arm": "A",
  "kind": "cache-hit",
  "context_sha256": "<sha256 of the context file bytes>",
  "route_summary": "feature=on; ...",
  "metrics": {}
}
```

`cache-hit` metrics must contain: `cold_ttft_ms`, `hit_ttft_ms`, `hit_tokens`, `prefix_tokens`,
`token_sha256_cold`, `token_sha256_hit`, `prompt_token_sha256`, `peak_memory_bytes`, `hit_observed`
(boolean) and `first_divergence` (null for exact). The harness derives `hit_ratio` and
`cold_over_hit_ttft`. Cold and hit token digests must be equal, equal across arms, and
`first_divergence` must be null; the candidate arm must observe a real hit (`hit_observed: true`,
`min_hit_ratio`, `min_cache_speedup`).

`contention` metrics must contain: `incumbents` (1 or 3; both arms in a cell must use the same count,
use separate cells for 1 and 3 streams), `solo_decode_tps`, `solo_ttft_ms`, `peak_memory_bytes`, and
`arrivals` covering exactly `require_arrivals` (default 320, 2048, 32768 prompt tokens), each row with
`prompt_tokens`, `new_ttft_ms`, `overlap_decode_tps`, `worst_token_gap_ms`, `e2e_tps`,
`aggregate_output_tps` and `token_sha256`. Derived metrics: `aggregate_tps` (mean aggregate output),
`new_ttft_ms` (max new-arrival TTFT), `worst_token_gap_ms` (max gap), `overlap_decode_tps` (min overlap
decode), `e2e_tps` (mean end-to-end). Arrival token digests must match across arms and repeats.

`throughput`/`parity` command metrics contain `decode_tps`, `prefill_tps`, `ttft_ms`,
`peak_memory_bytes`, `prompt_tokens`, `generated_tokens`, `token_sha256`, `prompt_token_sha256`.
`prompt_tokens` must be inside the plan's prompt bucket (`min_tokens <= prompt_tokens <= max_tokens`);
a short-prompt output aborts the run and writes `abort.txt`.

A cell whose `status` is `blocked` must carry a `blocker`; it is skipped on execution and reported as
`BLOCKED` in the summary. The base tree currently has no cache-hit or arrival-contention JSON emitter
for Gemma/engine; the registry records that blocker rather than inventing a driver.

## ABBA, statistics, gates and verdicts

- Blocks are ordered `A B B A` for even blocks and `B A A B` for odd blocks. Optional `warmup_samples`
  runs one unmeasured A and B sample before the blocks; warmups are excluded from statistics. Each
  block arm value is the median of its two samples. The paired ratio is `B/A` when higher is better and
  `A/B` when lower is better.
- Statistics: geometric mean of paired ratios (matching the paired log-ratio t interval), exact
  Student-t critical values for arbitrary `df`, median of ratios, two-sided exact sign test, and an
  approximate MDE at 80% power. Zero-variance intervals require at least six blocks. Use at least
  three blocks for an interval and six or more before quoting MDE.
- Required gates: every scheduled sample present and valid, identity unchanged before/after every
  sample, exact token digests, feature-route assertions, numeric gates
  (`min_speedup`/`ci_lower_min`, `min_hit_ratio`, `min_cache_speedup`, `max_worst_token_gap_ms`,
  `min_overlap_ratio`, `min_solo_regression`, `max_peak_memory_ratio`), and no host confound.
- Verdict precedence: `CONFOUNDED_RERUN` > `NOT_VALIDATED` > `INCONCLUSIVE` > `VALIDATED`.
  `INCONCLUSIVE` means the point estimate passed but the CI is not established or its lower bound is
  below the gate; add blocks. `BLOCKED` marks an unexecutable plan cell.

Exit codes: `0` success/all ready cells validated; `1` run completed or aborted and summary written but
not all validated, or summarize found non-validated cells; `2` plan/input error; `3` host/lane guard
refusal; `4` identity pin mismatch (including chip scope).

## Lane run procedure (single M5/GPU lane)

1. Confirm lane availability and ownership (T3-HW holds the M5 lock); never run beside a provider or
   another GPU job. Run `python3 scripts/qualification/qualify.py doctor --machine local --json`.
2. Check out the exact candidate commit into a clean worktree, build release `BenchCBv2` and
   `mlx.metallib`, and run `pins`.
3. Write the plan with those pins. Run `qualify.py plan --plan plan.json --repo <worktree>
   --verify-files` to validate pins and print the schedule (it does not write a manifest); `--chip`
   overrides the chip only for this offline plan preview (a preview on a non-matching host can still
   be inspected), and is never used by `run`, identity verification, receipts or matrix evidence — a
   run always uses the live host probe chip. Run
   `qualify.py run --plan plan.json --repo <worktree> --out <run-dir>` without `--execute` to write a
   manifest and plan preview only.
4. Execute one job: `qualify.py run --plan plan.json --repo <worktree> --out <run-dir>
   --exclusive-gpu-lease [--lane-lock-path <path>]`. The run takes the local lane lock, refuses a dirty/busy/contended host,
   creates fresh receipt paths, rechecks identity after every sample, and writes `manifest.json`,
   `samples.jsonl`, raw stdout/stderr, local receipts, and `summary.json`/`summary.md`. It aborts on
   the first invalid/failed sample instead of continuing.
5. Re-run `qualify.py matrix --registry scripts/qualification/big-bets-28.json --run-dir <run-dir>...
   --out <matrix.md>` and attach the summary, matrix, and raw receipts (tokens stay in local receipts;
   summaries carry digests only) to the `.28` review package.
6. Keep `status` blockers in the registry until a real receipt clears each one. Never quote a recorded
   baseline or a synthetic self-test as hardware qualification. The full `identity` block in
   `manifest.json`/`summary.json` contains local absolute paths (binary, model, prompt, metallib); it
   has no secrets, but redact local paths when publishing summaries outside the lane.

### Per-bet canary and rollback

- **Qwen4 throughput**: default-off switches; ABBA on a pinned clean M5 Max/Ultra lane; token-exact
  across arms and repeats; a failed gate blocks enablement. Rollback is unsetting the switch (or `0`),
  restoring parent dispatch byte-for-byte; revert candidate commits if a merge is already in place.
- **Gemma cache-hit**: offline replay/false-hit and identity tests first; provider flag canary on one
  non-production lab host with prompt-free planned hit rate and prompt-tokens-saved telemetry; exact
  cold/hit token equality. Rollback is the default-off switch/unset or revert.
- **Contention/TTFT**: offline simulation plus the contention grid beside 1 and 3 decoders, then a
  single-lane prompt-free latency-trace canary; guardrails on worst token gap, new TTFT and solo
  decode regression. Rollback is the default-off routing/scheduling switch or revert.

## `.28` qualification matrix

`scripts/qualification/big-bets-28.json` is the current source of truth for the three top bets:
targets, sourced baselines, root cause, required evidence cells, required gate keys, `min_blocks`,
`required_chip_prefixes` (`Apple M5 Max`, `Apple M5 Ultra`), per-cell `min_prompt_tokens` (4,096 for
the Qwen4 campaign cell), blockers, canary and rollback. The matrix does not trust a
standalone `summary.json`: for each `--run-dir` it requires and validates `manifest.json` (plan schema
and hash, identity fields and identity digest, chip scope) and `samples.jsonl`, recomputes the summary
from them, checks any existing `summary.json` matches the recomputed plan/identity/verdicts, and
requires the recorded gate spec to include the registry's required gates, `blocks >= min_blocks`,
and `prompt_tokens >= min_prompt_tokens` where the registry specifies it (each results block records
`prompt_tokens`). Forged/minimal summary files, identity-less summaries, broad legacy chip prefixes
and out-of-scope chips are rejected. The matrix
is regenerated from that registry plus pinned run directories:

```bash
python3 scripts/qualification/qualify.py matrix \
  --registry scripts/qualification/big-bets-28.json \
  --out qualification-matrix.md
```

On 2026-12-16 no dedicated M5/GPU lane was assigned to this proof lane; the shared Mac Studio had
owner `darkbloom` services running and host load far above the guard limit. The current matrix
therefore reports:

- **qwen4-throughput**: `UNRUN` — the `benchcbv2-campaign` harness and validator are tested offline
  against synthetic fixtures, but no pinned clean release `BenchCBv2` binary/metallib/weights receipt
  exists; SW-42 provider pin ABBA is `BLOCKED` pending review/push and clean arm builds; base #610
  carries known M5 failures fixed only on unmerged branches.
- **gemma-cache-hit**: `BLOCKED` — no cache-hit JSON emitter at base `70a1522f`; BIG-01 candidate and
  replay/false-hit evidence are in flight.
- **contention-ttft**: `BLOCKED` — no arrival-contention JSON emitter at base `70a1522f`; BIG-04/BIG-03
  candidates are in flight; SW-47 has no lane/production prompt-free profile receipt at pinned identity.

## Tests

```bash
python3 -m unittest discover -s scripts/qualification/tests -v
```

The suite is offline and uses only synthetic fixtures (temp Git repository, fake binaries, fake
command drivers) to cover plan validation (including blocks, required gates, route expectations,
MTP parity, resource and chip scope), ABBA ordering, exactness failures, feature-route failures,
guard/identity/confound refusals, host-global lane lock across run dirs, cache-hit and contention
contracts, lower-is-better metrics, cpu-light busy-host acknowledgement and blocker refusal, matrix
manifest/sample recomputation and forged-summary rejection, hard chip scope and registry scope,
prompt bucket validation for plans/campaign/command drivers, registry min prompt tokens, full
MTP-receipt null/absent parity rejection, generator word cap, a clean-checkout CLI test proving no
`__pycache__`/untracked files are created, and CLI exit codes. No GPU, model weights, network,
running service, or production endpoint is touched.
