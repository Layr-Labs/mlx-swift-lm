# Paged KV / SSD checkpoint qualification harness

Last updated: 2026-12-16

This harness qualifies paged KV and SSD checkpoint save/restore on
`Layr-Labs/mlx-swift-lm`. It pins the base commit, maps each qualification
scenario to concrete test suites or an explicit blocked driver, refuses hardware
runs without an assigned lane, and writes a structured receipt that a fail-closed
validator recomputes before it can be cited as evidence.

It changes no Swift runtime path, engine dispatch, manifest byte, cache
identity, default or provider switch. Reverting the harness commit cannot move
parent behavior.

## Scope

Covered by executable cells:

- Page-native and paged complete checkpoint byte-exact roundtrips across head,
  page and segment seams (FP16/BF16/FP32, native and affine-quantized rows).
- Manifest identity, layout/quantization refusal, malformed metadata and
  destination-bound refusals.
- Page-map capture, private storage, import/adoption into ordinary pool
  ownership, retained backing, close/consume and retirement lifetime.
- Historical window/ring and asymmetric widths, including MiMo V2.6 and Qwen4
  fixtures.
- Bounded stream reads/writes for the mlx-side SSD payload (segment seams,
  pending native writes, poison/charge).
- Checkpoint capture/retention roles and native historical retention.
- Checkpoint-adjacent policy/defaults and explicit parent rollback values for
  audited switches.

Explicitly blocked drivers (recorded as BLOCKED, never claimed as PASS):

- Full-model token parity driver on production weights across B=1-4, plain vs
  MTP, delayed arrivals, restored 256K prefixes and all-off rollback hashes.
- Restore-vs-cold ABBA timing/TTFT driver.
- Co-resident peak-memory driver.
- Provider SSD encryption/disk durability, which belongs to d-inference
  (SW-18/W2-53), not this SDK.

## Base pin and files

- Base: `feat/qwen4-ms-cache-hits` @
  `70a1522f847e706f9e9bb7052df9cfe4f2cb2d48`; receipts must record this exact
  base SHA.
- Registry: `scripts/paged-checkpoint-qualification/registry.json`.
- Receipt template: `scripts/paged-checkpoint-qualification/receipt.template.json`.
- Harness code: `scripts/paged-checkpoint-qualification/pcq/`.
- Harness tests: `scripts/paged-checkpoint-qualification/tests/test_pcq.py`.
- Registry consistency: every suite filter must name a type declared in the
  listed test files; every `DARKBLOOM_*` key found under
  `ContinuousBatchingV2/Prefix` and
  `ContinuousBatchingV2/Paged/PagedKVQuantizationPolicy.swift` must be
  audited in the registry.

## Running offline checks

Offline cells need no GPU, no Metal library and no lane. Lane cells and blocked
drivers are recorded as UNRUN/BLOCKED with their exact reason.

```sh
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py run \
  --out /tmp/paged-checkpoint-qualification-receipt.json
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py \
  validate-receipt /tmp/paged-checkpoint-qualification-receipt.json
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py summarize \
  /tmp/paged-checkpoint-qualification-receipt.json
```

Exit codes: `0` for PASS/PARTIAL/UNRUN receipts (offline checks passed while
hardware cells are unrun), `1` for a FAIL receipt, `2` for invalid input or a
validation error, `3` for a failed lane doctor.

Other commands:

```sh
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py template --out /tmp/receipt.template.json
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py plan
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py pins
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py doctor
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py validate-receipt \
  scripts/paged-checkpoint-qualification/receipt.template.json --template
```

## Receipt contract

`receipt.template.json` is a structural template, not evidence: its validator
mode requires `template: true`, UNRUN cells and placeholder values. The normal
validator rejects any placeholder (angle-bracket markers, `TBD`, `REQUIRED`,
`REPLACE_ME`) and rejects a template passed as evidence.

A real receipt records:

- `provenance`: repo, base branch/SHA, head branch/SHA, tree SHA, commits ahead,
  sorted changed files, diff SHA-256, clean-worktree flag and dirty paths.
- `pins`: head SHA, test bundle SHA-256, Metal library SHA-256, weights SHA-256
  and model revision when a lane cell ran.
- `environment`: Apple chip, cores, memory, OS, arch, load averages, Python
  version and detected oMLX/Darkbloom provider processes.
- `lane`: assigned flag, lane id, authorization (`authorized_by`,
  `expires_at`) and doctor result.
- `rollback`: no runtime code change, audited switches with defaults, parent
  rollback values and identity impact.
- `cells`: every registry cell, in registry order, with its exact status and
  reason. Suite cells add the executed command, env, exit code, duration, parsed
  test counts, log SHA-256 and log tail.
- `measurements`: derived from source cells, never typed by hand; status,
  evidence class, value (numeric only with a unit) and reason are recomputed by
  the validator.
- `coverage` / `summary`: counts, scenario map and overall status recomputed
  from cells.

Status rules are fail-closed:

- A suite PASS requires exit code 0, at least the registered minimum test count,
  zero failures, zero skipped tests, a recognized XCTest or Swift Testing
  summary, the exact head/test-bundle/metallib pins required by the cell, a
  clean worktree, an assigned lane, a passing doctor, `MLX_ENABLE_TF32=0`, and
  `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` for GPU suites.
- A dark run (zero tests or no recognized summary) is a FAIL, never a PASS.
- Any skipped test fails a strict lane suite.
- Overall status is FAIL if any cell failed, PASS only when every cell passed,
  PARTIAL when some cells passed and the rest are unrun/blocked, otherwise
  UNRUN.
- `evidence_class` is `offline` for offline-only evidence, `lab-apple-silicon`
  or `m5` for lane evidence based on the recorded chip, and never inferred from
  a filename or lane name. M5-scope cells require an `Apple M5` chip.

## Hardware lane gate

Hardware suites run only when all of these hold:

1. A lane assignment JSON file passed with `--lane-id` and
   `--lane-assignment` carries `unit: "W2-08"`, the matching `lane_id`,
   non-empty `authorized_by`, and a future `expires_at` (optional
   `chip_prefix` must match the host chip).
2. The worktree is clean at the expected head (pass `--expect-head`) with the
   registry base as an ancestor.
3. `doctor` passes: macOS arm64 Apple Silicon, no detected oMLX/Darkbloom
   provider process, load per core at or below the lane limit (default 1.0),
   and chip scope satisfied.
4. Required pins are supplied: `--metallib`/`--metallib-sha256`,
   `--test-bundle`/`--test-bundle-sha256`, plus `--weights-sha256` and
   `--model-revision` for model drivers.

The runner clears every audited `DARKBLOOM_*` switch from the environment
before each suite, applies only the cell's pinned overrides, builds once under
`taskpolicy -b nice -n 19 ... --jobs 4` with `MLX_ENABLE_TF32=0`, and runs one
suite at a time with `swift test --build-system native --skip-build
--no-parallel --filter <cell>`. A build failure fails the pending lane cells
instead of letting them pass vacuously. The fake-runner tests use the same
execution path.

Example lane invocation (only on an assigned lane):

```sh
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py run \
  --lane-id T3-HW-M5 --lane-assignment /path/to/W2-08-lane.json \
  --expect-head "$(git rev-parse HEAD)" \
  --metallib /path/to/mlx.metallib --test-bundle /path/to/mlx-swift-lmPackageTests.xctest \
  --out /tmp/w2-08-lane-receipt.json
```

## Cell matrix

| Cell | Requirement | Scenarios | Notes |
|---|---|---|---|
| offline.registry_consistency | offline | harness_self_check | suite/filter/file/pin/source checks |
| offline.switch_surface_audit | offline | harness_self_check, rollback_default_off | scans checkpoint source switches |
| offline.fork_yaml_coverage | offline | harness_self_check | every harness path covered by fork.yaml |
| offline.receipt_contract_self_test | offline | harness_self_check | rejects placeholder/dark/skip/missing-pin/tampered receipts |
| offline.scenario_coverage | offline | harness_self_check | required scenarios and env/pin pins |
| lane.unit_policy | lane (CPU) | checkpoint_policy_defaults, rollback_default_off, model_family_scope | PagedKVCheckpointPolicyTests |
| lane.unit_batch_coding | lane (CPU) | byte_exact_roundtrip, ssd_stream_boundaries, rollback_default_off | NativeCheckpointBatchCodingTests |
| lane.rollback_policy_explicit_off | lane (CPU) | rollback_default_off, checkpoint_policy_defaults, byte_exact_roundtrip | all audited switches at parent rollback values |
| lane.paged_storage | lane (GPU) | byte_exact_roundtrip, native_quantized_dtypes, page_map_import_adoption, partial_corrupt_refusal, storage_retention_lifetime, ssd_stream_boundaries | CBv2PagedCheckpointStorageTests |
| lane.paged_codec | lane (GPU) | manifest_identity, byte_exact_roundtrip, native_quantized_dtypes, page_map_import_adoption, partial_corrupt_refusal | PagedCompleteCheckpointCodecTests |
| lane.paged_adoption | lane (GPU) | page_map_import_adoption, storage_retention_lifetime, partial_corrupt_refusal | CBv2PagedCheckpointAdoptionTests |
| lane.paged_direct_export | lane (GPU) | byte_exact_roundtrip, storage_retention_lifetime, ssd_stream_boundaries | PagedCheckpointDirectExportTests |
| lane.native_quantized_paged | lane (GPU) | native_quantized_dtypes, historical_window_ring, manifest_identity, partial_corrupt_refusal, byte_exact_roundtrip | NativeQuantizedPagedCheckpointTests |
| lane.native_quantized_contiguous | lane (GPU) | native_quantized_dtypes, historical_window_ring, manifest_identity, byte_exact_roundtrip | NativeQuantizedContiguousCheckpointTests |
| lane.mimo_paged_io | lane (GPU) | ssd_stream_boundaries, page_map_import_adoption, native_quantized_dtypes, storage_retention_lifetime, historical_window_ring, model_family_scope | MiMoV26PagedPrefixCheckpointIOTests |
| lane.mimo_mtp_prefix | lane (GPU) | mtp_restore_parity, manifest_identity, model_family_scope | MiMoV26MTPPrefixCheckpointTests |
| lane.quantized_complete | lane (GPU) | native_quantized_dtypes, byte_exact_roundtrip, storage_retention_lifetime | QuantizedCompleteCheckpointTests |
| lane.quantized_historical_boundary | lane (GPU) | native_quantized_dtypes, historical_window_ring, partial_corrupt_refusal | QuantizedHistoricalCheckpointBoundaryTests |
| lane.complete_transfer | lane (GPU) | manifest_identity, partial_corrupt_refusal, storage_retention_lifetime | CBv2NativeCompleteCheckpointTransferTests |
| lane.retention | lane (GPU) | storage_retention_lifetime | CBv2CheckpointRetentionTests, CBv2RecurrentCheckpointRetentionTests |
| lane.historical_retention | lane (GPU) | storage_retention_lifetime, historical_window_ring | CBv2NativeHistoricalRetentionTests |
| lane.complete_codec | lane (GPU) | manifest_identity, partial_corrupt_refusal, historical_window_ring, byte_exact_roundtrip | CBv2CompleteCheckpointTests, CBv2HistoricalCheckpointGeometryTests |
| lane.qwen4_codec | lane (GPU) | model_family_scope, manifest_identity, byte_exact_roundtrip | Qwen4CompleteCheckpointCodecTests |
| lane.qwen4_native_engine | lane (GPU) | engine_restore_token_parity, model_family_scope, rollback_default_off | Qwen4NativeCheckpointEngineTests |
| lane.qwen4_mtp_prefix | lane (GPU) | mtp_restore_parity, model_family_scope, manifest_identity | Qwen4ExpMTPPrefixCheckpointTests |
| lane.complete_engine | lane (GPU) | engine_restore_token_parity, storage_retention_lifetime, manifest_identity | CBv2CompleteCheckpointEngineTests |
| lane.qwen35_quantized | lane (GPU) | native_quantized_dtypes, historical_window_ring, model_family_scope, byte_exact_roundtrip | Qwen35PagedCompleteCheckpointTests, Qwen35NativeQuantizedCheckpointTests |
| driver.engine_token_parity_long_context | lane (driver) | engine_restore_token_parity, mtp_restore_parity, rollback_default_off | BLOCKED: no pinned full-model 256K/B=1-4 token-hash driver |
| driver.restore_abba_speed | lane (driver) | restore_speed_abba | BLOCKED: no checkpoint ABBA/TTFT driver |
| driver.peak_memory_coresidency | lane (driver) | peak_memory_coresidency | BLOCKED: no co-resident peak-memory emitter |
| driver.provider_ssd_durability | lane (driver) | provider_ssd_durability | BLOCKED: provider SSD durability is in d-inference |

## Rollback and default-off

Audited switches on the checkpoint/paged surface (details in the registry):

- `DARKBLOOM_CBV2_CHECKPOINT_QUANTIZATION`: default balanced for checkpoints
  (native for `nemotron_h`); `native`/`off`/`0` restores native rows. The
  selection is part of manifest layout/identity, so mismatched restores refuse.
- `DARKBLOOM_CBV2_KV_QUANTIZATION`: default native live KV; `native`/`off`/`0`
  restores parent live KV; invalid selections throw.
- `DARKBLOOM_PREFIX_CHECKPOINT_STRIDE`: default `all`; `all`/`1`/unset restores
  every-boundary capture; `last`/`every(n)` are opt-in capture reductions.
- `DARKBLOOM_PREFIX_CACHE_PARALLEL_STAGE`: default parallel staging; `0`/`false`/
  `no`/`off` restores single-worker sequential staging with identical bytes.

The harness itself has no runtime switch: rollback is reverting its commit.
