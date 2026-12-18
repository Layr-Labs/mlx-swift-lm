# Inkling 2 Mini Real-Weights Parity & Concurrency Harness

Standalone SwiftPM executable (`Inkling2ParityBench`) used to verify real-weights token/logprob parity, kill-switch rollback behavior, prefix-cache durability, long-context (`> 1024` / `> 2048` / `> 4096`) parity, vision-mixed (`Inkling2VLM`) batch parity, and thermally-controlled `c=1/2/4/8` throughput for **Inkling 2 Mini NVFP4** + inline **DSpark** speculative decoding on Apple Silicon.

## Build

```bash
swift build -c release --product Inkling2ParityBench
```

## Model-Free Self-Check

Verify the binary, active rollback switches, and default serving chunk grid (`2048`) without mounting weights:

```bash
.build/release/Inkling2ParityBench describe
.build/release/Inkling2ParityBench --self-test
```

## Run on Real Weights

Point the harness at a local `thinkingmachines/Inkling-2-Mini` NVFP4 checkpoint directory (containing `config.json`, `model-00001-of-00001.safetensors`, `mtp.safetensors`, tokenizer files, and `processor_config.json` or `preprocessor_config.json`):

```bash
export INKLING2_MODEL_DIR=/path/to/inkling-2-mini-nvfp4
```

### 1. Real-Weights Parity Suite

Runs greedy (`adaptive` + `fixed7`), sampled (`t=0.6`, `t=1.0`), bit-exact `logprobs` (`topLogprobs=5`), durable prefix-cache (`cold` / `warm-same` / `warm-branch`), long-context (`1152`, `2304`, `4352` tokens crossing the `w21RingBias` `1024` boundary and `2048` chunk grid), and vision-mixed (`Inkling2VLM` text + synthetic receipt & swatch images) parity checks, emitting one `JSON_RESULT:` JSONL line per case:

```bash
BENCH_LABEL=inkling2-pr5 \
  .build/release/Inkling2ParityBench parity-suite
```

### 2. Kill-Switch & Adaptive PTOK Checks

```bash
# Opt in to sibling-tree verify (default OFF)
DARKBLOOM_INKLING2_SIBLING_VERIFY=1 BENCH_LABEL=ks-sibling1 \
  .build/release/Inkling2ParityBench diag-parity

# Enable adaptive PTOK (must cleanly disable sibling-tree verify with exact parity)
DARKBLOOM_CBV2_PAGED_PTOK_TARGET=64 BENCH_LABEL=ks-ptok64 \
  .build/release/Inkling2ParityBench diag-parity

# Opt in to RAM-gated Layer-0 precompute (default OFF; opt-in for bare-metal M5)
DARKBLOOM_INKLING2_L0_PRECOMPUTE=1 BENCH_LABEL=ks-l0on \
  .build/release/Inkling2ParityBench diag-parity

# Opt in to compile-only PR 5 prewarm hooks (default OFF)
DARKBLOOM_PREWARM_ALL=1 BENCH_LABEL=ks-prewarm1 \
  .build/release/Inkling2ParityBench diag-parity

# Verify provider kill switch overrides DARKBLOOM_PREWARM_ALL=1 back to OFF
DARKBLOOM_PREWARM_ALL=1 DARKBLOOM_TTFT_SHAPE_WARMUP=0 BENCH_LABEL=ks-prewarm-killed \
  .build/release/Inkling2ParityBench diag-parity
```

Note: `parity-suite`, `diag-parity`, and `concurrency-suite` (`SWEEP_KIND=both`) emit a final `parity_summary` JSON record and exit non-zero (`1`) if any parity check fails (`exact_parity: false`, `exact_logprobs_bits: false`, missing/inactive speculation, unstaged/unconsumed prefix cache, or a vision-capable checkpoint whose `processor_config.json` / `preprocessor_config.json` failed to load unless `PARITY_SKIP_VISION=1` is explicitly set). `activeInklingEnvSnapshot` omits `INKLING2_MODEL_DIR` so local filesystem paths are not emitted into JSONL logs. `concurrency-suite` also fails closed (exit `2`) on empty/invalid `CONCURRENCY_LEVELS`, unknown `SWEEP_KIND` (only `both`, `target`, `dspark`), invalid `SWEEP_MAX_TOKENS`, or `--no-drafter` / `INKLING2_NO_DRAFTER=1` unless `SWEEP_KIND=target`; `SWEEP_KIND=dspark` emits `speculation_summary` with `token_parity_checked: false` instead of `parity_summary`. PR 1–5 opt-in M5 NAX, resident-memory, DSpark optimization, and prewarm switches (`RegNax`, lossless decode codecs, `CERTIFIED_NAX`, `L0_PRECOMPUTE`, `DSPARK_*`, `DARKBLOOM_PREWARM_ALL`) default OFF and require explicit env opt-in on bare-metal M5 runs.

### 3. Single-Stream & Concurrency Parity + Throughput Sweeps (`c=1/2/4/8`)

`concurrency-suite` runs all target-only levels before loading/prewarming the drafter (keeping `physFootprintBytes()` uncontaminated), retains per-request tokens in deterministic request order (`0 ..< c`), compares DSpark against target for **every request at every `c`** (`c=1/2/4/8`), asserts speculation was active (`draftedTokens > 0 && rounds > 0`), emits per-`c` parity fields (`exact_parity`, `matched_requests`, `per_req_exact_parity`, `per_req_first_diff_idx`, per-request SHA-256 hashes) plus a final `parity_summary` (`token_parity_checked: true`), and exits non-zero (`1`) on any per-request token mismatch or inactive speculation.

Set `REQUIRE_NOMINAL_THERMAL=1` to wait for `ProcessInfo.processInfo.thermalState == .nominal` before each measured leg:

```bash
REQUIRE_NOMINAL_THERMAL=1 BENCH_LABEL=inkling2-single \
  .build/release/Inkling2ParityBench bench-single

REQUIRE_NOMINAL_THERMAL=1 CONCURRENCY_LEVELS=1,2,4,8 BENCH_LABEL=inkling2-concurrency \
  .build/release/Inkling2ParityBench concurrency-suite
```

## Validation Status & Raw Receipts (`m5-max-128g-results/`)

- **M4 Max local checks:** Full GPU-free `UnitTests`, GPU `Inkling2PrewarmSwitchesTests` / `KernelTests.Inkling2PrewarmPR5Tests` (covering all 5 `CBv2PrewarmAll` hooks and kill-switch gating), and model-free `--self-test` / `describe`.
- **Bare-metal M5 Max (128 GiB) real-weights receipts (`m5-max-128g-results/`):** Checked in with PR 1–4 opt-in flags at default-OFF (`describe`, 17-case `parity-suite` including vision-mixed via `processor_config.json`, 6-config kill-switch `diag-parity` matrix, short-decode residency logs, thermally-controlled `bench-single`, and `c=1/2/4/8` `concurrency-suite` with 15/15 per-request exact token parity across 8 unique prompts). Because PR 1–4 flags stayed default-OFF, only `prewarmMTPSeedDraftJoin` + `Memory.clearCache()` ran under `DARKBLOOM_PREWARM_ALL=1` (`DARKBLOOM_PREWARM_PROMPT_ROWS` was a no-op).
- **Deferred pre-promotion gates:** Combined 5-hook `DARKBLOOM_PREWARM_ALL=1` + PR 1–4 opt-in load-time/residency on M5 (before `d-inference` turns on prewarm) and bare-metal **M5 Ultra `c=1/2/4/8`** (untested). See `m5-max-128g-results/README.md`.
