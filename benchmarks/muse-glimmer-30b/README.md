# Muse Glimmer 30B Real-Weights Parity & Benchmark Harness

Standalone SwiftPM executable (`MuseGlimmerParityBench`) used to verify real-weights token parity, kill-switch behavior, and throughput for **Muse Glimmer 30B NVFP4** + **DFlash** speculative decoding on Apple Silicon.

## Build

```bash
swift build -c release --product MuseGlimmerParityBench
```

## Run

Point the harness at local Muse Glimmer 30B NVFP4 target weights and the pinned quantized DFlash drafter artifact (`MuseGlimmerDFlashArtifactPin.museGlimmer30BQuantized`):

```bash
export MUSE_GLIMMER_NVFP4_DIR=/path/to/muse-glimmer-30b-nvfp4
export MUSE_GLIMMER_DFLASH_QUANTIZED_DIR=/path/to/muse-glimmer-30b-assistant-quantized
```

### 1. Real-30B Parity Suite (Greedy + Sampled + Prefix Cache)

Runs 13 real-30B parity checks against serial target decode (`code`, `math`, `math-greedy`, `prose` in both `adaptive` and `fixed7` modes; sampled `t=0.6` and `t=1.0`; and prefix-cache cold / warm-same / warm-branch) and emits one JSONL line per case with token SHA-256 digests, acceptance rates, `tree_rounds`, and `tree_branch_hits`:

```bash
BENCH_LABEL=pr580-stock \
  .build/release/MuseGlimmerParityBench parity-suite
```

### 2. Kill-Switch & Adaptive PTOK Checks

```bash
# Disable dynamic tree verify
CBV2_TREE_LOW=0 BENCH_LABEL=ks-treelow0 \
  .build/release/MuseGlimmerParityBench diag-parity

# Disable fused verify projection
DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ=0 BENCH_LABEL=ks-verifyproj0 \
  .build/release/MuseGlimmerParityBench diag-parity

# Enable adaptive PTOK (must cleanly disable dynamic tree verify with 0 tree rounds and exact parity)
DARKBLOOM_CBV2_PAGED_PTOK_TARGET=64 BENCH_LABEL=ks-ptok64 \
  .build/release/MuseGlimmerParityBench diag-parity
```

### 3. Single-Stream & Concurrency Sweeps

```bash
BENCH_LABEL=pr580-single \
  .build/release/MuseGlimmerParityBench bench-single

BENCH_LABEL=pr580-concurrency \
  .build/release/MuseGlimmerParityBench concurrency-sweep
```

## Checked-In Raw Receipts (`m5-max-128g-results/`)

Raw JSONL logs captured on **Apple M5 Max (128 GiB)** comparing `origin/main` (`#579` text-only baseline) against `#580` (`muse-glimmer/challenge-optimizations`):

- `parity-580-fixed-stock.log` / `parity-580-fixed-nax.log` — 13/13 real-30B parity checks (greedy adaptive & fixed7, sampled `t=0.6`/`t=1.0`, prefix-cache cold/warm-same/warm-branch), all `exact_parity: true`, `first_diff_idx: -1`.
- `parity-580-postreview-stock.log` — post-merge (`#578` + `#580`) real-30B parity rerun with `tree_rounds` & `tree_branch_hits` instrumentation: **168 dynamic-tree verify rounds and 48 accepted non-chain tree branches** (`code`: 45 rounds / 7 hits; `math`: 23 / 3; `math-greedy`: 25 / 5; `prose`: 75 / 33), all `exact_parity: true` (`first_diff_idx: -1`), and `tree_rounds: 0` on sampled `t=0.6` / `t=1.0`.
- `killswitch-ptok64.log` — real-30B verification with `DARKBLOOM_CBV2_PAGED_PTOK_TARGET=64` across `code`, `math`, and `math-greedy`: all `exact_parity: true`, `tree_rounds: 0`, `tree_branch_hits: 0`.
- `killswitch-selftest.log`, `killswitch-treelow0.log`, `killswitch-verifyproj0.log` — kill-switch parity verification (`CBV2_TREE_LOW=0`, `DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ=0`).
- `single-579-{stock,nax}-r{1,2}.log` vs `single-580-fixed-{stock,nax}-r{1,2}.log` — alternating `c=1` single-stream runs (target decode, 4096 prefill, DFlash `code` and `math`).
- `concurrency-579-stock-clean.log` vs `concurrency-580-fixed-stock-clean.log` — `c=1/2/4/8` concurrency sweeps on M5 Max 128 GiB.
- `parity-580-0a38d0fd-stock.log`, `single-{main-f70f8114,580-0a38d0fd}-stock.log`, `concurrency-{main-f70f8114,580-0a38d0fd}-stock.log` — post-merge (`origin/main` `f70f8114` incl. `#587`/`#597`–`#599`) M5 Max 128 GiB (`applegpu_g17s`) real-30B parity (including `parity_prefix_cache` `fixed7` with `90` dynamic tree rounds / `24` branch hits + `adaptive`) and back-to-back `c=1/2/4/8` sweeps against stock `mlx.metallib` (`72dffa2d`).

> **Hardware note:** M5 Max (128 GiB) is the only M5 hardware on hand locally; M5 Ultra `c=1/2/4/8` real-30B parity and throughput sweeps remain an explicit pre-promotion / rollout gate.
