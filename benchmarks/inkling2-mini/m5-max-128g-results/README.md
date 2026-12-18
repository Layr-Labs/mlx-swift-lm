# M5 Max 128 GiB Real-Weights Receipts

Bare-metal real-weights receipts captured on **Apple M5 Max (128 GiB)** (`hw.memsize = 137,438,953,472`, macOS `27.2.1` build `26B131`, Apple Swift `6.4.4`, AOT `mlx.metallib` `19,433` symbols) against `Inkling-2-Mini` NVFP4 (`model-00001-of-00001.safetensors` `19.53 GB`, inline DSpark `mtp.safetensors` `635.8 MB`, `processor_config.json`) using `Inkling2ParityBench` built from commit `983c07ae8d919f3d1685b69aaa074f2b69b82d99` (rebased onto PR #600 HEAD `68a819e6686101578122c40fd4b0919ab91f6d5a`). Local paths in `env_overrides.INKLING2_MODEL_DIR` across the 11 affected logs have been redacted to `<MODEL_DIR>` (and `Inkling2ParityBench` now omits `INKLING2_MODEL_DIR` from `env_overrides`).

> **Scope & Prewarm Coverage Disclosure (Important):**
> - **PR 1–4 opt-in flags stayed at default-OFF in every M5 Max receipt below** (`DARKBLOOM_INKLING2_FEATURES_ONE_COPY`, `DARKBLOOM_INKLING2_DSPARK_VQ`, `DARKBLOOM_INKLING2_DSPARK_SLC_TOUCH`, `DARKBLOOM_INKLING2_WARM_CTXKV`, and `DARKBLOOM_INKLING2_DSPARK_FUSED_KERNELS` were unset).
> - Consequently, in the `DARKBLOOM_PREWARM_ALL=1` receipts here, **only `prewarmMTPSeedDraftJoin` + unconditional `Memory.clearCache()` executed on real weights**, and `DARKBLOOM_PREWARM_PROMPT_ROWS` in `prewarm-timing-rows.log` was a **no-op** (its sole consumer `prewarmFeaturesOneCopy` requires `DARKBLOOM_INKLING2_FEATURES_ONE_COPY=1`).
> - Full 5-hook gating, kill-switch short-circuiting, and active-memory bounds are validated by `Inkling2PrewarmSwitchesTests` and `KernelTests.Inkling2PrewarmPR5Tests` on M4 Max.
> - **Deferred pre-promotion gates:** (1) Combined 5-hook `DARKBLOOM_PREWARM_ALL=1` + PR 1–4 opt-in cold-start load-time/residency/parity receipts on M5 before `d-inference` enables `DARKBLOOM_PREWARM_ALL=1`; (2) bare-metal **M5 Ultra `c=1/2/4/8`** sweeps (untested).
> - Every numeric table cell below is transcribed verbatim from the committed JSONL logs (no unlogged external-timer wall-time figures are claimed as receipts).

## 1. Default-OFF `describe` Receipt (`describe-default-off-m5max.log`)

- `physical_memory_gib`: `128`, `thermal`: `nominal`, `default_prefill_chunk`: `2048`
- `prewarm_enabled`: `false`, `prewarm_prompt_rows`: `[]` (`0 B` extra GPU residency when unset)
- `--self-test` on the same M5 Max binary: `passed: true`, `failed_count: 0`

## 2. Full Real-Weights `parity-suite` (`parity-pr5-m5max.log`)

**Correctness receipt only (not a performance benchmark):** all 17 cases ran at `thermal: "nominal"` with `parity_summary.passed: true` and `failed_count: 0`. The first greedy case (`code` / `adaptive`) absorbs cold Metal JIT compilation (`9.17` vs `67.75 tok/s`), and `prose` is slower with DSpark than target (`70.21` / `64.76` vs `75.57 tok/s`).

### Greedy Parity Pairs (8/8 exact, all `speculation_active: true`)

| Prompt | Draft Mode | Target `tok/s` | DSpark `tok/s` | Accepted / Drafted | Parity |
| --- | --- | ---: | ---: | ---: | --- |
| `code` | `adaptive` | `67.75` | `9.17` *(first-case cold JIT)* | `128 / 330` | exact (`-1`) |
| `code` | `fixed7` | `67.75` | `118.51` | `138 / 364` | exact (`-1`) |
| `math` | `adaptive` | `75.85` | `142.18` | `142 / 255` | exact (`-1`) |
| `math` | `fixed7` | `75.85` | `138.42` | `146 / 308` | exact (`-1`) |
| `math-greedy` | `adaptive` | `75.69` | `141.97` | `136 / 204` | exact (`-1`) |
| `math-greedy` | `fixed7` | `75.69` | `121.72` | `144 / 322` | exact (`-1`) |
| `prose` | `adaptive` | `75.57` | `70.21` *(slower than target)* | `94 / 281` | exact (`-1`) |
| `prose` | `fixed7` | `75.57` | `64.76` *(slower than target)* | `107 / 580` | exact (`-1`) |

### Sampled, Logprobs, Prefix-Cache, Long-Context, and Vision-Mixed (9/9 pass)

| Suite Section | Cases | Result | Logged Details |
| --- | ---: | --- | --- |
| Sampled (`t=0.6` seed `42`, `t=1.0` seed `1337`) | 2 | **2/2 exact** | `speculation_active: true` (`113/271` and `122/285` accepted/drafted) |
| Bit-exact `logprobs` (`top_logprobs=5`, `t=0` & `t=0.6`) | 2 | **2/2 bit-exact** | `exact_tokens: true`, `exact_logprobs_bits: true`, `speculation_active: true` |
| Durable prefix-cache (`checkpoint_target_tokens=2048`) | 1 | **PASS** | `target` & `dspark` both saved 1 checkpoint, `warm_a`/`warm_b` `staged: true` & `consumed: true`, cold/warm/branch SHA-256 match target |
| Long-context (`1152`, `2304`, `4352` tokens; `chunk=2048`) | 3 | **3/3 exact** | `speculation_active: true`; prefill `3,573.6` / `3,439.7` / `3,118.9 tok/s` |
| Vision-mixed (`Inkling2VLM` via `processor_config.json`) | 1 | **3/3 exact** | `receipt_image_exact_parity: true`, `swatch_image_exact_parity: true`, `text_exact_parity: true`, `46/74` accepted/drafted across `16` rectangular rounds |

## 3. Kill-Switch & Prewarm Parity / Residency Receipts

### Full 3-Prompt `diag-parity` Matrix (`DIAG_MAX_TOKENS=192`)

All 6 runs passed (`parity_summary.passed: true`, `failed_count: 0`, identical token SHA-256 across all 6 configs for `code`, `math`, and `math-greedy`). Note that **`killswitch-ptok64.log` and `killswitch-l0on.log` ran at `thermal: "fair"` on all 3 legs** (throttled throughput; parity unaffected):

| Receipt File | Env Overrides | Thermal (3 legs) | `dspark_active_gib` (`code`) | `dspark_cache_gib` (`code`) | `dspark_footprint_gib` (`code`) | Parity |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `killswitch-default-off.log` | *(none — default OFF)* | `nominal` (3/3) | `19.0015 GiB` | `0.9043 GiB` | `20.2549 GiB` | 3/3 exact |
| `killswitch-prewarm1.log` | `DARKBLOOM_PREWARM_ALL=1` *(seed/draft join + cache clear only)* | `nominal` (3/3) | `19.0015 GiB` | `0.4811 GiB` | `19.8466 GiB` | 3/3 exact |
| `killswitch-prewarm-killed.log` | `DARKBLOOM_PREWARM_ALL=1 DARKBLOOM_TTFT_SHAPE_WARMUP=0` | `nominal` (3/3) | `19.0015 GiB` | `0.9211 GiB` | `20.2728 GiB` | 3/3 exact |
| `killswitch-sibling1.log` | `DARKBLOOM_INKLING2_SIBLING_VERIFY=1` | `nominal` (3/3) | `19.0015 GiB` | `0.9067 GiB` | `20.2725 GiB` | 3/3 exact |
| `killswitch-ptok64.log` | `DARKBLOOM_CBV2_PAGED_PTOK_TARGET=64` | **`fair` (3/3)** | `19.0015 GiB` | `0.8904 GiB` | `20.2567 GiB` | 3/3 exact |
| `killswitch-l0on.log` | `DARKBLOOM_INKLING2_L0_PRECOMPUTE=1` | **`fair` (3/3)** | `20.9187 GiB` | `3.3378 GiB` | `24.6058 GiB` | 3/3 exact |

### Short-Decode `diag-parity` Residency Receipts (`DIAG_PROMPT=code DIAG_MAX_TOKENS=16`, all `thermal: "nominal"`)

`diag-parity` JSONL records do not emit load or wall-time fields, so these logs serve strictly as parity and GPU residency receipts (cold-start provider load-time measurement with all 5 hooks active is deferred to the pre-opt-in `d-inference` gate):

| Receipt File | Env Overrides | Thermal | `dspark_active_gib` | `dspark_cache_gib` | `dspark_footprint_gib` | Parity |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `prewarm-timing-default-off.log` | *(default OFF)* | `nominal` | `19.0013 GiB` | `0.6220 GiB` | `19.9523 GiB` | exact |
| `prewarm-timing-prewarm1.log` | `DARKBLOOM_PREWARM_ALL=1` *(seed/draft join + cache clear only)* | `nominal` | `19.0013 GiB` | `0.2082 GiB` | `19.5540 GiB` | exact |
| `prewarm-timing-rows.log` | `DARKBLOOM_PREWARM_ALL=1 DARKBLOOM_PREWARM_PROMPT_ROWS=256,512,2048` *(no-op; `FEATURES_ONE_COPY` OFF)* | `nominal` | `19.0014 GiB` | `0.2322 GiB` | `19.5803 GiB` | exact |
| `prewarm-timing-killed.log` | `DARKBLOOM_PREWARM_ALL=1 DARKBLOOM_TTFT_SHAPE_WARMUP=0` | `nominal` | `19.0013 GiB` | `0.6526 GiB` | `19.9963 GiB` | exact |

Key observations:
- **Resident active GPU memory delta ≈ 0 (`~100 KiB` variance):** `dspark_active_gib` is `19.0013–19.0015 GiB` across default-OFF, `DARKBLOOM_PREWARM_ALL=1` (exercising `prewarmMTPSeedDraftJoin` + `Memory.clearCache()`), and provider-killed rollback (`DARKBLOOM_TTFT_SHAPE_WARMUP=0`).
- **Cache-clear signature under rollback:** `DARKBLOOM_PREWARM_ALL=1` lowers `dspark_cache_gib` (`0.2082` / `0.4811 GiB`) via `Memory.clearCache()`, whereas `DARKBLOOM_PREWARM_ALL=1 DARKBLOOM_TTFT_SHAPE_WARMUP=0` leaves `dspark_cache_gib` near default-OFF (`0.6526` vs `0.6220 GiB` and `0.9211` vs `0.9043 GiB`), confirming the `Memory.clearCache()` path did not run. Full 5-hook bypass semantics are verified by `Inkling2PrewarmSwitchesTests` and `KernelTests.Inkling2PrewarmPR5Tests` on M4 Max.

## 4. Thermally-Controlled Single-Stream (`bench-single`, `REQUIRE_NOMINAL_THERMAL=1`)

All 10 legs ran at `thermal: "nominal"` (`n=1` non-interleaved; PR 1–4 opt-in switches default OFF):

| Leg | Default-OFF (`single-baseline-m5max.log`) | `DARKBLOOM_PREWARM_ALL=1` (`single-pr5-m5max.log`) |
| --- | --- | --- |
| `single_target_decode` | `76.59 tok/s` (`ttft 0.188s`, `active 18.31 GiB`, `footprint 19.07 GiB`) | `76.42 tok/s` (`ttft 0.091s`, `active 18.31 GiB`, `footprint 19.08 GiB`) |
| `single_prefill_2048` (`chunk=2048`) | `2,647.9 tok/s` (`0.773s`, `footprint 20.52 GiB`) | `2,608.2 tok/s` (`0.785s`, `footprint 20.53 GiB`) |
| `single_prefill_4096` (`chunk=2048`) | `4,485.7 tok/s` (`0.913s`, `footprint 20.60 GiB`) | `4,490.2 tok/s` (`0.912s`, `footprint 20.61 GiB`) |
| `single_dspark_code` | `116.17 tok/s` (`3.06 tok/rnd`, `46.0%` acc, `active 19.00 GiB`, `cache 2.79 GiB`, `footprint 22.25 GiB`) | `113.84 tok/s` (`3.09 tok/rnd`, `45.2%` acc, `active 19.00 GiB`, `cache 0.84 GiB`, `footprint 20.31 GiB`) |
| `single_dspark_math` | `142.20 tok/s` (`4.16 tok/rnd`, `60.5%` acc, `active 19.00 GiB`, `cache 2.83 GiB`, `footprint 22.29 GiB`) | `150.16 tok/s` (`4.03 tok/rnd`, `60.8%` acc, `active 19.00 GiB`, `cache 0.89 GiB`, `footprint 20.36 GiB`) |

Note: The lower `footprint_gib` on `single-pr5-m5max.log` (`20.31–20.36` vs `22.25–22.29 GiB`) reflects `Memory.clearCache()` evicting cached buffers from the preceding 4096 prefill (`cache_gib` `0.84–0.89` vs `2.79–2.83 GiB`), not lower active residency (`active_gib` is identical at `19.00 GiB`). The `single_dspark_math` difference (`142.20` vs `150.16 tok/s`) is within single-sample variance.

## 5. Thermally-Controlled `c=1,2,4,8` Concurrency Parity & Throughput (`concurrency-suite`, `SWEEP_KIND=both`, `REQUIRE_NOMINAL_THERMAL=1`)

Both sweeps passed (`parity_summary.passed: true`, `token_parity_checked: true`) with **15/15 requests across 8 unique prompts (`2,880/2,880` tokens) bit-exact** across `c=1, 2, 4, 8` and active speculation at every level. Every leg in `concurrency-pr5-m5max.log` ran at `thermal: "nominal"`; **`concurrency-baseline-m5max.log` `c=8` DSpark transitioned to `thermal: "fair"`**:

| Concurrency | Target (`default-off`) | DSpark (`default-off`, `concurrency-baseline-m5max.log`) | Target (`PREWARM_ALL=1`) | DSpark (`PREWARM_ALL=1`, `concurrency-pr5-m5max.log`) | Per-Request Parity |
| ---: | ---: | ---: | ---: | ---: | --- |
| `c=1` | `76.45 tok/s` (`nominal`) | `119.96 tok/s` (`nominal`, `19.00 GiB` active / `20.79 GiB` foot) | `76.50 tok/s` (`nominal`) | `113.41 tok/s` (`nominal`, `19.00 GiB` active / `19.82 GiB` foot) | **1/1 exact** (`-1`) |
| `c=2` | `125.39 tok/s` (`nominal`) | `57.55 tok/s` (`nominal`, `21.02 GiB` foot) | `125.67 tok/s` (`nominal`) | `162.34 tok/s` (`nominal`, `84.88/req`, `63.9%` acc, `20.17 GiB` foot) | **2/2 exact** (`[-1,-1]`) |
| `c=4` | `166.32 tok/s` (`nominal`) | `131.09 tok/s` (`nominal`, `21.66 GiB` foot) | `194.66 tok/s` (`nominal`) | `180.44 tok/s` (`nominal`, `51.41/req`, `55.6%` acc, `21.01 GiB` foot) | **4/4 exact** (`[-1,-1,-1,-1]`) |
| `c=8` | `252.68 tok/s` (`nominal`) | `124.44 tok/s` (**`fair`**, `24.47 GiB` foot) | `262.90 tok/s` (`nominal`) | `183.83 tok/s` (`nominal`, `25.48/req`, `60.2%` acc, `23.78 GiB` foot) | **8/8 exact** (all `-1`) |

Important throughput caveats:
- **DSpark vs target at `c>=4` under default-OFF PR 1–4 flags:** In both sweeps, DSpark aggregate decode is **slower than target-only at `c=4` and `c=8`** (`180.44` vs `194.66 tok/s` at `c=4`; `183.83` vs `262.90 tok/s` at `c=8` in the all-nominal sweep; `131.09` vs `166.32` and `124.44` [`fair`] vs `252.68` in the default-OFF sweep).
- **Cross-sweep deltas are NOT attributed to PR 5:** These are `n=1` non-interleaved runs. Target-only legs execute *before* the drafter loads (a code path `CBv2PrewarmAll` never touches), yet target `c=4` swung `+17%` (`166.32 -> 194.66 tok/s`, `median_ttft_s` `1.78s -> 0.22s`) and target `c=8` `median_ttft_s` swung `1.81s -> 0.45s` purely from run-order cold-JIT noise. Similarly, cross-sweep DSpark differences (`57.55` vs `162.34` at `c=2`, `131.09` vs `180.44` at `c=4`, `124.44` [`fair`] vs `183.83` at `c=8`) are run-order/thermal noise, not evidence of a PR 5 prewarm speedup.

**M5 Ultra status:** Bare-metal **M5 Ultra `c=1/2/4/8` remains untested** and is a separate pre-promotion rollout gate (alongside combined 5-hook `DARKBLOOM_PREWARM_ALL=1` + PR 1–4 opt-in M5 load-time/residency receipts before `d-inference` enables prewarm).
