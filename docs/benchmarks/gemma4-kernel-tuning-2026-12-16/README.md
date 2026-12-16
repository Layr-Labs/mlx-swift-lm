# Gemma 4 kernel tuning: guards, defaults and M5 measurement plan

Date: 2026-12-16. Branch: `feat/w6n-gemma4-kernel-tuning-20261216`, stacked on
`feat/w6-t3-gemma4-kernels-20261216` (`607a6e8e`).

**No M5 measurements have been taken yet.** This document records the
forensic state of the Gemma 4 decode/prefill switches, the exact gates and
rollbacks, and the ABBA protocol to run on an M5 Ultra/M5 Max. It is a plan
and contract, not a performance result. No speedup is claimed.

## Scope

Owned knobs and paths:

- `DARKBLOOM_GEMMA4_CB_OPS` and `DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS`
  (`Libraries/MLXLLM/Models/Gemma4DecodeCommandBuffers.swift`).
- `DARKBLOOM_GEMMA4_FUSED_NORMS` gate and eligibility
  (`Libraries/MLXLLM/Models/Gemma4FusedNorms.swift`).
- `DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD` gate and shape admission
  (`Libraries/MLXLLM/Models/Gemma4CompiledFeedforward.swift`).
- `DARKBLOOM_GEMMA4_NAX_ROW_MAP` / `DARKBLOOM_GEMMA4_NAX_GROUP32`
  (`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift`,
  `Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift` group-32 kernel).
- The `Gemma4MaskedEmbedder` quantized tied-embedding gather block
  (`Libraries/MLXLLM/Models/Gemma4MTP.swift`).
- New measurement driver `scripts/benchmark-gemma4-kernel-tuning.sh`, this
  report and `changelog.d/gemma4-kernel-tuning-guards.md`.

Out of scope here (owned by sibling O1-KER/O1-LM/O1-CB threads): certified
LM-head files, CBv2 scheduler/step files, batch-decode frame/argmax/idle wake,
steppable adapter, batch-decode projection and MTP drafter files.

## Forensic facts (verified at this branch)

All line numbers were checked in the O1-KER worktree on 2026-12-16; Wave-1
`607a6e8e` is the fallback reference if later edits shift lines.

### Command buffers

- `Gemma4DecodeCommandBuffers` handles plain decode steps (all rows one token)
  and MTP rounds whose rows each carry at most 8 tokens; longer prefill chunks
  and rounds with longer rows keep MLX defaults
  (`Libraries/MLXLLM/Models/Gemma4DecodeCommandBuffers.swift:10-17`).
- `DARKBLOOM_GEMMA4_CB_OPS` key and default: `operationsKey` and
  `defaultOperations = 100` (`Gemma4DecodeCommandBuffers.swift:19-27`). The
  source comment states 100 is Nemotron Super's measured value, Inkling 2
  measured 400/1000 about 10% faster on M5 Max, and **Gemma 4 has not been
  measured** (`:25-26`).
- Parsing (`:32-37`): whole number, whitespace-trimmed; 0 or less returns nil
  (MLX defaults); unset or non-integer returns `defaultOperations` (100).
  `limit(operations:)` is the pure per-value mapping (`:39-46`, O1-KER
  hardening for unit tests); static `configuredLimits` is nil when the gate
  maps to nil (`:51-56`).
- MTP command-buffer limits are on by default
  (`DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS` unset or `1/true/yes/on`); any other
  value disables the limits for MTP rounds (`:58-67`).
- `Gemma4TextModel` conforms for `gemma4_text`; wrapper conformance for
  `Gemma4Model`/`MLXVLM.Gemma4` is intentionally not added here (it would turn
  on 100-op limits by default for wrapper callers without M5 evidence). This
  branch adds only `prepare()` forwarding in the new
  `Gemma4PrepareForwarding.swift` files, which is inert unless
  `DARKBLOOM_GEMMA4_FUSED_NORMS=1`. Limits affect commit partitioning only,
  not results (`:15-17`).

### Fused norms

- Gate is exact `DARKBLOOM_GEMMA4_FUSED_NORMS == "1"` (`Gemma4FusedNorms.swift:19-24`),
  so the MLX library default is **off**; unset/`0`/other keeps the unfused ops.
- Eligibility (`:39-55`): gate, width 1…4096, GPU, `verifiedFamilies = [17]`
  (M5) (`:28`), measured `RMSNormMeanForm`, default GPU stream, plus the
  `Readiness` self-check that the kernels wrote the unfused ops' bytes. O1-KER
  hardening added the default-stream guard, `Readiness.hasResult` and the
  load-time `warmUp(width:dtype:)` hook, now called from `Gemma4TextModel.prepare()`
  only when fused norms are enabled (`DARKBLOOM_GEMMA4_FUSED_NORMS=1` or the
  test/bench `enabledOverride` scope), plus default-stream guards on the
  attention prologue rotation cache and fused routing; no numeric behavior change.
- Diagnostic sub-switches accepted when fused norms are enabled:
  `DARKBLOOM_GEMMA4_FUSED_EXPERT_SUM=0`,
  `DARKBLOOM_GEMMA4_FUSED_ATTENTION_PROLOGUE=0`,
  `DARKBLOOM_GEMMA4_FUSED_ROUTING=0` (`Gemma4FusedNorms.swift:272-291,441-448`
  at `607a6e8e`; line numbers may shift with hardening).
- The engine uses fused norms only on `forwardTrunk` rows with width ≤16
  (`Gemma4Text.swift:1684-1711,2275-2283`), never on MTP drafters; the d-inf
  provider injects `DARKBLOOM_GEMMA4_FUSED_NORMS=1` (with
  `DARKBLOOM_GEMMA_LAYER_SUBMIT`) on **M5 Ultra only**
  (`d-inf base:ProviderCore/Config/SDKFeatureDefaults.swift:248-258,269,276-280`).
  Operator rollback is `DARKBLOOM_GEMMA4_FUSED_NORMS=0`.

### Compiled feed-forward

- `DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD` is **default on**: absent or
  `1/true/yes/on` compiles; anything else disables
  (`Gemma4CompiledFeedforward.swift:49-55`).
- Sorted expert path is default on (`DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED`,
  `:61-67`). `admitsShape` allows width 1…3, rows ≥1; width 3 only below 64
  assignments outside batch-decode/prefill projection scopes; sorted path for
  ≥64 assignments with `rows * width <= 16` outside those scopes (`:73-92`).
  `canCompile` requires GPU, not expert prefill, bf16 hidden width, admitted
  shape, and no forward shape observation (`:96-106`). O1-KER only corrected
  the stale width comment; behavior unchanged.

### Row-mapped NAX group 32

- `DARKBLOOM_GEMMA4_NAX_ROW_MAP` defaults to `"1"` and enables only on exact
  `"1"` (`Gemma4RowMappedNAX.swift:11-12`). It gates the parent group-64 route.
- `DARKBLOOM_GEMMA4_NAX_GROUP32` enables only on exact `"1"`; unset, `0` and
  every other value leave the parent group-64 behavior
  (`Gemma4RowMappedNAX.swift:15-16`). It is **default off**.
- Group-32 eligibility requires `QuantizedSwitchLinear`, no bias/training,
  affine 4-bit, group 32, `globalScales == nil`, weight `[128,704,352]` uint32
  and scales/biases `[128,704,88]` bf16 (`Gemma4RowMappedNAX.swift:40-47`);
  down projection scales/biases `[128,2816,22]` only with the gate
  (`:49-69`). Group-64 is checked first; mixed group-64/group-32 pair is
  rejected (`:73-96`).
- Separate kernel `gemma4_affine4_row_mapped_staged_group32` with `GROUP = 32`
  (`Gemma4RowMappedNAXKernel.swift:3994-4021`), its own compile/probe latch
  (`:4069-4082`) and pipeline selection (`:4142-4163`). Non-NAX devices
  (including M3) refuse the route before probing; compile failure logs once and
  keeps the stock graph. Dispatch is CBv2 scheduled prefill only
  (`SwitchLayers.swift:1228-1243`). O1-KER added the `globalScales == nil`
  guard to both bank guards and down projection (`Gemma4RowMappedNAX.swift:35,45,56`).
- Production parity Swift suite is test-only: enabled by
  `DARKBLOOM_GEMMA4_NAX_ROW_MAP=1` (default),
  `DARKBLOOM_GEMMA4_NAX_GROUP32=1` and
  `GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1`, and requires GPU + NAX
  (`Tests/MLXLMTests/Kernel/Models/Gemma4RowMappedNAXGroup32Tests.swift:700-745`).
  It asserts bit-identical output to stock for rows 64/65/512/2048, hot/cold,
  fused true/false on the production kernels. Gate-off rollback coverage lives
  in `Gemma4RowMappedNAXGroup32RollbackTests` (`:568-610`).
- Canonical group-32/group-64 ABBA driver and hook contract:
  `scripts/benchmark-gemma4-row-mapped-nax-group32.sh` and
  `docs/benchmarks/gemma4-row-mapped-nax-group32-2026-12-16/README.md`.

### Masked embedder block

- `Gemma4MaskedEmbedder` keeps the dense-weight entry point and adds
  `callAsFunction(hiddenStates:tiedEmbedding:)`, gathering through the tied
  `Embedding` module (`Gemma4MTP.swift:491,594-614`); `applyLMHead` passes
  `model.embedTokens` (`:1194-1198`). This fixes quantized ordered-embedding
  drafters whose `.weight` is packed; the 26B-A4B production assistant config
  has `use_ordered_embeddings: false`, so its path is unchanged. Dense-path
  bytes are covered by `Gemma4AssistantMaskedEmbedderQuantizedTests`.

## Gate and rollback table

| Switch / gate | Default (unset) | Opt-in / effect | Exact rollback |
|---|---|---|---|
| `DARKBLOOM_GEMMA4_CB_OPS` | `100` operations per command buffer for plain decode and ≤8-token MTP rows | Sweep values `0/50/100/200/400/1000`; non-integer or unset => 100 | Default: `=100` or unset. MLX no-limit default: `=0` (or less) |
| `DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS` | on (`1`) for MTP rounds | `1/true/yes/on` keeps limits; any other value disables limits for MTP rounds | Default on: `=1` or unset; off: `=0` |
| `DARKBLOOM_GEMMA4_NAX_ROW_MAP` | `1` (parent group-64 route on) | Whole row-map route | `=0` disables whole route |
| `DARKBLOOM_GEMMA4_NAX_GROUP32` | off (only exact `1` enables) | Group-32 affine-4 banks take group-32 NAX kernel when gate on and row map on | `=0` or unset keeps parent group-64 route; whole route rollback `DARKBLOOM_GEMMA4_NAX_ROW_MAP=0` |
| `GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST` | unset (test-only; not forwarded to service) | `=1` enables Swift production-parity suite when group32 gate on | unset; no production effect |
| `DARKBLOOM_GEMMA4_FUSED_NORMS` | off in mlx (exact `1` enables); provider injects `1` on M5 Ultra only | M5 fused norm chains (family 17, width 1…4096, default stream, Readiness self-check) | `=0` or unset; provider operator `=0`; whole-engine fused chain rollback |
| `DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD` | on (absent or `1/true/yes/on`) | Compiled feed-forward trace width 1…3 / sorted shapes | `=0` or false/no/off |
| `DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED` | on | Sorted expert trace for ≥64 assignments, `rows*width<=16` | `=0` |
| `DARKBLOOM_GEMMA4_FUSED_EXPERT_SUM` / `_FUSED_ATTENTION_PROLOGUE` / `_FUSED_ROUTING` | on only when FusedNorms on | Diagnostic sub-switches (`=0` disables each) | `=0`; outer `DARKBLOOM_GEMMA4_FUSED_NORMS=0` disables all |

What is **default-off**: `DARKBLOOM_GEMMA4_NAX_GROUP32` (group-32 NAX route)
and the `DARKBLOOM_GEMMA4_FUSED_NORMS` gate in mlx (opt-in exact `1`; the
d-inf provider supplies it on M5 Ultra only). No new perf/numeric path in
O1-KER is default-on.

What **stays default**: `DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD` on,
`DARKBLOOM_GEMMA4_CB_OPS=100`, `DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS` on,
`DARKBLOOM_GEMMA4_NAX_ROW_MAP=1` for the parent group-64 route. This branch
does not flip any default; no default flip without M5 evidence and lead
approval.

## Hardening in this branch (no numeric change)

- `Gemma4RowMappedNAX` rejects expert banks carrying `globalScales` in both
  group-64/group-32 gate/up and down-projection guards
  (`Gemma4RowMappedNAX.swift:35,45,56`), closing a latent wrong-scale path.
- `Gemma4FusedNorms` adds the default GPU stream guard to eligibility,
  `Readiness.hasResult(width:dtype:)` and load-time `warmUp(width:dtype:)`
  (`Gemma4FusedNorms.swift:39-69,99-103`), so custom streams keep unfused ops
  and first-use calibration can run at load.
- `Gemma4DecodeCommandBuffers.limit(operations:)` exposes the pure
  value-to-limits mapping for unit tests without changing process env reads
  (`Gemma4DecodeCommandBuffers.swift:39-46`).
- `Gemma4CompiledFeedforward` comment updated to match the actual width 1…3 /
  sorted admission (`Gemma4CompiledFeedforward.swift:73-92`).

## M5 ABBA protocol and acceptance criteria

Driver: `scripts/benchmark-gemma4-kernel-tuning.sh`. It never loads, downloads
or uploads weights, never stops services, runs strictly serial legs wrapped in
`taskpolicy -b nice -n 19`, and requires an external fresh-process eval hook
(`--eval-cmd`) using the sibling group-32 JSON contract extended with
`feature_events` (`route_events`, `workloads` with `ttft_ms`, `prompt_tokens`,
`cached_tokens`, `completion_tokens`, `decode_tok_s`, `output_sha256`, and
observed runtime feature-engagement counts). Missing or failed hook output
aborts; the driver never invents numbers.

Host preconditions: Apple M5 (M5 Ultra preferred, M5 Max supported; non-M5
refused for real runs and for `--dry-run` unless `--force-non-m5` is passed
with `--dry-run` only). `pgrep -fl 'darkbloom|omlx|mlx-server'` must be empty
on the host; never kill owner services, wait for owner clearance. One GPU/Swift
job at a time; Swift builds/tests use `--jobs 4 --disable-automatic-resolution`;
capture head SHA, dirty status, metallib SHA-256, weights manifest/digests,
binary SHA-256, chip/RAM/macOS, load, and all env values.

Families and schedules (fresh process per leg, static gates re-read):

1. **cb-ops sweep**: `DARKBLOOM_GEMMA4_CB_OPS` values `0/50/100/200/400/1000`;
   every non-100 value forms an ABBA pair `A1 baseline(100) -> B2 candidate(v)
   -> B3 candidate(v) -> A4 baseline(100)` on `decode_8192_256` (MTP command
   buffers pinned on; plain decode, MTP rounds not required).
2. **mtp-cb**: `DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=0` reference vs `=1`
   candidate; hook runs decode with MTP enabled (`BENCH_MTP_ENABLED=1`).
3. **fused-norms**: `DARKBLOOM_GEMMA4_FUSED_NORMS=0` reference vs `=1`
   candidate on decode; other switches pinned.
4. **compiled-ff**: `DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=0` reference vs `=1`
   candidate on decode; FusedNorms pinned off.
5. **group32 parity**: `A1 stock (ROW_MAP=0,GROUP32=0) -> B2 candidate
   (ROW_MAP=1,GROUP32=1) -> B3 candidate -> A4 stock`, then `R1 rollback
   (ROW_MAP=1,GROUP32=0)`; all legs set
   `GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1` (test-only) and use the sibling
   workload keys `prefill_4096/8192/16384/32768 + decode_8192_256`. The
   sibling script remains the canonical timing-qualification driver; this
   family is the parity/rollback check and shares its hook contract.

All pins are set explicitly every leg: `MLX_ENABLE_TF32=0`,
`DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`, `NAX_ROW_MAP=1` (set to `0` on group32
stock legs A1/A4; rollback R1 keeps `ROW_MAP=1`), `NAX_GROUP32=0` (unless
relevant candidate),
`CB_OPS=100` (unless cb-ops arm), `MTP_COMMAND_BUFFERS=1` (unless mtp-cb arm),
`FUSED_NORMS=0` (unless fused-norms arm), `COMPILED_FEEDFORWARD=1` (unless
compiled-ff arm); diagnostic sub-switches and NAX gather experiment variables
are unset.

Acceptance criteria (checked by the driver; exit 0 only if all pass):

1. **Exact parity**: within each ABBA pair all four legs have identical
   `output_sha256`, prompt token counts and completion token counts for every
   workload; decode legs report `cached_tokens > 0`; prefill legs report
   `cached_tokens == 0`. The hook should capture greedy and seeded sampled
   output digests; any mismatch is numeric drift and blocks adding a perf claim.
2. **ABBA/same host**: all legs completed on the same host, weights, binary and
   metallib; same-arm decode tok/s drift ≤ 1.0% (`--max-drift-pct`); baseline
   100 spread across the cb-ops sweep ≤ 1.0%.
3. **No regression**: median paired candidate/reference decode tok/s ratio
   ≥ 0.99 (`--max-decode-regression-pct 1.0`); group32 prefill median paired
   stock/candidate TTFT ratio ≥ 0.99 per context
   (`--max-prefill-regression-pct 1.0`). Optional gain checks apply only when
   `--min-decode-gain-pct` / `--min-prefill-gain-pct` > 0.
4. **A/B feature evidence**: every A/B family must report observed
   `feature_events` for its tested gate: reference legs (A1/A4) `== 0` and
   candidate legs (B2/B3) `> 0` for `mtp_command_buffers` (mtp-cb),
   `fused_norms` (fused-norms) or `compiled_feedforward` (compiled-ff); a hook
   that does not show the candidate feature engaged fails qualification.
5. **Group32 route/rollback**: stock `route_events == 0`, candidate
   `route_events > 0`, rollback outputs match stock and rollback
   `route_events == 0` (do not use `--skip-route-event-check` for
   qualification).
6. **Label and decision**: summary records `evidence_class` (`lab` for
   synthetic/engine harness, `production` for HTTP serving path) and
   `self_test`/`measurement_status`; never pool lab and production or across
   chips/weights. `cb-ops` ranking is advisory; the default remains 100 until
   the lead decides on M5 evidence. Any failed check means the gate stays
   default off / the candidate is not adopted.

## Exact M5 lane commands (m5u-sandiego)

Read-only lane audit captured 2026-12-16T05:18Z; the lane is shared and
currently runs oMLX/omlx-server (observed pids 6525/25433) plus other lanes'
Swift builds under `~/w6-mega`. A real run refuses the host while any
`darkbloom|omlx|mlx-server` process runs; never kill owner services. Do not
edit other threads' remote directories.

Observed lane state:

- SSH: `ssh -o BatchMode=yes m5u-sandiego`
- Host: Apple M5 Ultra, 256 GB, macOS 27.2.1, load ~6.5 at audit; Swift 6.4
  via Xcode at `/Users/darkbloom/Applications/Xcode.app`. `/usr/bin/swift` is
  CLT-only and `xcrun --find metal` fails there; use the Xcode toolchain path.
- Own worktree path: `~/w6-mega/o1-ker/wt/mlx-o1-ker` (created 21:18Z;
  verify checkout and pin before building). Other lanes use
  `~/w6-mega/wt/mlx-verify` and `~/w6-mega/wt-bench/mlx`.
- Host lock/serialization: `~/w6-mega/run-agent1.sh <logname> <cmd>` holds
  `~/w6-mega/.host.lock`; one GPU/Swift job at a time.
- Weights (local read-only; never upload/copy):
  - qat-4bit, 15 GB, 3 safetensors:
    `/Users/darkbloom/.cache/huggingface/hub/models--gemma-4-26b-qat-4bit/snapshots/.revision-34f030b1aac6d9459735c2cc81d254cb72a4a6f2714db345619b9e78cc9afefb`
    (cluster copy:
    `/Users/darkbloom/.cache/huggingface/darkbloom-cluster-models/gemma-4-26b-qat-4bit-2026-06-08-r1`)
  - 8bit, 26 GB, 6 safetensors:
    `/Users/darkbloom/.cache/huggingface/hub/models--gemma-4-26b-8bit/snapshots/.revision-34dd3f6eb8bd5153c6d628d94041166b48c4b33f7fca76829155d4287117d23d`
    (cluster copy:
    `/Users/darkbloom/.cache/huggingface/darkbloom-cluster-models/gemma-4-26b-8bit-2026-05-25-r1`)
  - No local Gemma 4 assistant/drafter artifact was found under
    `~/.cache/huggingface` at audit time; MTP cells need a local assistant
    artifact or a synthetic harness.
- Metallib seed:
  `/Users/darkbloom/w6-mega/seed/metallib/mlx.metallib`, SHA-256
  `49145a2c8e5c0951e13d3bb8cb327f96eddcb707e308f573b35148fd1a9f962a`.
  Staging:
  `~/w6-mega/stage-metallib.sh ~/w6-mega/o1-ker/wt/mlx-o1-ker`
  copies the seed into `$(swift build --show-bin-path)/mlx.metallib` and each
  `*.xctest/Contents/MacOS/mlx.metallib` and prints SHA-256.

Build and stage on the lane:

```bash
ssh -o BatchMode=yes m5u-sandiego
export MLX_ENABLE_TF32=0
export XC=/Users/darkbloom/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift
export XD=/Users/darkbloom/Applications/Xcode.app/Contents/Developer
export F=$XD/Platforms/MacOSX.platform/Developer/Library/Frameworks
export U=$XD/Platforms/MacOSX.platform/Developer/usr/lib
export S=$XD/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
cd ~/w6-mega/o1-ker/wt/mlx-o1-ker
taskpolicy -b nice -n 19 $XC build --build-system native --build-tests --jobs 4 \
  --disable-automatic-resolution \
  -Xswiftc -sdk -Xswiftc "$S" -Xswiftc -F -Xswiftc "$F" -Xswiftc -I -Xswiftc "$U" \
  -Xlinker -F -Xlinker "$F" -Xlinker -L -Xlinker "$U" \
  -Xlinker -rpath -Xlinker "$F" -Xlinker -rpath -Xlinker "$U"
~/w6-mega/stage-metallib.sh ~/w6-mega/o1-ker/wt/mlx-o1-ker
# Release hook build: replace `build --build-tests` with `build -c release --build-tests`.
```

Group-32 production parity and rollback suites on M5/NAX:

```bash
# Gate ON production parity (requires NAX; test-only gate):
DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 DARKBLOOM_GEMMA4_NAX_GROUP32=1 \
GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST=1 taskpolicy -b nice -n 19 \
  $XC test --build-system native --skip-build --jobs 4 --disable-automatic-resolution \
  --filter 'Gemma4RowMappedNAXGroup32ProductionParityTests' </dev/null

# Gate OFF rollback suite:
DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 DARKBLOOM_GEMMA4_NAX_GROUP32=0 taskpolicy -b nice -n 19 \
  $XC test --build-system native --skip-build --jobs 4 --disable-automatic-resolution \
  --filter 'Gemma4RowMappedNAXGroup32RollbackTests' </dev/null
```

Measurement driver (after owner clears the provider; external hook writes real
measured JSON per leg):

```bash
scripts/benchmark-gemma4-kernel-tuning.sh --family all \
  --eval-cmd '<your-hook>' --evidence-class lab \
  --out-dir "$HOME/.capy/work/gemma4-kernel-tuning/2026-12-16"

# Canonical group32/group64 timing driver (same hook contract):
scripts/benchmark-gemma4-row-mapped-nax-group32.sh \
  --eval-cmd '<your-hook>' --family both \
  --out-dir "$HOME/.capy/work/gemma4-nax-group32-bench/2026-12-16"
```

Rollback values (exact env; set before process launch):

```bash
DARKBLOOM_GEMMA4_CB_OPS=100                         # default (or unset)
DARKBLOOM_GEMMA4_CB_OPS=0                           # MLX no-limit default
DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=1              # default on (or unset)
DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS=0              # MLX defaults for MTP rounds
DARKBLOOM_GEMMA4_NAX_GROUP32=0                      # group32 rollback (or unset); ROW_MAP stays 1
DARKBLOOM_GEMMA4_NAX_ROW_MAP=0                      # whole row-map route off
DARKBLOOM_GEMMA4_FUSED_NORMS=0                      # mlx default off / provider rollback
DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD=0             # compiled FF rollback
DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED=0      # sorted path rollback
```

## Validation status

No M5 measurements have been taken yet and no performance claim is made.
Validated on the M3 Ultra (non-NAX) host only, with synthetic fixtures and no
GPU, weights or network:

```bash
bash -n scripts/benchmark-gemma4-kernel-tuning.sh                 # OK
scripts/benchmark-gemma4-kernel-tuning.sh --dry-run               # refused on non-M5 (expected)
scripts/benchmark-gemma4-kernel-tuning.sh --dry-run --force-non-m5  # exit 0, plan only
scripts/benchmark-gemma4-kernel-tuning.sh --self-test             # SELF-TEST PASSED (fixture only)
```

`scripts/verify-docs.sh` was not run here because it performs full DocC builds
across every library product (heavy Swift build on this contended M3); docs
changes are Markdown-only. No hardware results are fabricated or implied.
