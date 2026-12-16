# Gemma 4 row-mapped NAX affine group-32 prefill

This change extends the guarded Gemma 4 row-mapped NAX prefill route from
[the 2026-10-26 group-64 report](../gemma4-row-mapped-nax-2026-10-26/README.md)
to affine 4-bit expert banks with group size 32 (Google's QAT lattice).
**No M5 measurements have been taken yet.** This document defines the harness,
gate/rollback values and acceptance criteria to run on an M5 Ultra or M5 Max.
It is a plan and contract, not a performance result.

## Scope

The route keeps the parent geometry, guards and stream contract: H2816 / F704 /
E128 Gemma 4 MoE GeGLU profile, topK 8, BF16 activations, 64–2048 tokens,
ordinary untraced arrays and the default GPU stream. The tokens, topK, row
bounds and stream checks are in `Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:78-84`;
the stock-module dispatch guard is in `Libraries/MLXLMCommon/SwitchLayers.swift:1228-1243`.

Group-32 bank shapes:

- Gate/up: affine 4-bit, group size 32, `weight` `[128, 704, 352]` uint32 and
  `scales`/`biases` `[128, 704, 88]` bfloat16
  (`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:40-47`).
- Down: `weight` `[128, 2816, 88]` uint32 and `scales`/`biases` `[128, 2816, 22]`
  bfloat16; group size 32 is accepted only when the group-32 gate is on
  (`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:49-68`, specifically `:63,:66`).

The parent group-64 shapes stay `[128, 704, 44]` for gate/up
(`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:31-38`) and `[128, 2816, 11]`
for down (`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:49-68`).

`tryPair` selects the group-64 branch first when both gate/up banks are group 64;
otherwise, with the group-32 gate on and both gate/up banks matching group 32,
it selects the group-32 branch. Anything else returns nil
(`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:85-92`).

The group-32 route has a separate Metal kernel
`gemma4_affine4_row_mapped_staged_group32` with `GROUP = 32`
(`Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift:3993-4021`, name at
`:3995`, `GROUP` at `:4002`). It uses the same staged row-mapped implementation
as group 64 (`Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift:3985`), with
its own pipeline and availability probe in `Kernels.projectionGroup32` /
`availableGroup32` (`Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift:4035-4036`,
`:4069-4082`) and `pair` selects it for group size 32
(`Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift:4142-4163`). If Metal
cannot compile or build that kernel, the probe logs once and returns false
(`Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift:4069-4082`), `tryPair`
returns nil (`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:103-109`) and the
caller keeps the stock graph (`Libraries/MLXLMCommon/SwitchLayers.swift:1231-1239`).

## Gate and exact rollback

Both settings are process-wide static constants read once at launch:

| Purpose | `DARKBLOOM_GEMMA4_NAX_ROW_MAP` | `DARKBLOOM_GEMMA4_NAX_GROUP32` | Result |
|---|---|---|---|
| Parent group-64 route (default) | unset or `1` | unset, `0`, or anything other than `1` | Group-64 behavior unchanged; group-32 banks stay on the stock path |
| Group-32 opt-in candidate | unset or `1` | exact `1` | Group-32 gate/up/down eligible for the row-mapped NAX route |
| Group-32 rollback to parent | unset or `1` | unset or `0` | Group-32 banks rejected by guards; stock core path, byte-for-byte parent behavior |
| Whole route off | `0` | any | Original stock route for group 64 and group 32 |

`DARKBLOOM_GEMMA4_NAX_ROW_MAP` defaults to `"1"` and enables only on exact
`"1"` (`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:10-12`).
`DARKBLOOM_GEMMA4_NAX_GROUP32` enables only on exact `"1"`; unset and every
other value, including `0`, leave it off
(`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:13-16`). The gate must be set
before the process starts; changing it after launch has no effect.

## Numeric parity expectation

No numeric drift is expected. The group-32 kernel is described in source as
"Same staged arithmetic and schedule, but group-32 scale/bias indexing"
(`Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift:3993-4021`), takes the
same group/bit template parameters (`:4015`) and uses the same gate/up pair
preconditions (`:4149-4153`). The compiled GeGLU, down projection, weighted
reduction and attention/cache operations are unchanged
(`Libraries/MLXLMCommon/SwitchLayers.swift:1240-1242`).

Parity acceptance is bit-exact emitted output/token sequences against the stock
path for both group-32 and group-64 comparisons, including identical prompt and
completion token counts. If any output differs, treat it as numeric drift: do
not ship based on timing; continue only with an explicitly approved quality
proof (teacher-forced NLL/perplexity, max logit error and first greedy
divergence under the crew change rules). The bench script requires matching
SHA-256 output digests and has no automatic tolerance waiver.

Existing synthetic and checkpoint test harnesses are group-64 shaped in this
tree (`Tests/MLXLMTests/Kernel/Models/Gemma4RowMappedNAXProductionTests.swift:109-124`,
`Tests/MLXLMTests/Integration/Gemma/Gemma4CheckpointRowMapProductionTests.swift:37,44-46`);
they must be paired with group-32 coverage (and the group-32 gate added to the
lane check at `Tests/MLXLMTests/Kernel/Models/Gemma4RowMappedNAXProductionTests.swift:99-107`)
before M5 qualification.

## M3 limitation

The M3 Ultra has no NAX matrix units. The production kernels set
`requiresNAX: true` (`Libraries/MLXLMCommon/Gemma4RowMappedNAXKernel.swift:4133-4135`)
and `tryPair` refuses when `GPU.gemma4ExpertQMMDiagnostics().naxAvailable` is
false (`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:95-96`). On a non-NAX
device the route returns nil and `projectGemma4RowMappedExperts` falls back to
the original graph (`Libraries/MLXLMCommon/SwitchLayers.swift:1231-1243`).

Therefore this M3 can verify only static properties and harness behavior; it
cannot measure group-32 or group-64 row-mapped NAX speed, parity or dispatch.
Do not report M3 timings as evidence for this route. The bench driver refuses
real runs on non-M5 hosts; only `--dry-run` and `--self-test` are intended for
non-M5 validation.

## M5 bench plan

### Harness and assumptions

`scripts/benchmark-gemma4-row-mapped-nax-group32.sh` drives a paired ABBA
comparison for group-32 vs stock and group-64 vs stock on one M5 Ultra or M5
Max. It assumes:

- One quiet host for every leg, the same model/weights, same built binary and
  Metal library, same macOS/Metal library and same request corpus in both arms.
- Each leg is a fresh process (the process-wide gate must be re-read), invoked
  by the external `--eval-cmd` hook; the hook must honor the inherited gate
  environment variables and must not override them.
- The hook is either a synthetic weight/model harness that builds the exact
  H2816/F704/E128 affine4 group-32 (or group-64) banks with topK 8 and 64–2048
  tokens, or an LLM/HTTP eval hook that talks to the serving endpoint with the
  same model and greedy/fixed-seed outputs.
- The hook reports the real measured numbers and route evidence; the driver
  never synthesizes values and aborts if a hook fails or writes no JSON.

The hook receives `BENCH_FAMILY`, `BENCH_ARM`, `BENCH_LEG`, `BENCH_WORKLOADS`,
`BENCH_PREFILL_CONTEXTS`, `BENCH_DECODE_PROMPT_TOKENS`,
`BENCH_DECODE_MAX_TOKENS`, `BENCH_JSON_OUT` and `BENCH_ROLLBACK_LEG`, plus the
gate variables for the leg. It must write one JSON object to `$BENCH_JSON_OUT`:

```json
{
  "route_events": 0,
  "workloads": {
    "prefill_4096":  {"ttft_ms": 0.0, "prompt_tokens": 4096, "cached_tokens": 0, "output_sha256": "<64 hex>"},
    "prefill_8192":  {"ttft_ms": 0.0, "prompt_tokens": 8192, "cached_tokens": 0, "output_sha256": "<64 hex>"},
    "prefill_16384": {"ttft_ms": 0.0, "prompt_tokens": 16384, "cached_tokens": 0, "output_sha256": "<64 hex>"},
    "prefill_32768": {"ttft_ms": 0.0, "prompt_tokens": 32768, "cached_tokens": 0, "output_sha256": "<64 hex>"},
    "decode_8192_256": {"ttft_ms": 0.0, "prompt_tokens": 8192, "cached_tokens": 8192, "completion_tokens": 256, "decode_tok_s": 0.0, "output_sha256": "<64 hex>"}
  }
}
```

`output_sha256` must hash the complete emitted token sequence/output for that
workload with the same method in every arm and leg. Prefill token counts may be
the tokenizer's actual count at or above the requested context; cached tokens
must be `0` for cold prefill. The decode workload uses a warm cached prompt of
at least 8192 tokens and a 256-token completion limit; use the same decode
metric definition in every leg (for example the HTTP decode proxy
`(completion_tokens - 1) / (last_frame_time - first_frame_time)` used in the
existing reports, or an engine timer from a synthetic harness, but never mix
definitions). `route_events` must count the row-mapped route evidence observed
in that leg (for example constructed `v2.gemma4.nax.row_map` pairs from
`Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift:122` or equivalent dispatches):
stock must report 0 and row-map candidates must report greater than 0.

### ABBA legs

Per family, fresh process each leg: `A1 stock → B2 candidate → B3 candidate →
A4 stock`. Group 32 also runs one `R1 rollback` leg after the ABBA legs; it is a
parity/route check and is not included in speed ratios.

| Family | Arm | `DARKBLOOM_GEMMA4_NAX_ROW_MAP` | `DARKBLOOM_GEMMA4_NAX_GROUP32` |
|---|---|---|---|
| group32 | stock (A1/A4) | `0` | `0` |
| group32 | candidate (B2/B3) | `1` | `1` |
| group32 | rollback (R1) | `1` | `0` |
| group64 | stock (A1/A4) | `0` | `0` |
| group64 | candidate (B2/B3) | `1` | unset |

### Commands

Static checks that need no weights or GPU (run on any host, including M3):

```bash
bash -n scripts/benchmark-gemma4-row-mapped-nax-group32.sh
scripts/benchmark-gemma4-row-mapped-nax-group32.sh --dry-run
scripts/benchmark-gemma4-row-mapped-nax-group32.sh --self-test
```

Real M5 Ultra / M5 Max run (after building the exact head and weights on that
M5 host):

```bash
scripts/benchmark-gemma4-row-mapped-nax-group32.sh \
  --eval-cmd 'path/to/gemma4-eval-hook.sh' \
  --out-dir "$HOME/.capy/work/gemma4-nax-group32-bench/2026-12-16" \
  --family both
```

Optional thresholds: `--max-drift-pct` (default 1.0), `--max-decode-regression-pct`
(default 1.0), `--max-prefill-regression-pct` (default 1.0), `--min-prefill-gain-pct`
(default 0.0). The run writes each leg's `result.json`/`hook.log` and a
`summary.json`; no values are filled in if a hook fails.

### Acceptance criteria

1. **Exact parity**: for both families and every workload, all four ABBA legs
   have identical `output_sha256`, prompt token counts and completion token
   counts; prefill legs report `cached_tokens == 0`, decode legs report
   `cached_tokens > 0`. Group-32 rollback (`R1`) matches stock digests/tokens
   and reports `route_events == 0`.
2. **Route ran**: stock legs report `route_events == 0`; group-32 and group-64
   candidate legs report `route_events > 0` (or the `--skip-route-event-check`
   opt-out, which must not be used for qualification).
3. **ABBA / same host / same weights**: both orderings completed on the same
   host, weights, binary and Metal library; same-arm decode tok/s drift at most
   1.0% (`--max-drift-pct`); median paired candidate/stock decode tok/s ratio at
   least 0.99 (`--max-decode-regression-pct 1.0`, no more than 1% regression).
4. **Prefill 4K–32K uncached TTFT**: at each of 4096/8192/16384/32768 tokens the
   median paired stock/candidate TTFT ratio (stock TTFT ÷ candidate TTFT, > 1
   means candidate faster) must be at least 0.99 (no more than 1% regression,
   `--max-prefill-regression-pct`), and at least one context must exceed 1.0
   (`--min-prefill-gain-pct`). Report every context's forward/reverse ratio,
   median ratio and gain; do not pool contexts or reuse the historical group-64
   numbers from the 2026-10-26 report as a group-32 result.
5. Any failed check means the gate stays default OFF; fix the cause or keep the
   parent path. No M5 result is claimed until a real hook run produces a
   qualified `summary.json` under the M5 host and exact head SHA.

## Validation status

No M5 measurements have been taken yet, and no performance claim is made for
group 32 or group 64. On the M3 (non-NAX) host, only `bash -n`, `--dry-run` and
`--self-test` are used to validate the harness; those runs exercise scheduling,
gate environment propagation, analysis and negative rejection with a synthetic
fixture and never load weights or claim hardware measurements.
