# Family inference tuning bench record — 2026-12-16

Status: **hardware runs UNRUN** (no assigned T3-HW GPU lane; numbers below are
CPU-only checks and code-derived expectations, not GPU measurements).

## What is being tuned

Switches are described in [docs/family-inference-tuning.md](../../family-inference-tuning.md).
All are default-off: unset variables (and zero, negative or unparseable numeric
values) keep the parent values.

| family | candidate profile | parent (unset) | reachable through `scripts/family_tuning_bench.py`? |
|---|---|---|---|
| Inkling 2 | `DARKBLOOM_INKLING2_DECODE_CB_OPS=1000`, `DARKBLOOM_INKLING2_MTP_CB_OPS=1000`, `DARKBLOOM_INKLING2_MTP_MAX_DRAFT=5` | decode/MTP `400`, checkpoint draft block | **No** — CBv2/MTP and native Inkling 2 adapter; needs a CBv2 engine runner (UNRUN) |
| GLM5 Next | `DARKBLOOM_GLM5NEXT_DECODE_CB_OPS=400`, `DARKBLOOM_GLM5NEXT_MTP_CB_OPS=400` | `100` / `100` | **No** — CBv2 native GLM5 Next adapter; needs a CBv2 engine runner (UNRUN) |
| Muse Glimmer | `DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS=400`, `DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS=400` | `100` / no speculative limits | **No** — CBv2 Muse Glimmer adapter/DFlash; needs a CBv2 engine runner (UNRUN) |
| MiMo V2.6 | `DARKBLOOM_MIMO_V26_DECODE_CB_OPS=400`, `DARKBLOOM_MIMO_V26_MTP_CB_OPS=400` | no limits / no limits | **No** — CBv2 MiMo V2.6 adapter; needs a CBv2 engine runner (UNRUN) |
| DeepSeek V4 | `DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE=1` | off (host read per attention forward) | **Yes** — model-level forward through `mlx-server`'s `MLXModelContainerEngine` (still UNRUN) |

Candidates are starting points for hardware ABBA, not claims. Inkling 2's
source comment records 400 and 1,000 about 10% faster than 100 on an M5 Max
for one and eight streams (existing measurement, not rerun here). Large
command-buffer operation counts keep more work in flight and raise peak GPU
memory; measure peak memory before exceeding the candidates.

## Harness

`scripts/family_tuning_bench.py` starts its own `mlx-server` for each profile
on a private port, waits for `/health`, runs a fixed streaming chat request
(`temperature: 0`, `max_tokens: 256`, prompt built from a fixed paragraph
repeated 32 times) and records TTFT, total time, streamed chunks, usage
completion tokens, decode tok/s, end-to-end tok/s and the SHA-256 of the
content text. The summary prints `text_parity=MATCH|MISMATCH` between parent
and tuned text hashes. Each profile gets a fresh process because every switch
is read once. The default sequence is ABBA: parent, tuned, tuned, parent,
repeated `--runs` times.

`mlx-server` uses the single-request `MLXModelContainerEngine`. It reaches the
DeepSeek V4 model-level sink-flag cache, but it does not reach CBv2 adapters,
MTP round drivers or the native model adapters carrying the Inkling 2, GLM5
Next, Muse Glimmer and MiMo V2.6 switches. The script rejects those families
with a message instead of measuring through the wrong engine; a CBv2 engine
benchmark runner is needed for them and is not provided by this harness.

Example (requires an assigned GPU lane and built `.build/release/mlx-server`;
do not run on a Mac that is running oMLX or a Darkbloom provider):

```sh
python3 scripts/family_tuning_bench.py \
  --family deepseek \
  --server-bin .build/release/mlx-server \
  --model /path/to/deepseek-v4-model \
  --runs 2 --requests 2 --max-tokens 256 \
  --out deepseek-v4-abba.jsonl
```

Report median TTFT and decode tok/s for parent versus tuned with `--runs >= 2`,
plus `text_parity=MATCH` (greedy text hash parity); a CBv2 runner must add
token-id parity from the engine for the other four families.

## Unrun hardware matrix

| family | profile | runner | status |
|---|---|---|---|
| Inkling 2 | parent vs tuned CB ops / draft cap | CBv2 engine runner needed | UNRUN |
| GLM5 Next | parent vs tuned decode/MTP CB ops | CBv2 engine runner needed | UNRUN |
| Muse Glimmer | parent vs tuned decode/MTP CB ops | CBv2 engine runner needed | UNRUN |
| MiMo V2.6 | parent vs tuned decode/MTP CB ops | CBv2 engine runner needed | UNRUN |
| DeepSeek V4 | parent vs sink flag cache | `scripts/family_tuning_bench.py` | UNRUN |

Expected mechanism (code-derived, not measured): MLX's defaults commit a
command buffer at 40–50 operations or 40–50 M input elements; decode steps
carry expert banks and 64 MiB KV segments, so raising operations to 400 commits
buffers later and lets the CPU encode ahead. Inkling 2's source comment
records 400/1,000 as about 10% faster than 100 on M5 Max. DeepSeek V4's parent
computes `attn_sink.sum().item(Float.self)` at four attention sites per forward,
so with 43 layers a decode token forces a host read per layer; caching the
boolean removes those repeated reads while keeping the selected branch.

## CPU-only evidence run here

`swiftc -O` compiled `Libraries/MLXLLM/Models/FamilyInferenceTuning.swift` with
a standalone assertion/benchmark program (`~/.capy/work/W2-82/scratch/main.swift`):

```
PASS: FamilyInferenceTuning standalone parser checks
CPU bench: 1,000,000 x 8 parse calls in 0.874855334 seconds
```

`swiftc -parse` returned 0 for every added/edited Swift source and test file.
`python3 -m py_compile scripts/family_tuning_bench.py` returned 0, and invoking
the harness with `--family glm5next` returns 2 with the CBv2-engine refusal
message before starting a server. The full package test build
(`FamilyInferenceTuningTests` and `DeepseekV4SinkCacheTests`) was not run on
this shared host (no package `.build`, shared machine overload); use the
repository's xcodebuild/CI test workflow or an assigned lane. No GPU/M5
measurement is claimed.
