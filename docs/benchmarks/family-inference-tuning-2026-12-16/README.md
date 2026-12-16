# Family inference tuning bench record — 2026-12-16

Status: **hardware runs UNRUN** (no assigned T3-HW GPU lane; numbers below are
CPU-only checks and code-derived expectations, not GPU measurements).

## What is being tuned

Switches are described in [docs/family-inference-tuning.md](../../family-inference-tuning.md).
All are default-off: unset variables keep the parent values.

| family | tuned profile used by the harness | parent (unset) |
|---|---|---|
| Inkling 2 | `DARKBLOOM_INKLING2_DECODE_CB_OPS=1000`, `DARKBLOOM_INKLING2_MTP_CB_OPS=1000`, `DARKBLOOM_INKLING2_MTP_MAX_DRAFT=5` | decode/MTP `400`, checkpoint draft block |
| GLM5 Next | `DARKBLOOM_GLM5NEXT_DECODE_CB_OPS=400`, `DARKBLOOM_GLM5NEXT_MTP_CB_OPS=400` | `100` / `100` |
| Muse Glimmer | `DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS=400`, `DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS=400` | `100` / no speculative limits |
| MiMo V2.6 | `DARKBLOOM_MIMO_V26_DECODE_CB_OPS=400`, `DARKBLOOM_MIMO_V26_MTP_CB_OPS=400` | no limits / no limits |
| DeepSeek V4 | `DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE=1` | off (host read per attention forward) |

Candidates are starting points for hardware ABBA, not claims. Inkling 2's
source comment records 400 and 1,000 about 10% faster than 100 on an M5 Max
for one and eight streams (existing measurement, not rerun here).

## Harness

`scripts/family_tuning_bench.py` starts its own `mlx-server` for each profile
on a private port, waits for `/health`, runs a fixed streaming chat request
(`temperature: 0`, `max_tokens: 256`, prompt built from a fixed paragraph
repeated 32 times) and records TTFT, total time, streamed chunks, usage
completion tokens, decode tok/s and end-to-end tok/s in JSONL. Each profile
gets a fresh process because every switch is read once. The default sequence
is ABBA: parent, tuned, tuned, parent, repeated `--runs` times.

Example (requires an assigned GPU lane and built `.build/release/mlx-server`;
do not run on a Mac that is running oMLX or a Darkbloom provider):

```sh
python3 scripts/family_tuning_bench.py \
  --family glm5next \
  --server-bin .build/release/mlx-server \
  --model /path/to/glm5next-model \
  --runs 2 --requests 2 --max-tokens 256 \
  --out glm5next-abba.jsonl
```

Repeat with `--family inkling2|muse|mimo|deepseek` and the family's model and
MTP arguments (`--server-arg ...`). Report median TTFT and decode tok/s for
parent versus tuned with `--runs >= 2`, plus token-parity checks (greedy output
equal with the switches off and on) from the same build.

## Unrun hardware matrix

| family | profile | status |
|---|---|---|
| Inkling 2 | parent vs tuned CB ops / draft cap | UNRUN |
| GLM5 Next | parent vs tuned decode/MTP CB ops | UNRUN |
| Muse Glimmer | parent vs tuned decode/MTP CB ops | UNRUN |
| MiMo V2.6 | parent vs tuned decode/MTP CB ops | UNRUN |
| DeepSeek V4 | parent vs sink flag cache | UNRUN |

Expected mechanism (code-derived, not measured): MLX's defaults commit a
command buffer at 40–50 operations or 40–50 M input elements; decode steps
carry expert banks and 64 MiB KV segments, so raise operations to 400 commits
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
CPU bench: 1,000,000 x 7 parse calls in 2.524836375 seconds
```

`swiftc -parse` returned 0 for every added/edited Swift source and test file.
The full package test build (`swift test --filter FamilyInferenceTuningTests`
and the kernel suite `DeepseekV4SinkCacheTests`) was not run on this shared
host (no package `.build`, shared machine load); CI or an assigned lane runs
them. No GPU/M5 measurement is claimed.
