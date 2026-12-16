Added an offline-validated big-bet qualification harness under `scripts/qualification/` for the `.28`
Qwen4 throughput, Gemma 4 cache-hit and contention/TTFT bets. It runs guarded ABBA blocks around
release `BenchCBv2` campaign receipts with exact commit/build-revision/binary/metallib/weights/prompt
pinning, token-digest equality, MTP/feature route assertions, strict cache-hit and contention command
contracts, paired log-ratio statistics and a generated `.28` qualification matrix with blockers.
GPU/M5 execution remains unrun until an assigned clean lane provides pinned artifacts.

Review hardening: host-global lane lock (not per run directory), mandatory `blocks>=3`, route
expectations and kind-required numeric gates with an always-enforced speedup CI, explicit MTP
`output_parity`, M5 chip scope in plan/manifest/summary/matrix, matrix recomputation from
manifest+samples with summary/identity/chip validation and registry required-gate enforcement,
cpu-light restrictions with recorded busy-host acknowledgement, and checked-in/generated long-context
prompts (4K plus 8K-64K generator).

Follow-up hardening: qualification scope is hard-limited to exact `Apple M5 Max`/`Apple M5 Ultra`
chips in plans and `required_chip_prefixes` in the registry (legacy broad `Apple M5` scope rejected);
plans declare a `min_tokens`/`max_tokens` prompt bucket enforced on campaign receipts and
throughput/parity command outputs and recorded as `prompt_tokens` in summaries/matrix, with a
registry minimum of 4,096 prompt tokens and a 40,000-word generator cap; every sample records its
`chip`; the `plan --chip` flag is documented as offline-preview-only; harness entry points and tests
disable bytecode writes so a clean checkout stays clean; tests cover short-prompt rejection, full
MTP receipts with null/absent parity (not `KeyError`), and a clean-checkout CLI run.
