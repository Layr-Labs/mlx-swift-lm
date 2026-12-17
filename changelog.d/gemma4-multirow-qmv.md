### Gemma 4: opt-in multi-row quantized projection for the LM head

- `DARKBLOOM_GEMMA4_MULTIROW_QMV=1` (exact `1` only; default off) lets the
  explicit Gemma 4 decode/prefill projection route (`Gemma4BatchDecodeProjection`)
  read each affine 4/8-bit group-64/group-32 weight block once per
  threadgroup tile and apply it to two (4-bit) or four (8-bit) input rows.
  Each output row keeps the parent single-row `qmv` expressions, block and
  lane order, FP32 accumulation and `simd_sum` reduction; the route is limited
  to outputs of at least 65,536 rows (the 262,144-row LM head), M ≥ 2, widths
  that are multiples of 256 (4-bit not 512-aligned), default GPU stream and
  BF16/FP16 inputs. The first use per `(bits, group, dtype)` compares probe
  bytes with the parent broadcast `quantizedMM`; a compile error or mismatch
  logs once and keeps the parent route. Unset or any value other than `1`
  keeps the parent bytes and launches with no new code running.
- `Tests/MLXLMTests/Kernel/Models/Gemma4MultiRowQMVTests.swift` covers switch
  parsing, guards, byte parity for linear/embedding/prefill frames across
  bits 4/8, groups 64/32, BF16/FP16 and M 2/3/4/8, and readiness fallback on a
  broken or byte-different kernel.
- `Tests/MLXLMTests/Kernel/Models/Gemma4MultiRowQMVProbeTests.swift` adds the
  per-geometry probe suite: production readiness for all 8 `(bits, group,
  dtype)` geometries with broken-kernel isolation; 192-case byte parity over
  widths 256/2816/5376 and odd input-row tails 2/3/4/5/7/8/9/13; production
  shapes `N=65,536` × `K=2,816`, `N=262,144` × `K=256`, and the 262,144 ×
  2,816 LM head; decode linear/embedding and prefill frames across geometries;
  guard-fallback cases (width, rows, dtype, shape, CPU device, custom stream,
  nil biases, `globalScale` parity, subclass override); and real-environment
  on/off rollback. `scripts/gemma4_multirow_qmv_geometry_probe.py` runs both
  arms, verifies 389 receipt lines per arm and writes a JSON/Markdown receipt;
  its `--self-test`/`--plan` are CPU-only. On M5 Ultra (T3-HW, 2026-12-16)
  the debug test build passed and the probe passed both env arms (389/389
  lines each; existing `Gemma4MultiRowQMVTests` 5/5); M5 ABBA and real-model
  parity remain unrun. Known residual (pre-existing SW-26): the hook's
  `globalScale == nil` guard is bypassed on fallthrough to
  `supports`→`project`→`Gemma4MultiRowQMV.project`; the probe checks on/off
  parity only, no production code changed.
- The M3 Ultra Python lab harness (`scripts/gemma4_multirow_qmv_lab.py`,
  `--parity`: 252/252 bit-exact against the pinned parent `qmv` source)
  measured 1.5–1.9x (4-bit) and 3.2–3.4x (8-bit) at M=4/8 on the 262,144-row
  head; the per-geometry Swift probe passed on M5 both arms (see above) while
  M5 ABBA and real-model parity remain unrun. See
  `docs/benchmarks/gemma4-multirow-qmv-2026-12-16/README.md`.
