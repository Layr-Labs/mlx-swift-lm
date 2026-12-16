### MTP × KV quantization × chunk geometry combination search and ABBA plan

- Added `scripts/mtp_kv_chunk_search.py`, an offline combination search and
  benchmark-plan generator over MTP depth/exact switches, live KV quantization
  profiles (`native`, `k8v8`, `k8v4`, `balanced`) and prompt chunk geometry
  (fixed grid, prefill chunk, solo stripe). It models exact packed KV byte
  identity and recent-band memory, enumerates eligible combinations with a
  216-scenario uncertainty grid, and emits a G0–G4 token-parity/quality-gated
  ABBA arm matrix and schedule. No inference code, default, serving profile or
  switch changed; GPU/M5 measurements remain unrun.
- Added `scripts/test_mtp_kv_chunk_search.py` (stdlib `unittest`) covering byte
  ratios/identities, recent-band and sliding-window memory, committed-token
  and cost model, chunk prior shape, gate classification, determinism, ABBA
  schedules and receipt calibration.
- Added `docs/benchmarks/mtp-kv-chunk-combination-plan-2026-12-16/README.md`
  with the knob catalog, interaction matrix, ranked candidate hypotheses,
  proposed quality thresholds, dispatch-site checklist and unrun evidence list.
