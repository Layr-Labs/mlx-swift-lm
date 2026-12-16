### Exact certified LM head for Gemma 4 (default off)

- Gemma 4's tied 8-bit affine group-64 LM head can take single-row greedy CBv2
  decode steps through the existing certified-token seam
  (`CBv2CertifiedTokenModel` / `CBv2CertifiedTokenRequest`). At warm (gate on
  only) it builds a 6-bit affine group-64 proxy of the dequantized embedding
  (about 600 MB for the 26B head vs 784 MB for the 8-bit head) with per-row
  residual/norm bounds, bounds every vocabulary row through a monotone softcap
  envelope, exacts every proven candidate (capped at 65,536; typically the
  high-bound tail) with the model's own packed 8-bit `quantizedMM` layout, and
  certifies the greedy token only when it beats the second candidate and the
  excluded-row bound by a strict margin with the exact logits inside their
  intervals. Any uncertainty, non-finite/huge hidden row, non-positive softcap
  or unsupported geometry declines the offer and runs the full projection.
  Temperature-only, mixed and multi-row (rows > 1) offers are declined in v1
  and keep the full projection, so all token streams equal the parent.
- Prefill-phase steps are guarded at the offer source (decode phase only): a
  one-token prompt or one-token final prompt chunk is decode-shaped but still
  computes prompt tokens, so it never receives an offer (`EngineLoopV2`,
  `CBv2CertifiedTokens`, `DefaultSamplerV2`, plus the model's
  `request.decodePhase` check). EngineV2 can still launch one optimistic
  chained-decode successor before finalizing, which is pure decode and is
  discarded at `maxTokens`; the tests record offers to assert only
  decode-phase offers occur and the prefill step itself never offers.
- `DARKBLOOM_GEMMA4_CERTIFIED_HEAD=1` enables it; **unset or `0` (default)
  runs the parent path unchanged** with no head built, no proxy allocated and
  no kernel compiled. `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=1` is the
  test/benchmark switch that declines every offer. `DARKBLOOM_CERTIFIED_TOKENS=0`
  disables the seam for all models.
- Scope: tied (`lmHead == nil`), non-tensor-parallel Gemma 4 models with a
  quantized 8-bit affine group-64 bf16 tied embedding, hidden width a multiple
  of 256, vocab multiple of 8 and softcap > 0; certified steps are
  `rows == 1` greedy only. The production catalog
  `gemma-4-26b-qat-4bit` checkpoint has a 4-bit group-64 tied embedding and is
  explicitly unsupported in v1: gate on is an exact no-op there
  (`certified_support == false`, no head build, no offers, zero certified
  steps, parent-identical tokens). Top-k/top-p/min-p on sampled rows, penalties, logit
  bias, logprobs, token constraints, reasoning budgets, prefill, MTP
  verify/draft and vision prefill never take the offer and stay on the full
  projection; temperature-only and rows > 1 offers count a fallback and stay
  exact on the full projection.
- Tests: `Gemma4CertifiedHeadEquivalenceTests` (single-row greedy certification
  for prompts/seeds, rows 2-4 and temperature/mixed fallback, top-k/top-p/
  penalty/bias/logprobs no-offer, NaN/huge hidden fallback, rollback and forced
  fallback through a tiny Gemma 4 fixture and `EngineV2`),
  `Gemma4CertifiedHeadFallbackTests`, and the opt-in
  `Gemma4CertifiedHeadRealModelTests` for a local 26B 8-bit checkpoint.
  Benchmark harness: `benchmarks/gemma4-certified-lm-head.sh`.
- M3 Ultra prototype measurement (Python MLX, synthetic 262144x2816 weights,
  not the compiled Swift path): full 8-bit head product 1.39 ms vs 6-bit proxy
  1.25 ms; candidate counts 2400-6900; exact candidate bits equal to full
  projection; 2/3 sampled hidden rows certified.
- M5 Ultra release receipts at `c8e7bc99` (gemma-4-26b-8bit, 64 greedy + 64
  sampled steps, mirrored ABBA across fresh release processes): token hashes
  identical across all cells, 62/64 greedy steps certified, but greedy decode
  TPS was 53.4/53.3 certified vs 59.4/63.4 baseline and 70.9/70.4 force
  fallback (sampled ~70 TPS all cells). The extra host readbacks/scan in
  `select` serialize decode and outweigh the ~184 MB head-byte saving, so the
  certified path is **slower** than the parent projection in release and is
  not shippable as a speed path; keep `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` default
  OFF. The debug 4.42 vs 19.27 TPS was a debug-build artifact in magnitude; the
  release direction is still negative. The production qat-4bit cell is
  unsupported (`head_geometry_supported=false`, zero offers/steps, baseline
  token hashes).
- Provider LaunchAgent forwarding for `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` and
  `DARKBLOOM_CERTIFIED_TOKENS` is owned by T3-CB-dinf (IMP-529) on the
  d-inference side; `_FORCE_FALLBACK` is test-only and must not be forwarded.
