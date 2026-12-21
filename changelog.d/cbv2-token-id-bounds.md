### CBv2: prompt token ids are bounded by the model's token tables

- `EngineV2` refuses a request at admission, before any work and before the
  zero-token fast path, when a prompt id is negative, does not fit `Int32`, or
  is at or past the smallest token table the model indexes directly
  (`CBv2TokenIDOutOfRange`). The bound is the smaller of the new
  `tokenTableRowCount` init argument and the model's own statement
  (`CBv2TokenTableProviding`); `EngineV2.tokenIDLimit` reports it.
- `CBv2TokenTables.read(from:)` reads a model's input tables (`Embedding`
  modules keyed `embed_tokens`, `embeddings` or `embed`) and output heads
  (`Linear` keyed `lm_head`); the language-model adapter states these for the
  model it wraps. Gemma 4 states its main table, bounded by `vocab_size`.
- Gemma 4 maps ids outside `0..<vocab_size_per_layer_input` to row 0 for the
  per-layer table only, as the VLM's `getPerLayerInputs` does; the main lookup
  and multimodal placeholder masks are unchanged.
- The repetition-penalty window stores -1 for a history id outside
  `0..<vocabSize`, and eviction of such a slot decrements nothing (column 0,
  zero decrement), so it never touches another row's counts.
- The Inkling 2 DSpark drafter loads only when its `markov_w1` table has a
  row for every id the target samples (the target's `lm_head` rows) and its
  `vocab_size` is no wider than that. Its first Markov step looks up the
  target's sampled token and later steps look up its drafts. An assistant that
  indexes token tables of its own states them
  (`CBv2MTPAssistantTokenTableProviding`), and
  `CBv2TokenTables.assistantFits(targetLogitsWidth:)` is the rule they are
  held to. `EngineV2` runs plain decode, with the reason in
  `mtpInactiveReason`, when a drafter's stated tables do not fit the output of
  a model that states its tables.
- The DSpark certified draft selection, and the row-limit selection that
  shares its reduction, draft id 0, not -1, for a row with no candidate (a NaN
  bound). The drafter configuration refuses non-positive sizes and head counts
  and an out-of-range `loop_config` instead of trapping.
- Tests: `CBv2TokenIDBoundsTests`,
  `CBv2SamplingTests.testOutOfVocabularyHistoryLeavesOtherRowsCountsAlone`,
  `Inkling2DSparkTokenRangeTests`,
  `Inkling2DSparkCertifiedTests.rowWithoutCandidatesDraftsIdZero` and
  `rowLimitRowWithoutCandidatesDraftsIdZero`.
