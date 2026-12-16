### MTP: opt-in batched grammar verification draws the verify columns together

- Grammar-aware MTP verification sampled each committed verify column through
  the ordinary sampler, then synchronized the host to read that column's token
  before building the next column's grammar mask. A constrained row therefore
  paid one host readback per verified column (and, on a native-tracked GLM
  engine, one blocking eval plus native work submission per column), even
  though the target's raw `[B, 1+k, vocab]` verify logits were already one
  tensor.
- `CBv2MTPConfig.batchedGrammarVerification` (default off;
  `DARKBLOOM_CBV2_MTP_GRAMMAR_BATCH=1/true/yes/on` opts in) lets a constraint
  that opts into the new pure `allowsSpeculativeGrammarPreview` /
  `previewNextState` contract build every column's allowed mask from the draft
  prefix before sampling, draw all columns through the same sampler pipeline
  and per-request keyed RNG, and read the lazy `[rows, limit]` tokens back in
  one host sync (one native work submission on native engines). Committed
  tokens then replay the same per-column `nextState` calls and mask failures as
  the serial walk, so grammar state, failures, tokens and KV/assistant state are
  unchanged. Existing `nextState` implementations are never called on rejected
  drafts.
- Any constraint without preview support, an admitted draft with a nil preview
  transition (including a constraint that advertises preview but leaves
  `previewNextState` unimplemented), a non-finite verify window, or an
  unqualified sampler falls back to the serial per-column walk (fail closed;
  later columns are never opened unmasked). Default-off behavior is
  byte-for-byte the parent path. No speed claim is made without M3 and M5 ABBA
  receipts.
- Scope caveat: this branch is SDK infrastructure only. No in-repo production
  constraint implements the preview opt-in yet (production constraints live in
  the provider), and the provider LaunchAgent does not forward
  `DARKBLOOM_CBV2_MTP_GRAMMAR_BATCH`; until a provider constraint adopts pure
  preview equality and the provider forwards/configures the switch, enabling it
  keeps every production row on the serial fallback and changes no tokens.
