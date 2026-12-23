### Inkling 2 Mini: the DSpark drafter's memory is bounded and charged as such (off by default)

- A request that decodes without drafts queues one feature row per token until its next
  round, so admission charged 30,720 bytes for every token of prompt and output limit.
  The drafter also declared no buffers, and for undeclared state the engine charges every
  byte as its own allocation. A request with a large `max_tokens` reserved many times what
  it could use, and the next one was refused (`capacity_not_guaranteed`).
- With `DARKBLOOM_INKLING2_DSPARK_BOUNDED_ROWS=1` queued rows are written into the context
  K/V once 64 are waiting, after their step has finished, and the drafter declares one
  envelope for its state (`Inkling2DSparkStatePrice`): the full-attention layer's K/V per
  token, and a constant for the sliding layers, prompt-chunk rows and queued rows.
- Tokens are unaffected: only drafts can differ. A short request with a small limit is
  charged more than before, because the constant part is charged in full. Unset, nothing
  changes. Tests: `Inkling2DSparkBoundedRowsTests`.
