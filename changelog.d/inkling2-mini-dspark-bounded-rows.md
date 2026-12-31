### Inkling 2 Mini: the DSpark drafter's memory is bounded and charged as such (off by default)

- A request that decodes without drafts queues one feature row per token until its next
  round, so admission charged 30,720 bytes for every token of prompt and output limit.
  The drafter also declared no buffers, and for undeclared state the engine charges every
  byte as its own allocation. A request with a large `max_tokens` reserved many times what
  it could use, and the next one was refused (`capacity_not_guaranteed`).
- With `DARKBLOOM_INKLING2_DSPARK_BOUNDED_ROWS=1`, and once the host has set
  `Inkling2DSparkDrafter.stateLimits` from its engine's scheduler, queued rows are written
  into the context K/V when 64 are waiting and their step has finished, and the drafter
  declares one envelope for its state (`Inkling2DSparkStatePrice`). Per token it covers the
  full-attention layer's K/V in the pool, the 3.5 copies a round holds of it at most
  (measured, 8K to 164K tokens) and the restored checkpoint, which is written piece by piece; a
  constant covers the sliding layers, prompt-chunk rows, queued rows and segment rounding.
- Rounds of several requests then run each request's block over its own context
  (`DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS`): padding holds the longest context once per request.
- Not with `DARKBLOOM_INKLING2_DSPARK_CONTIGUOUS_KV`: its price is unchanged.
- Tokens are unaffected: only drafts can differ. A short request with a small limit is
  charged more than before, because the constant part is charged in full. Unset, nothing
  changes. Tests: `Inkling2DSparkBoundedRowsTests`, which compares MLX's own peak with the
  charge.
