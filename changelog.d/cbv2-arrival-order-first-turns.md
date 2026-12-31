### Short answers behind a long prompt are finished early (CBv2 arrival order)

- A short prompt already got its first token while a long one was read, but then
  wrote only in the few steps between the long prompt's chunks. An answer with
  fewer than 64 tokens now gets up to 8 decode-only steps after each chunk. The
  long prompt pays for at most one added step per 4,096 of its tokens; another
  short prompt that waits still goes first; prompts are cut where they were.
- `DARKBLOOM_CBV2_ARRIVAL_ORDER_FIRST_TURNS=0` (or `false`, `no`, `off`; read
  once per process) turns it off, `2`...`32` sets the steps. It acts only where
  arrival order does (`DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL`).
