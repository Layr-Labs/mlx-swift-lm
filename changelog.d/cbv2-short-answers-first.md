### Short answers can write first (CBv2, opt-in)

- With `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST=1` a text answer writes its first 200
  tokens (`16`...`2048` sets how many) while image jobs beside it wait. The wait is
  the pause a slow reader causes: the request keeps its slot, memory and state. A
  job waits only after its own first 64 tokens, at most 1.5 s at a stretch, and then
  writes at least three times as long as it waited.
- While they wait, the jobs take part in one common step every 150 ms, so that no
  stream stands still for longer (`DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS`:
  `50`...`1000`; `0` lets them wait without a break).
- Off unless set. It acts only where arrival order does
  (`DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL`).
