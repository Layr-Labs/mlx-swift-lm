### Arrival-order prefill asks for the room a short prompt needs

- `arrivalOrderHasRoom` asked `hasHeadroom`, which prices the largest growth
  step for every token. For a model with large sequence state, such as
  Qwen4-35B-A3B, only very small prompts then went ahead of a long one. It now
  asks `CBv2StepCapacity.canReserve(id:additionalTokens:)`, which prices the
  request as `reserve` does and books nothing. Capacities that do not implement
  it keep `hasHeadroom`'s answer.
- `DARKBLOOM_CBV2_ARRIVAL_ORDER_LEDGER_ROOM=0` (or `false`, `no`, `off`; read
  once per process) brings the old question back. Where prompts are cut does
  not change either way.
