# Multi-model speculative draft creation

Last updated: 2026-12-16

`MultiModelSpeculativeDraftCoordinator` creates auxiliary draft models for a
multi-model path: several main models co-resident on one Mac, each optionally
paired with a draft model. The coordinator owns one shared resident-memory
budget across those slots and is default off.

## Switch

- `DARKBLOOM_MULTI_MODEL_SPECULATIVE_DRAFTS`: unset or any value other than the
  exact string `1` keeps the parent path. No draft loader runs, no budget is
  reserved, and `ChatSession` runs ordinary generation. `1` enables coordinated
  draft creation.

## Accounting

Main-model bytes are accounted first and never revoked. Draft models are
granted in descending `priority` order, then registration order, when
`mainModelBytes + other draft bytes + estimated draft bytes <= limitBytes`.
A loaded draft whose measured parameter bytes exceed the remaining budget is
released and its slot returns to the parent path. A failed loader falls back
for that slot and frees its reservation for lower-priority slots. Existing
drafts remain accounted until their slot is unregistered or re-registered;
changing the limit does not revoke a live draft. Unregistering a slot frees its
draft reservation; a later `refresh()` may create a previously deferred draft.

Exact output tokens are unchanged: speculative verification still emits the
main model's own sampled tokens, so the coordinator changes only whether an
auxiliary draft model is created and how much resident memory it may hold.
When the gate is off none of the coordinator's loader or budget code runs.
