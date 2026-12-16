### Opt-in resident hybrid prefix publication dedup

- `CBv2HybridPrefixCache` can skip a new L1 resident publication whose token
  prefix and staged checkpoint positions are already covered by a resident
  entry in the same scope, avoiding a duplicate KV backing and duplicate radix
  endpoints for repeated cold donors. `DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP=1`
  enables it; default off keeps every publication and byte unchanged. The
  covering entry must match chunk geometry, media identity and target-only
  media flag, larger/equal tokens and every staged endpoint. A skipped
  publication sends its receipt positions, increments
  `deduplicatedPublications`/`deduplicatedBackingBytes`, refreshes LRU use and
  retires staged checkpoints only after evaluation. Exact rollback is unsetting
  the variable or passing `deduplicateCoveredPublications: false`.
