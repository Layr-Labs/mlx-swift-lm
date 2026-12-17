# Hybrid prefix publication dedup

Last updated: 2026-12-16.

`CBv2HybridPrefixCache` is the resident L1 recurrent-checkpoint bank. Each
published entry owns one KV backing and its exact checkpoints. Two cold donors
with the same prompt, or a shorter donor beside an already resident deeper
entry, used to publish separate copies and separate radix endpoints.

`CBv2HybridPrefixCacheConfig.deduplicateCoveredPublications` opts into dropping
a new publication when a resident entry already covers it. The default is off
(`CBv2HybridPrefixPublicationDedup.current`):

- `DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP=1` (also `true`, `yes` or `on`, trimmed,
  any case) enables it for the process. Unset, empty or any other value keeps
  the parent behavior byte for byte. The switch is read once per process.
- With the switch off, `publish` runs the existing path unchanged: every
  eligible donor asks for its rows, reserves its backing and publishes its own
  entry. No dedup scan or counter runs.
- With the switch on, an eligible publication is skipped before `kv()` is
  called and before any backing reservation, when one resident entry in the
  same scope has:
  - enough tokens (`entry.tokens.count >= highest`) whose prefix equals the
    donor's prompt prefix through `highest`, and
  - every staged checkpoint position with the same `chunkSize`,
    `mediaIdentity` and `mediaTargetOnly`.

The scope is the cache salt; bound media requests already carry their media
identity in `checkpointCacheSalt`, and the explicit media comparison keeps a
direct caller with a shared salt separated too. A staged endpoint the resident
entry lacks (a deeper checkpoint), a different scope, prefix, chunk geometry or
media identity still publishes normally. Among several covering entries the
lowest entry id wins, so selection is deterministic.

A skipped publication returns the donor's staged checkpoint positions to the
publication receipt handler, increments `deduplicatedPublications` and
`deduplicatedBackingBytes`, and refreshes the covering entry's `lastUse`. Its
staged checkpoints move to `.publishing` and are released only after the
publication queue evaluates their roots, so no in-flight GPU buffer is retired
early. Stored tokens, state, checkpoints and lookup results are unchanged: the
covering entry is an entry an ordinary lookup could already select. No
numeric, checkpoint identity, manifest or durable L2 SSD format changes.

The feature is SDK-wide resident-bank policy, not a model or chip path; other
models and chips keep their parent behavior with the switch off. Rollback is
unsetting the variable (or passing `deduplicateCoveredPublications: false`).

Tests: `Tests/MLXLMTests/CBv2HybridPrefixDedupTests.swift` covers the off path,
the dedup fast path (no row request, counters, receipt, retained bytes and
value provenance), a deeper covering entry, uncovered prefix/scope/deeper
endpoint cases, chunk and media mismatches, ownership drain on `close()` and
the environment parser. The tests are static/unrun here until the MLX test
suite runs with the package build.
