### Qwen4 decode selector geometry switches (W15-09, default parent geometry)

- Adds `DARKBLOOM_QWEN4_QSA_WIDE_GROUPS` (trimmed `1`, `2` or `4`; unset,
  invalid or `2` is the parent) for the v2 wide decode/verify indexer score
  grid at long context: `groups = ceil(subtiles / (split * 4))` with the
  existing 128-threadgroup floor, where parent used the split-2 divisor.
  `1` doubles threadgroups and `4` halves them; only the launch grid changes
  and subtiles write disjoint score columns, so every score bit is identical.
  Read once per process by the SDK; every other model/chip and unset/off runs
  the parent grid unchanged.
- Forwards the existing `DARKBLOOM_QWEN4_QSA_WIDE_BN` (8/16/32 pooled keys per
  wide score subtile, parent 32) and `DARKBLOOM_QWEN4_QSA_PACKED_SCORE`
  (default-OFF M5-family `qwen4_moe` packed BN=64 score kernel) through the
  LaunchAgent at any non-empty value, and documents both alongside the new
  switch in `qwen4-kill-switches.md` and `docs/reference/configuration.md`.
  Both were implemented in the decoder but previously undocumented and not
  forwarded; enabling any of them drops that Mac's reviewed serving profile.
- Forwarding is passthrough-only (`LaunchAgent.inferencePassthroughEnvKeys`,
  not `Qwen4KillSwitches`): the keys carry explicit parent geometry (`32`/`2`)
  and the packed-score on word, which must reach the installed service exactly
  as foreground. Any `DARKBLOOM_QWEN4_` override, including an explicit parent
  value, drops the Mac's reviewed serving profile; unset keeps it and the
  parent geometry. Numeric-class: exact bits by construction, but promotion
  requires locked OFF/ON canonical parity or Section-1 L1 >=32,768 tokens;
  screening-only until build/pins/G7.
- Tests: `Qwen4DecodeSelectorForwardingTests` (forwarding, near-name
  exclusion, default parent, passthrough-only proof with explicit parent
  values reaching the service); `Qwen4ExpQSAWideGroupsTests` (parser values,
  v2 scope gate for qualified `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra,
  packed-score M5-family/model scope, split-2 grid equality across 1..3,000
  subtiles and 300K occupancy, bit parity for single-row decode and
  2/4/7/8-row verify windows across BN, split, dtype, ragged tails and masked
  tails). No production-weights parity or throughput is claimed by these
  tests.
