## W13G prefill gate isolation follow-up

Hardens the W13G P0 prefill opt-in gates without changing default behavior:

- `QSA_MASKED_SOFTMAX` precheck runs only when explicitly set to an on word;
  `QSA_FUSED_GATED` prechecks and dispatches independently of it.
- GDN split and inline-gate checks log a skip while `GDN_PIPELINED` serves the
  inexact whole path; `GDN_PREFILL_SLIDE_V2` checks four exact probes and
  documents its parent gates.
- `PFMOE_PANELS` probe collection and packing require the `PFMOE_AHEAD` master;
  `PREFILL_DENSE_V2` verifies every served bank; `GDN_IN_TILES` logs precedence.
- Docs rows and parser tests updated; isolated lane envs pin `GDN_PIPELINED=0`.
