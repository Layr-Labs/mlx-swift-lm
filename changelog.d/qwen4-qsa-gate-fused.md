### Qwen4 QSA output gate fused into the pipelined PV values kernel (opt-in)

- Adds a default-OFF kernel fusion, `DARKBLOOM_QWEN4_QSA_GATE_FUSED` (opt-in
  words `1`, `true`, `yes`, `on`, `force`; read once per process). On the
  CompactQSA target-verify path (B1, bf16, GQA 8, widths 1–6, partitions 32 and
  valueTile 8) the pipelined PV values kernel applies the QSA output gate
  `x * sigmoid(gate)` in its store epilogue using the raw strided gate view,
  removing the separate compiled `Qwen35DecodeFusions.sigmoidGate` launch and
  its bf16 read-modify-write for the 10 target QSA verify layers. The draft and
  prefold QSA layer uses `CBv2FullSequenceKV` and keeps the stock gate.
- A load-time bit-exact self-check (`Qwen4ExpDecodePV.preCheckGate`) for widths
  1–6 compares the fused kernel's uint16 output with the stock values kernel
  plus the compiled gate; mismatch or error leaves the stock path active. With
  the switch unset or off, the stock values kernel and gate launch are
  unchanged and no gated kernel is launched.
- Provider LaunchAgent forwarding sends any non-empty value of the switch to
  the installed service (`LaunchAgent.inferencePassthroughEnvKeys`);
  `docs/qwen4-kill-switches.md` and `docs/reference/configuration.md` record
  it. Tests: `Qwen4ExpQsaGateFusionTests` (default-off parser, activation
  requires enable+verified+GQA 8+bf16, stock source unchanged, load-check off
  refusal), `KillSwitchForwardingTests` (forwarding and near-name rejection)
  and `SDKOptInSpeedSwitchesTests` (default OFF reachability).
- Numeric-class gate: the finite bf16 widths 1–6 standalone Metal proof is not
  a production-weights/all-shapes/dtypes/ties/overflow proof. Exact parity/L0
  requires a production parity proof; otherwise enablement requires the
  Section-1 L1 gate (>=32,768 tokens, KL <=0.01, |dNLL| <=0.002 95% CI, top-1
  >=99.5% Wilson, downstream checks), plus locked OFF/ON parity and
  default-OFF rollback.
