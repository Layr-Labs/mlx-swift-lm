### Residual RMSNorm: opt-in M4 (GPU family 16) gate

- Add `DARKBLOOM_RESIDUAL_RMS_NORM_M4=1` to opt GPU family 16 into
  `ResidualRMSNorm.verifiedFamilies` after byte-parity qualification. Only the
  exact value `1` enables it; unset or any other value keeps the measured
  families `[15, 17]` and leaves M4 on the unfused ops.
- Tests: `ResidualRMSNormM4GateTests`.
