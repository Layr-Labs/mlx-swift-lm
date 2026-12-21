## Qwen4 prefill selector activation evidence

Adds default-OFF dispatch evidence for the Qwen4 prefill gate levers whose
load-time selectors can keep the parent path:

- Shared deterministic `force` selection rule: bypasses only the timing race,
  only after the bit-exact load check passed on a qualified shape/context;
  unset/off/race words and failed checks keep the parent or raced fallback.
- `Qwen4PrefillSelectorActivation` counters increment only at serving launches
  after `Qwen4ExpTextModel.prepare()` completes and log
  `[qwen4-selector-activation]` at power-of-two counts; load-time probes and
  races do not count. With every switch unset/off nothing is armed, no line is
  written and the parent path is unchanged.
- Unit tests cover deterministic selection, counter arming/reset, qualification
  and dense form precedence; docs rows updated.
