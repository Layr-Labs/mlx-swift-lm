### Qwen4-35B-A3B never samples its reserved token slots

- `qwen4_moe` heads with the published 248,320-row vocabulary set the 243
  reserved special-token slots (248077–248319), which the served tokenizer
  does not list, to the logits dtype's lowest finite value (not `-inf`, which
  CBv2's non-finite guard refuses) in the target head and in the embedded MTP draft
  head, so CBv2 sampling, MTP draft and verify and the scalar iterator all
  see the same masked row (`Qwen4ExpReservedTokenMask`). Every other logit is
  unchanged bit for bit. Flash-Next (`qwen4_exp*`) is untouched.
  `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=0` turns the mask off
  (`Qwen4ExpReservedTokenMaskTests`).
