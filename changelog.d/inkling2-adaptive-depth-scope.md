### Inkling 2 Mini: the adaptive draft count reaches no other model

- `DARKBLOOM_INKLING2_ADAPTIVE_DEPTH` picks the depth only for Inkling 2's drafter (`CBv2MTPDrafter.followsInklingAdaptiveDepth`). Before, setting it also changed every other request-stateful drafter that runs at a fixed depth, Qwen4's among them. Unset, nothing changes. Tokens are unaffected.
