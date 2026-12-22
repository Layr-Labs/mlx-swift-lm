### Loading Flash-Next no longer slows a Qwen4-35B-A3B that is already serving

- Both models use the same Qwen4 code, which keeps many load-time kernel choices once per process. A Flash-Next load cleared or replaced the ones Qwen4-35B-A3B was using, such as its dense prompt banks. Flash-Next now prepares only what belongs to its own weights and leaves the shared choices alone.
- `DARKBLOOM_QWEN4_EXP_SHARED_PREPARE=1` restores the earlier behaviour.
