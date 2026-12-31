### Room for another engine's prompt

`CBv2EngineLoopConfig.promptRoom` (default `.none`): an engine set to `.gives`
starts no new prompt piece while a prompt of an `.asks` engine in the same
process waits for its first token, for at most the given time per asking prompt
and twice that per own prompt. Decode goes on, prompts are cut where they always
are, and answers don't change. `[cbv2-ways]` counts the prompts that waited
(`prompt-room`).
