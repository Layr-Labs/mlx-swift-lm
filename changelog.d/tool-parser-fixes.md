### Tool calls: parser fixes behind DARKBLOOM_TOOL_PARSER_FIXES

- `DARKBLOOM_TOOL_PARSER_FIXES=0` (read once per process) restores the earlier
  behaviour of each fix below and of the held start-tag rescan.
- A parameter repeated within one Qwen XML call keeps its first value and the
  repeat is dropped, streamed and complete, so the arguments never hold a
  duplicate key and every JSON reader agrees. `.qwen35` used to keep the last
  value and fail the streamed call as diverged, `.xmlFunction` kept the last,
  `.nemotron` refused the call. The reference parser keeps the last value;
  this deviates on purpose.
- `.nemotron`, `.xmlFunction`, `.json`, `.gemma`, `.gemma4`, `.lfm2`, `.glm4`,
  `.minimaxM2`, `.atem`, `.gptOSS` and `.kimiK2` keep the text before a frame
  that stays open past the chunk that opens it, as `.qwen35` does; it was
  dropped. This reaches Gemma 4 and Qwen3-VL MoE (`.json`), and
  explicit `json` tool-call parser requests, whenever calls are not streamed
  (non-streamed chat, Responses, a forced `tool_choice` from a client that
  does not stream).
- One framing line feed around a parameter value is trimmed by Unicode scalar,
  as the reference parser does, so a value ending in a carriage return keeps it
  (`"\nx\r\n</parameter>"` is `x\r`, was `x\r\n`).
- JSON values in tool calls keep a leading U+FEFF in strings and keys
  (`JSONSerialization` drops it; such text is now read with `JSONDecoder`).
- A Qwen XML parameter name is everything up to its `>` but a line break, as
  vLLM's `qwen3_coder` reads `<parameter=(.*?)>`, so a declared property named
  `first name`, `geo.lat` or `δ_value` reads (complete and streamed). The frame
  used to come back as raw markup in the answer. Function names are read the
  same way (`<function=(.*?)>`); whether a name is declared is still each
  format's own check.
- JSON tool calls (the Qwen 3.5+ JSON dialect in `<tool_call>`, the `.json`
  format and every format parsed by `JSONToolCallParser`) keep their top-level
  arguments in the order the model wrote them, as Qwen XML calls do
  (`ToolCall.Function(name:argumentPairs:)`; a repeated name keeps its first
  value, as the JSON readers do). Arguments written as a string or under
  `function` count too. Needs `DARKBLOOM_TOOL_ARGUMENT_ORDER` on as well; with
  either switch off the arguments are a dictionary again (key-sorted on the
  wire). A streamed JSON call keeps streaming the model's own arguments text;
  one exposed only once complete leaves in the parsed order.
- A Qwen XML parameter value written without framing newlines that ends in a
  prepend mark (U+0600–U+0605, U+06DD, …) no longer swallows the next
  parameter: the mark and the `<` of `</parameter>` form one `Character`,
  which hid the close tag, so the payload is now matched by Unicode scalar.
- The tool-call frame engine (every format with the default
  `ToolCallPolicy`, streamed or not) finds start and end tags by Unicode
  scalar: a frame right after a prepend mark (`x\u{0600}<tool_call>…`) or a
  close tag followed by a combining mark (`</tool_call>\u{0301}`, `.nemotron`
  and `.xmlFunction`) is no longer missed (the call used to reach the answer
  as text). The marks stay visible text.
- At the end of generation (a token-limit cut), a tool call whose payload
  closed (`</function>`, or the JSON call object) but whose end tag was cut
  (`</function>\n</tool_`) is returned: the partial end tag is dropped
  before the end-of-generation parse (`.qwen35`, `.xmlFunction`). It used to
  be lost, or sent back as text. `.xmlFunction` also reads such a frame
  when a value holds a literal `<tool_call>` (its end-of-generation parse
  used to split the frame there). Documented signal for servers
  (`ToolCallProcessor.processEOSSegments`): the end-of-generation parse
  completes a call if and only if its payload closed, so a `.callCompleted`
  or `.call` there is a complete call. A call cut inside its arguments still
  fails (`.callFailed(.unterminated)`) or comes back as text.
- The server's reasoning parsers (`StreamingReasoningParser` and
  `ReasoningParser`: think tags, Gemma 4 channels, Harmony) find their
  markers literally and hold back partial markers by Unicode scalar. A
  prepend mark (U+0600…) right before `</think>`, `<channel|>` or `<|end|>`,
  or a combining mark, ZWJ or VS16 right after a marker, used to hide the
  marker whenever it came in the same chunk (a whole-text parse, a
  multi-token step): the answer stayed in `reasoning_content` with empty
  content, and a Harmony answer starting with a combining mark was lost.
- Gemma (`.gemma`, `.gemma4`), GLM-5 and Flint tool calls read their markers
  by Unicode scalar. A Gemma string value ending in a prepend mark no longer
  swallows the next argument, and one starting with a combining mark, ZWJ or
  VS16 no longer keeps its `<|"|>` markers (a streamed call no longer fails
  as diverged); a GLM-5 frame right after a prepend mark is no longer missed;
  a Flint value starting with a combining mark or VS16 no longer loses the
  call (its markup used to reach the answer).
- `ReasoningEventEmitter` (reasoning events of `ChatSession` and the generate
  loop) finds its delimiters literally and holds partial ones by Unicode
  scalar, so a prepend mark before `</think>` or a combining mark after it no
  longer routes the answer as reasoning when both arrive in one chunk.
- LFM2 (Pythonic), GLM-4, MiniMax-M2 and ATEM tool calls read their tags and
  quotes by Unicode scalar: a value ending in a prepend mark no longer
  swallows the next argument (or loses the call), and one starting with a
  combining mark or VS16 no longer loses its argument or scrambles the keys.
- `StopStringFilter` (configured stop strings on the non-CBv2 generate path:
  `TokenStreamDecoder`, the Harmony and Onyx stream adapters) finds stop
  strings literally and holds partial ones by Unicode scalar, as the CBv2
  path does: a stop next to a prepend or combining mark, or a `"\n"` stop
  inside `"\r\n"`, now stops.
- The recovery path used with `ToolCallPolicy(returnsFailedCallsAsText:
  false)` (e.g. MLXFoundationModels' `AllowedToolOutputRouter`) reads frames by
  Unicode scalar too. A frame after a prepend mark no longer leaks its wrapper
  into the answer (or, on `.gemma4`, loses the call). A combining mark after a
  close no longer loses the text after it (on `.xmlFunction` and `.json`, the
  call too). A JSON string value starting with a combining mark or VS16 no
  longer hides the call object's end.
