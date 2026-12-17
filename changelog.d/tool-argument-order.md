### Tool calls: Qwen XML arguments keep generation order

- Calls in the Qwen XML dialect (`<function=…><parameter=…>`: Qwen 3.5 and
  later, Qwen4, Nemotron, and cross-dialect recovery) now keep their top-level
  arguments in the order the model wrote them. The parser builds
  `ToolCall.Function(name:argumentPairs:)`, so `encodedArguments(using:)`, the
  Chat and Responses serializers and in-process history carry that order
  instead of sorted keys. Nested objects stay key-sorted.
- Streamed calls follow the same order: the members never exposed while the
  call was generated are appended in the parsed order, and the fragments add up
  to `encodedArguments()` byte for byte. Both are written by one member
  encoder (`ToolArgumentJSON.member`); streamed strings now escape U+0008 and
  U+000C as `\b` and `\f`, as `JSONEncoder` does.
- Schema normalization applies to ordered calls too, in place.
- A payload that repeats a parameter name keeps the dictionary (the last value
  wins), as before.
- `DARKBLOOM_TOOL_ARGUMENT_ORDER=0` (or `false`, `no`, `off`; read once per
  process) builds the dictionary again, so arguments leave key-sorted.
