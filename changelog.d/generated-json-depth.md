### Tool-call JSON nests at most 64 levels

- JSON that a tool parser reads from generated text now nests at most 64
  levels, the depth d-inference holds a request body to. Deeper call text is
  not read as a call: it is refused or left as text, like any call that does
  not parse. This covers the JSON, Qwen 3.5, Harmony, Llama 3, MiMo V2 and
  Flint call readers, the shared argument helpers and FoundationModels' guided
  tool output, which all read through `GeneratedJSON`. Gemma 4's strict
  argument reader opens at most 63 levels inside a call's arguments, as JSON
  argument text already does, and the Gemma dialects' bare-key rewrite
  (`BareKeyJSONParser`) reads at most 64 levels, keeping a deeper value's text.
- `JSONValue` decoding refuses arrays and objects nested more than 64 levels
  deep, counted from the document's root (`JSONValue.maximumDecodingDepth`), so
  every `JSONDecoder` reading of a `JSONValue` stays within a cooperative
  thread's stack. A structured (`response_format`) answer nested deeper is
  not valid JSON, on the collected and streamed Chat and Responses paths.
  Tests: `GeneratedJSONDepthTests`, `OpenAIResponsesCompatibilityTests`.
