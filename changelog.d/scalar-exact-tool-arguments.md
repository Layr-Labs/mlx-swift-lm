### Preserve parsed top-level tool argument names

A parser that already has ordered, typed members can construct `ToolCall.Function(name:argumentPairs:)`. The OpenAI Chat and Responses serializers preserve each member's decoded name and value. The dictionary API still provides the first value for Swift-equal names. Dictionary calls keep their previous Codable format. Paired calls have a versioned archive with a single list of members. Reading that new format requires a pair-aware SDK.

Structured history processors can read `message.tool?.calls`. History renderers that opt in to exact JSON also receive `function.arguments_json` beside the conventional template mapping. Wire history renderers can request the same field using `templateMessage(preservingArgumentJSON: true)`. A family renderer must consume the exact field to render those names. Nested objects use the existing `JSONValue.object` representation.
