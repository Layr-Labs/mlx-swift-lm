### Responses `text.format`

- `/v1/responses` reads `text.format` (`json_schema` with its flattened `name`/`schema`/`strict`, `json_object` or
  `text`) and passes it to the Chat translation as `response_format`, so structured outputs work on the Responses
  surface as they do on Chat. It was silently ignored before. `DARKBLOOM_RESPONSES_TEXT_FORMAT=0` restores that
  (`OpenAIResponsesTextFormatTests`).
