### Read Gemma tool arguments by their schema in two more places

- `DARKBLOOM_GEMMA_COMPAT_SCHEMA_READING=1`: when the strict Gemma parser
  refuses a call (a string whose markers the model left out, for example), the
  compatibility reader reads each unquoted scalar by its property's schema, as
  the strict parser does (`ToolArgumentNormalization.bareLiteral`): a typed
  field gets its value (`count:5` becomes 5, `flag:true` becomes `true`,
  `optional:null` becomes `null`), and a string field keeps the exact text
  (`version:1.10` stays `"1.10"`). Off, that reader keeps every unquoted
  scalar's text, typed fields included, as before.
- `DARKBLOOM_GEMMA_QUOTED_LITERALS=1`: a marker-quoted `true`, `false` or
  `null` becomes that literal only where its property's declared `type` (one
  type, or a list of types without `string`) includes `boolean` or `null`. A
  field whose types include `string`, an `anyOf` / `oneOf` / `allOf` / `not` /
  `if` / `$ref`, or no `type` keeps the text. Such a value under one of those
  schemas is held while streaming, as quoted numbers already are.
- Both follow schema conversion (`DARKBLOOM_GEMMA_SCHEMA_COERCION=1`, which the
  provider sets by default): a value whose property declares a known type is
  read as that type (a string parameter keeps `"false"` and `"420"` as text);
  with conversion off, or a property of no known type, every value keeps its
  raw form. Set either to `0` to restore its former behavior. Types change only
  from the text the model wrote; nothing is added, dropped or rewritten.
