### Budget schema pattern tests when reading tool arguments

- `ToolArgumentNormalization` tests a schema `pattern` against an argument's
  text only when the schema admits a JSON literal beside a string. Those tests
  now share a budget per value (`ToolPatternWork`): each test costs one unit
  and each progress report of `NSRegularExpression` (every 10,000 backtracking
  steps, and each start an unanchored pattern tries) one more; patterns are at
  most 1,024 code points and texts at most 1 KiB.
- A test the budget cannot finish, a pattern with a backreference (`\1`,
  `\k<name>`) and a test in a cancelled task are undecided, so the value keeps
  its text, as for a pattern the reader cannot compile. Decided tests read as
  before.
