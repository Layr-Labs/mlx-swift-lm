### Check generated JSON before writing it back out

- Foundation's JSON parser reads a negative number past the range of a
  double, such as `-1e400`, as negative infinity, and its JSON writer raises
  an Objective-C exception for that value, which `try?` does not catch.
- `JSONToolCallParser` and the Foundation Models tool-call reader now check
  the arguments they parsed before writing them (`WritableJSON`); a call whose
  arguments cannot be written is no call, as one that does not parse.
- `ToolCall.execute(with:)` throws `EncodingError.invalidValue` for arguments
  holding a non-finite number, and `CompletionReserve` skips an enum value it
  cannot write.
