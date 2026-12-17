### Tool calls: a frame after a held `<` is no longer lost

- When a chunk ended in what could be the start of a start tag (`x<`, `x<t`,
  `x<tool_`) and the next chunk showed it was text, the frame engine released
  the whole buffer as text, so a `<tool_call>` (or Nemotron's bare
  `<function=`) later in that chunk was never parsed: the call was lost and
  its markup reached the answer. Multi-token chunks (MTP) make this split
  likely. Only the held text's first character is now released; the rest is
  scanned again, so chunks give the one-chunk result at every split. Affects
  `.qwen35`, `.xmlFunction`, `.nemotron` and every streamed format; output
  that every split already parsed correctly is unchanged.
