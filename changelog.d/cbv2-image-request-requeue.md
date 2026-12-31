### An image request that loses its memory no longer stops the process (CBv2)

- When a step's memory ran out, the youngest running request went back to the
  queue and was read again together with its answer so far. For a request with
  image positions that ended the process ("prompt position slice is out of
  bounds"): the answer has no prompt positions. Those tokens now get the positions
  they were written at, and the request goes on with the same tokens.
