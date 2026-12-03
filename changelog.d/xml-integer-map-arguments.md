### XML tool calls preserve integer map values

An XML argument without a named property now returns a JSON integer when the tool declares a plain object with `additionalProperties: {"type":"integer"}`. The streamer buffers the value until the parameter closes so its emitted JSON agrees with the complete call.
