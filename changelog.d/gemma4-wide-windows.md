### Gemma 4: verify windows of 8 and more rows keep the bits of small steps (opt-in)

`DARKBLOOM_GEMMA4_MTP_WIDE_WINDOWS=1` (off by default): from 8 rows on (four
requests with one draft each) Gemma 4's large dense banks took another kernel,
which rounds differently from the plain steps of the same requests, and its
experts were sorted first, which only cost time. Windows of 8 to 12 rows now
stay with the programs of smaller ones. `[cbv2-ways]` counts `wide-windows`.
