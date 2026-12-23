### A limit for how long an image job waits for short answers (CBv2, opt-in)

- `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_JOB_SHARE=1`...`25`: an image job waits at most
  this many percent of its writing time, counted since its first token. While one
  job has no room left, everybody writes together. Unset, the limit stays at a
  quarter.
