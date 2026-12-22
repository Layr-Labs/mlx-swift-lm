### CBv2 arrival-order prefill (opt-in)

- Adds `DARKBLOOM_CBV2_ARRIVAL_ORDER_PREFILL` (`1`, `true`, `yes` or `on` for a
  16,384-token limit, or an integer 1,024...131,072; read once per process,
  otherwise off) for models with a company-invariant prompt grid. While a prompt
  with more tokens left than the limit competes with others, each plan reads the
  shorter prompts first, wherever they stand in the queue, and otherwise only
  the oldest long one. Off, up to `maxConcurrentPartialPrefills` long prompts
  advance side by side and all reach their first token near the end.
- No prompt waits forever: after the limit in shorter-prompt tokens the long
  prompt goes first in the next plan that reads a prompt, and a waiting long
  prompt keeps the last request slot.
- Every prompt keeps its own grid cuts, and plans without a competing long
  prompt are unchanged. The first-token projection declines while one competes.
  A long prompt queued on an idle engine no longer waits for announced peers.
