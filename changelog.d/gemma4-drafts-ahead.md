### Gemma 4: the next drafts run behind the round

`DARKBLOOM_GEMMA4_MTP_DRAFTS_AHEAD=1` (off by default): a drafting round's
successor drafts on the GPU right behind it, from the outcome the GPU already
has, while the host counts the accepted tokens and builds the next verify step.
Until now the GPU waited for the host once a round. Answers don't change: drafts
are only proposals, and a round takes them only if every request went on as
assumed. `[cbv2-ways]` counts both cases (`drafts-ahead`,
`drafts-ahead-dropped`). Drafters opt in through `CBv2MTPAheadDrafter`.
