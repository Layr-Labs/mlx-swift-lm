### Inkling 2 Mini: certified head beside a banned token

- `DARKBLOOM_INKLING2_CERTIFIED_BAN=1` (off by default): greedy verify rounds whose `logit_bias` only bans one token, as thinking off does, keep the certified head instead of the full product. Tokens are unchanged. Any other bias, more rows than the head takes, first tokens and steps without drafts keep the full product. `cbv2_way_taken_total` counts such rounds as `bannedToken` and rows whose banned token had won as `bannedTokenWon`.
