### Gemma 4: a lone request's drafted words attend together

`DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=lone` (off by default): in a drafting
round of one request, every layer attends the verified words in one launch
instead of one launch after another. Same answers, 435 launches fewer in a
round with two drafts. Rounds of several requests stay as they are; `1` still
means every round. `[cbv2-ways]` counts the layers that took it
(`draft-columns`).
