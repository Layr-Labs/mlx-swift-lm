### Gemma 4: one choice for rounds of several requests

`Gemma4CBv2MTPDrafter.groupRounds` turns on together what several drafting
requests need: a committed width per row, one attention launch for the drafted
positions, small-step programs for windows of 8 and more rows and drafts behind
the round. nil, the default, leaves each part to its own switch.
