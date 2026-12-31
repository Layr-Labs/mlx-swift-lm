### Qwen4 prompts skip last-layer work that is never read

With MTP drafting on, a long Qwen4-35B prompt ran the last layer's attention and experts for every row, although the drafter keeps only the newest 512 pairs. Prompt chunks now run them for those rows only. Tokens and drafts are unchanged. `DARKBLOOM_QWEN4_LAST_LAYER_HISTORY_TAIL=0` restores the old path.
