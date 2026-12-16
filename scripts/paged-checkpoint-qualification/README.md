# Paged KV / SSD checkpoint qualification harness

Offline and lane-gated qualification harness for paged KV and SSD checkpoint
save/restore on `Layr-Labs/mlx-swift-lm`.

- Protocol, receipt contract, lane gates and cell matrix:
  [docs/paged-kv-ssd-checkpoint-qualification.md](../../docs/paged-kv-ssd-checkpoint-qualification.md)
- Cell registry: `registry.json` (base `feat/qwen4-ms-cache-hits` @ `70a1522f`)
- Receipt template: `receipt.template.json`
- Harness code: `pcq/`
- Harness tests: `python3 -m unittest discover -s scripts/paged-checkpoint-qualification/tests -v`

Run offline checks (no GPU/Metal; hardware cells stay UNRUN):

```sh
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py run \
  --out /tmp/paged-checkpoint-qualification-receipt.json
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py \
  validate-receipt /tmp/paged-checkpoint-qualification-receipt.json
python3 scripts/paged-checkpoint-qualification/paged_checkpoint_qual.py summarize \
  /tmp/paged-checkpoint-qualification-receipt.json
```

Hardware suites require an assigned T3-HW lane assignment file and a clean,
quiet Apple Silicon host with no oMLX/Darkbloom provider process running. This
commit changes no Swift runtime code; rolling it back cannot move parent
behavior.
