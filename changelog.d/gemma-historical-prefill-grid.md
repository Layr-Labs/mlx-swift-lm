### Gemma historical text checkpoints preserve the donor prefill partition

- Width-one, target-only Gemma 4 26B-A4B text serving with native paged KV now keeps historical checkpoints at complete cold prefill boundaries. A compatible reader checks the donor grid before importing a checkpoint. Earlier archives without this information fall back to ordinary prefill.
