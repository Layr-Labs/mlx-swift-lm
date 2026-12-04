### Gemma historical text checkpoints preserve the cold prefill partition

- Width-one, target-only Gemma 4 26B-A4B text serving with native paged KV saves and restores complete prefill boundaries on a fixed text grid. Configurations with an optional larger solo stripe recompute because queue contention can change the cold partition. A fixed-grid reader also recomputes when the archive lacks matching geometry.
