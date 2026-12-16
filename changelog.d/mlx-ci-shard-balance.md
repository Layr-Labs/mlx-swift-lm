### Fork Tests: balanced 16-shard map and process-group timeouts

- `.github/test-shards.json` is re-planned from the 9,198 base tests and the
  durations of green run 49841740631 (16 native shards): all base tests are
  mapped and predicted "Run the shard" is 298 to 303 s per shard
  (`estimated_seconds` 308) against 207 to 462 s for the old map, whose 960
  unmapped tests ran in the rest runs. Groups, extra passes, settings,
  timeouts, runners and the hosted audio shard are unchanged, and every test
  still runs exactly once.
- `test_shards.py run` enforces each run's timeout with a timer that kills the
  run's process group even when the test process prints no output. A silent
  hang used to be detected only when a line arrived, so it could hold a shard
  job until its 45-minute job timeout and lose its results. The retry after a
  stopped process and the strict and exactly-once checks are unchanged.
