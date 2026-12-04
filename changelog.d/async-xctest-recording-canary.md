### Tests: async XCTest recording canary and rules

- New opt-in `XCTestAwaitRecordingCanaryTests`
  (`DARKBLOOM_XCTEST_AWAIT_CANARY=1`): every test must fail; a passing canary
  means the toolchain or runner loses failures raised after an `await` in
  async XCTest methods.
- `docs/async-xctest-recording.md`: async XCTest verdicts are reliable, but a
  failure that reaches XCTest while an earlier failure of the same test is
  still being recorded is attached to the earlier one and not reported. New
  async engine tests use Swift Testing; no assertions from work that outlives
  the test body.
