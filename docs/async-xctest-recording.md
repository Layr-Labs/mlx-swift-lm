# Async XCTest: what XCTest records, and what it can miss

Checked with Xcode 27.2 (Swift 6.4.2) under `swift test` (native and default
build systems, `--no-parallel` and `--parallel`, debug and release) and with
`xctest` run directly on the bundle.

## Verdicts are reliable

An async XCTest method records a failure raised after an `await`: after
`Task.yield`, `Task.sleep`, an actor hop, a continuation resumed from GCD or a
`Thread`, `fulfillment(of:)`, a task group, an MLX eval, an EngineV2 run (the
scripted harness and a miniature Qwen4 target), inside an awaited `Task {}` or
`Task.detached {}`, in an async helper, and in `@MainActor` test methods.
`XCTFail`, `XCTUnwrap` and thrown errors behave the same way. The first
failure of a test is always recorded, so a test with a failing assertion
fails.

## Failure lists can be incomplete

An async test body runs off the main thread from its first line. XCTest hands
each of its failures to the main thread, which records them one at a time and
symbolicates each call stack while doing so. The first failure of a test
process takes seconds (4-5 s in this package's debug test bundle, while the
symbols load); later ones are fast. A failure that reaches the main thread
while an earlier failure of the same test is still being recorded is attached
to the earlier one and is not reported (XCTest's internal diagnostic for this
case reads "recordIssue invoked while already handling an issue"). The test
still fails, but the log can show only its first failures. On this package's
test bundle, a test that failed two checks before its first `await` reported
only those two; the four that failed after the engine runs (two real checks
and two deliberate probes) were not printed. Fix the reported failures and run
again to see the rest.

## Rules for tests in this package

- Write new async engine tests with Swift Testing (`@Suite`, `@Test`,
  `#expect`, `#require`). It records every issue when it happens. Use a suite
  trait such as `.enabled(if:)` instead of `XCTSkipUnless` in `setUp`, and
  `.serialized` for suites that share GPU state or global counters.
- Never assert from work that can outlive the test body: an unawaited
  `Task {}` or `Task.detached {}`, a GCD callback, an engine hook that runs
  during a shutdown nobody awaits. XCTest reports such a failure against
  whichever test is running when it fires, and the test that caused it passes.
  Await the work, or record what it saw and assert in the test body.
- Don't call `XCTAssert…` or `XCTFail` from a Swift Testing test or from a
  helper that Swift Testing tests call. With this package's
  `swift-tools-version` (below 6.4) such a failure is only a warning in a Swift
  Testing test. `#expect` and `Issue.record` fail both kinds of test.
- Don't set `continueAfterFailure = false` in an async XCTest method: after the
  first failure, the `xctest` process stops and the remaining tests don't run.

## Canary

`XCTestAwaitRecordingCanaryTests` checks the first two sections on the current
toolchain. Every one of its tests must fail:

```sh
DARKBLOOM_XCTEST_AWAIT_CANARY=1 swift test --filter XCTestAwaitRecordingCanaryTests
```

A canary that passes means async XCTest failures are being lost.
