import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// Canary for the test harness: async XCTest methods must record failures
/// raised after an `await`. Opt-in with `DARKBLOOM_XCTEST_AWAIT_CANARY=1`.
/// With it set, EVERY test here must FAIL; a passing canary means this
/// toolchain or runner loses async XCTest failures. See
/// docs/async-xctest-recording.md.
///
/// `testCanaryLaterFailuresCanBeAttachedToTheFirst` raises three failures and
/// may report only the first: XCTest records the failures of an async test on
/// the primary thread, and a failure that arrives while an earlier one is
/// still being recorded is attached to the earlier one and not reported. The
/// window is widest for the first failure of a test process, whose call stack
/// symbolication takes seconds. The test still fails on its first failure.
final class XCTestAwaitRecordingCanaryTests: XCTestCase {
    override func setUpWithError() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_XCTEST_AWAIT_CANARY"] == "1")
    }

    func testCanaryFailureAfterYieldIsRecorded() async {
        await Task.yield()
        XCTFail("canary: after Task.yield")
    }

    func testCanaryFailureAfterMLXEvalIsRecorded() async {
        let values = MLXArray([1, 2, 3] as [Int32]) + 1
        eval(values)
        await Task.yield()
        XCTAssertEqual(values.sum().item(Int32.self), 0, "canary: after an MLX eval")
    }

    func testCanaryFailureAfterEngineRunIsRecorded() async throws {
        let tokens = try await scriptedEngineTokens()
        XCTAssertEqual(tokens, [4, 5, 6, 7, 8])
        XCTFail("canary: after an EngineV2 run")
    }

    func testCanaryFailureInAsyncHelperIsRecorded() async throws {
        try await failAfterEngineRun()
    }

    func testCanaryLaterFailuresCanBeAttachedToTheFirst() async throws {
        XCTFail("canary: first failure (always reported)")
        _ = try await scriptedEngineTokens()
        XCTFail("canary: second failure (may be attached to the first)")
        XCTFail("canary: third failure (may be attached to the first)")
    }

    private func failAfterEngineRun() async throws {
        _ = try await scriptedEngineTokens()
        XCTFail("canary: in an async helper after an EngineV2 run")
    }

    private func scriptedEngineTokens() async throws -> [Int] {
        let harness = CBv2SchedHarness()
        let events = try harness.engine.submit(
            CBv2SchedFixtures.request(prompt: [3], maxTokens: 5))
        let collected = await cbv2SchedCollect(events)
        await harness.engine.shutdown()
        return collected.tokens
    }
}
