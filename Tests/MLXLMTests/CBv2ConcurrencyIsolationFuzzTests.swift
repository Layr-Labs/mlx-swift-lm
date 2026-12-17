import MLX
import XCTest

@testable import MLXLMCommon

/// Concurrent requests on one EngineV2 (mock model, backend and caches:
/// `CBv2SchedHarness`), with cuts, consumer cancellations and a failing
/// request interleaved. The scripted model writes each request's next token
/// from its own last token, so every request has one right output whatever it
/// is batched with, and a token that crossed requests would break it. Per
/// seed, eight requests share four running slots (the rest wait):
/// - a request that runs to its budget streams exactly its solo output;
/// - a request its consumer cancels after k tokens (k = 0: before any,
///   possibly while waiting) streams a prefix of it and ends `cancelled`, or
///   `length` when its budget ran out first;
/// - every request's usage counts exactly the tokens it streamed;
/// - the failing request (a constraint no token satisfies) ends with an
///   error, and no other request notices;
/// - afterwards every KV state is released and the engine is idle.
/// TESTAUDIT concurrency isolation (item 3).
final class CBv2ConcurrencyIsolationFuzzTests: XCTestCase {
    /// The engine refuses a constraint whose budget is not the request's.
    private final class FailingConstraint: CBv2TokenConstraint, @unchecked Sendable {
        let mode: CBv2TokenConstraintMode = .required
        let maxTokens: Int
        init(maxTokens: Int) { self.maxTokens = maxTokens }
        let fallbackTokenID = 0
        let initialState = 0
        func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] { [] }
        func nextState(state: Int, tokenID: Int) -> Int? { nil }
    }

    private struct SplitMix: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    private enum Fate: Equatable {
        case complete
        case cancelAfter(Int)
        case fail
    }

    private struct Outcome: Sendable {
        var tokens: [Int] = []
        var finish: CBv2FinishReason?
        var usage: CBv2Usage?
        var timedOut = false
    }

    private static let vocab = 64

    /// The scripted model's output after `prompt`: each token is the one before plus one.
    private static func solo(_ prompt: [Int], count: Int) -> [Int] {
        var last = prompt.last!
        return (0 ..< count).map { _ in
            last = (last + 1) % vocab
            return last
        }
    }

    /// Collects one stream, cancelling it through `cancel` once `cancelAfter` tokens arrived.
    private static func collect(
        _ stream: AsyncStream<CBv2Event>, cancelAfter: Int?, cancel: @escaping @Sendable () -> Void
    ) async -> Outcome {
        let task = Task { () -> Outcome in
            var outcome = Outcome()
            var cancelled = false
            if cancelAfter == 0 {
                cancel()
                cancelled = true
            }
            for await event in stream {
                switch event {
                case .delta(_, let tokens, _):
                    outcome.tokens.append(contentsOf: tokens)
                    if let k = cancelAfter, !cancelled, outcome.tokens.count >= k {
                        cancel()
                        cancelled = true
                    }
                case .finished(let reason, let usage):
                    outcome.finish = reason
                    outcome.usage = usage
                    return outcome
                }
            }
            outcome.timedOut = true
            return outcome
        }
        let watchdog = DispatchWorkItem { task.cancel() }
        DispatchQueue.global().asyncAfter(deadline: .now() + 20, execute: watchdog)
        let outcome = await task.value
        watchdog.cancel()
        return outcome
    }

    func testConcurrentRequestsStayIsolatedThroughCutsCancelsAndFailures() async throws {
        for seed in UInt64(1) ... 24 {
            var rng = SplitMix(state: seed)
            let harness = CBv2SchedHarness(
                vocab: Self.vocab,
                schedulerConfig: CBv2SchedulerConfig(
                    maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64, prefillChunkSize: 8,
                    maxWaiting: 16, enablePrefixCache: false))
            let failing = Int.random(in: 0 ..< 8, using: &rng)
            var plans: [(request: CBv2Request, fate: Fate)] = []
            for index in 0 ..< 8 {
                // Distinct last tokens, so no two requests write the same sequence at the same step.
                let prompt =
                    (0 ..< Int.random(in: 0 ... 10, using: &rng)).map { _ in
                        Int.random(in: 0 ..< Self.vocab, using: &rng)
                    } + [index * 7 + 1]
                let maxTokens = Int.random(in: 1 ... 30, using: &rng)
                var request = CBv2SchedFixtures.request(prompt: prompt, maxTokens: maxTokens)
                let fate: Fate
                if index == failing {
                    request.tokenConstraint = FailingConstraint(maxTokens: maxTokens)
                    fate = .fail
                } else if Int.random(in: 0 ..< 10, using: &rng) < 3 {
                    fate = .cancelAfter(Int.random(in: 0 ... maxTokens, using: &rng))
                } else {
                    fate = .complete
                }
                plans.append((request, fate))
            }
            var streams: [AsyncStream<CBv2Event>] = []
            for plan in plans { streams.append(try harness.engine.submit(plan.request)) }

            let engine = harness.engine
            let outcomes = await withTaskGroup(of: (Int, Outcome).self) { group in
                for (index, plan) in plans.enumerated() {
                    let id = plan.request.id
                    let cancelAfter: Int? =
                        if case .cancelAfter(let k) = plan.fate { k } else { nil }
                    let stream = streams[index]
                    group.addTask {
                        (
                            index,
                            await Self.collect(stream, cancelAfter: cancelAfter) {
                                engine.cancel(id)
                            }
                        )
                    }
                }
                var results = [Outcome](repeating: Outcome(), count: plans.count)
                for await (index, outcome) in group { results[index] = outcome }
                return results
            }

            for (index, (plan, outcome)) in zip(plans, outcomes).enumerated() {
                let note = "seed \(seed) request \(index) \(plan.fate)"
                let prompt = plan.request.promptTokens
                XCTAssertFalse(outcome.timedOut, "\(note): no finish event")
                switch plan.fate {
                case .fail:
                    guard case .error? = outcome.finish else {
                        XCTFail(
                            "\(note): expected an error finish, got \(String(describing: outcome.finish))"
                        )
                        continue
                    }
                    XCTAssertTrue(outcome.tokens.isEmpty, note)
                case .complete:
                    XCTAssertEqual(outcome.finish, .length, note)
                    XCTAssertEqual(
                        outcome.tokens, Self.solo(prompt, count: plan.request.maxTokens), note)
                    XCTAssertEqual(
                        outcome.usage?.completionTokens, outcome.tokens.count,
                        "\(note): billed as streamed")
                    XCTAssertEqual(outcome.usage?.promptTokens, prompt.count, note)
                case .cancelAfter(let k):
                    XCTAssertTrue(
                        outcome.finish == .cancelled || outcome.finish == .length,
                        "\(note): \(String(describing: outcome.finish))")
                    if outcome.finish == .length {
                        XCTAssertEqual(outcome.tokens.count, plan.request.maxTokens, note)
                    }
                    XCTAssertGreaterThanOrEqual(
                        outcome.tokens.count, min(k, plan.request.maxTokens), note)
                    XCTAssertEqual(
                        outcome.tokens, Self.solo(prompt, count: outcome.tokens.count),
                        "\(note): a prefix of its own output")
                    XCTAssertEqual(
                        outcome.usage?.completionTokens, outcome.tokens.count,
                        "\(note): billed as streamed")
                }
            }
            let released = await cbv2SchedWait {
                let cap = harness.engine.capacity()
                return harness.backend.liveStates == 0
                    && cap.activeRequests == 0
                    && cap.waitingRequests == 0
            }
            XCTAssertTrue(released, "seed \(seed): every KV state released and engine idle")
            let idle = harness.engine.capacity()
            XCTAssertEqual(idle.activeRequests, 0, "seed \(seed)")
            XCTAssertEqual(idle.waitingRequests, 0, "seed \(seed)")
            await harness.engine.shutdown()
        }
    }
}
