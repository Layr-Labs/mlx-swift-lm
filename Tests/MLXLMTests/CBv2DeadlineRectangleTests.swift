import XCTest

@testable import MLXLMCommon

final class CBv2DeadlineRectangleTests: XCTestCase {
    func testNarrowerOfferCanOutspendPlainFallback() throws {
        for grid in [2048, 4096] {
            for layers in [0, 2] {
                for automatic in [false, true] {
                    for budget in [6, 8] {
                        try check(
                            grid: grid, layers: layers, batch: 2, budget: budget,
                            offer: 2, accept: false, automatic: automatic)
                    }
                }
                for budget in [3, 4] {
                    try check(
                        grid: grid, layers: layers, batch: 1, budget: budget,
                        offer: 2, accept: false)
                }
            }
        }
    }

    func testSmallStepBudgets() throws {
        for layers in [0, 2] {
            for batch in 1 ... 4 {
                for budget in (2 * batch) ... (4 * batch + 2) {
                    for depth in 0 ... 3 {
                        for accept in [false, true] {
                            try check(
                                grid: 2048, layers: layers, batch: batch, budget: budget,
                                offer: depth, accept: accept)
                        }
                    }
                }
            }
        }
    }

    private func check(
        grid: Int, layers: Int, batch: Int, budget: Int, offer: Int,
        accept: Bool, automatic: Bool = false
    ) throws {
        let s = SchedulerV2(
            config: .init(
                maxConcurrentRequests: batch,
                maxBatchedTokensPerStep: budget, prefillChunkSize: grid,
                maxConcurrentPartialPrefills: 1, maxWaiting: 8))
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.projectsCheckpointGrid = true
        s.mixedPrefillLayers = layers
        let ids = (1 ... batch).map { CBv2RequestID(UInt64($0)) }
        for id in ids {
            try s.enqueue(CBv2Request(id: id, promptTokens: [3, 3], maxTokens: 32))
        }
        for _ in 0 ..< 2 { CBv2SchedSim.confirm(s, plan: s.plan()) }
        s.speculationDraftTokenUpperBound = 3
        s.speculationDepthCeiling = { automatic ? min(3, 6 / max(1, $0) - 1) : 3 }
        var depth = 0
        s.speculationPlanner = { _ in depth }
        let target = CBv2Request(id: CBv2RequestID(9), promptTokens: [5, 5], maxTokens: 8)
        let row = try s.enqueue(target)
        let shaped = batch == 1
        let projection = s.firstTokenWorkProjection(for: target.id, mirrorsSpeculationDepth: shaped)
        let policy = CBv2FirstTokenDeadlineAdmission(
            deadline: ContinuousClock.now + .seconds(shaped ? 0.65 : 1.65),
            conservativePrefillTokensPerSecond: 100, conservativeDecodeTokensPerSecond: 100,
            decodeRateShape: shaped ? .init(batchRows: 1, tokensPerStep: 1, stepWidth: 1) : nil)
        func price() -> CBv2FirstTokenProjectedWork {
            guard case .bounded(let work, _) = projection else { return .unbounded() }
            return EngineLoopV2.priceFirstTokenWork(
                work, request: target, reusedPrefix: false,
                targetComputedTokens: 0, admission: policy, calibratedSeconds: nil,
                idle: false, clock: .continuous)
        }
        var decision = price()
        XCTAssertFalse(
            s.selectDeadlinePrefill(
                for: row, start: 0, admission: policy,
                clock: .continuous, work: &decision, reproject: price))
        var live = 0
        for _ in 0 ..< 40 {
            let remaining = s.running.map { $0.request.maxTokens - $0.generatedTokenCount }
            let d = EngineLoopV2.mtpDepthWithinOutputBudget(
                offeredDepth: offer, remainingTokens: remaining)
            depth = (1 + d) * remaining.count <= budget ? d : 0
            for (id, n) in s.plan().assignments {
                live += n
                if id == target.id { continue }
                let take = accept ? n : 1
                if take < n { s.rollbackComputed(id: id, tokens: n - take) }
                s.markPendingSamples(counts: [(id, take)])
                for _ in 0 ..< take { s.recordSampled(id: id, token: 4) }
                if s.record(for: id)?.generatedTokenCount == 32 {
                    s.finish(id: id, reason: .length)
                }
            }
            if row.numComputedTokens == 2 { break }
        }
        XCTAssertEqual(row.numComputedTokens, 2)
        if !accept, offer == 2, budget >= 3 * batch { XCTAssertEqual(live, 87 * batch + 2) }
        if budget < 4 * batch {
            XCTAssertEqual(projection, .unbounded(reason: .unsupportedScheduler))
        } else {
            guard case .bounded(let work, let duration) = decision else { return XCTFail() }
            XCTAssertGreaterThanOrEqual(work.scheduledTokens, live)
            XCTAssertEqual(work.scheduledTokens, 115 * batch + 2)
            let expected = Duration.milliseconds(work.scheduledTokens * 10)
            XCTAssertGreaterThanOrEqual(duration, expected - .nanoseconds(1))
            XCTAssertLessThanOrEqual(duration, expected + .nanoseconds(1))
        }
    }

    func testRunningPrefillLeavesOnlyThreeTokensForVerify() throws {
        for grid in [2048, 4096] {
            for layers in [0, 2] {
                let s = SchedulerV2(
                    config: .init(
                        maxConcurrentRequests: 3,
                        maxBatchedTokensPerStep: grid, prefillChunkSize: 512,
                        maxConcurrentPartialPrefills: 1, mixedStepPrefillTokenCap: 256))
                s.fixedPrefillChunkGrid = grid
                s.disarmsSoloStripe = true
                s.mixedPrefillLayers = layers
                let long = CBv2RequestID(1)
                let decoder = CBv2RequestID(2)
                let target = CBv2RequestID(3)
                try s.enqueue(
                    CBv2Request(
                        id: long, promptTokens: Array(repeating: 3, count: 2 * grid - 3),
                        maxTokens: 1))
                CBv2SchedSim.confirm(s, plan: s.plan())
                // Establish running order before the admission snapshot.
                s.pause(long)
                try s.enqueue(CBv2Request(id: decoder, promptTokens: [3, 3], maxTokens: 32))
                CBv2SchedSim.confirm(s, plan: s.plan())
                s.resume(long)
                s.speculationDraftTokenUpperBound = 3
                s.speculationDepthCeiling = { _ in 3 }
                s.speculationPlanner = { _ in 2 }
                try s.enqueue(CBv2Request(id: target, promptTokens: [5, 5], maxTokens: 8))
                XCTAssertEqual(
                    s.firstTokenWorkProjection(for: target),
                    .unbounded(reason: .unsupportedScheduler))
                XCTAssertEqual(s.plan().assignments.map(\.numTokens), [grid - 3, 3])
            }
        }
    }
}
