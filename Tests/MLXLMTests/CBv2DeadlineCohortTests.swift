import XCTest

@testable import MLXLMCommon

final class CBv2DeadlineCohortTests: XCTestCase {
    // Run the same workload against the live scheduler and its pure forecast.
    func sweep(_ observe: (Int, Int, Double, Double) -> Void) throws {
        for grid in [2048, 4096] {
            for batch in 1 ... 4 {
                for hold in [0, 2] {
                    for accept in [false, true] {
                        for limit in [3, 6 + 3 * hold, 200] {
                            for depth in 0 ... 3 {
                                for length in [64, grid + 64, 4 * grid] {
                                    for trailing in [0, grid - 65] {
                                        try simulate(
                                            grid: grid, batch: batch, hold: hold, accept: accept,
                                            limit: limit, depth: depth, length: length,
                                            trailing: trailing, observe: observe)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func simulate(
        grid: Int, batch: Int, hold: Int, accept: Bool, limit: Int,
        depth: Int, length: Int, trailing: Int, observe: (Int, Int, Double, Double) -> Void
    ) throws {
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: 6, maxBatchedTokensPerStep: grid,
            prefillChunkSize: grid, maxConcurrentPartialPrefills: 1,
            maxWaiting: 16)
        config.decodeStepsBetweenPrefillChunks = hold
        let s = SchedulerV2(config: config)
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.projectsCheckpointGrid = true
        let ids = (1 ... batch).map { CBv2RequestID(UInt64($0)) }
        for key in ids {
            try s.enqueue(
                CBv2Request(
                    id: key,
                    promptTokens: Array(repeating: 3, count: 10),
                    maxTokens: key == ids.first ? limit : 200))
        }
        for _ in 0 ..< 2 {
            _ = s.plan()
            s.markPendingSamples(ids: ids)
            for key in ids { s.recordSampled(id: key, token: 4) }
        }
        s.speculationDepthCeiling = { min(3, 8 / max(1, $0) - 1) }
        s.speculationDraftTokenUpperBound = 3
        s.speculationPlanner = { [weak s] _ in
            let rows = ids.filter { s?.record(for: $0) != nil }
                .count
            return min(depth, 8 / max(1, rows) - 1)
        }
        if trailing > 0 {
            try s.enqueue(
                CBv2Request(
                    id: CBv2RequestID(8),
                    promptTokens: Array(
                        repeating: 7, count: trailing), maxTokens: 1
                ))
        }
        let target = CBv2RequestID(9)
        try s.enqueue(
            CBv2Request(
                id: target,
                promptTokens: Array(repeating: 8, count: length),
                maxTokens: 8, priority: 1))
        guard
            case .bounded(let w, _) = s.firstTokenWorkProjection(
                for: target, mirrorsSpeculationDepth: true)
        else { fatalError("unbounded") }
        let shape = CBv2DecodeRateShape(
            batchRows: 3, tokensPerStep: 1, stepWidth: 2)
        var tokens = 0
        var prefill = 0
        var service = 0.0
        for step in 1 ... 30 {
            let plan = s.plan()
            let decode = plan.assignments.filter {
                ids.contains($0.id)
            }
            if let width = decode.map(\.numTokens).max() {
                service +=
                    max(1, Double(width) / 2)
                    * max(1, Double(decode.count) / 3)
            }
            for (key, n) in plan.assignments {
                tokens += n
                if !ids.contains(key) {
                    prefill += n
                    continue
                }
                let m = accept ? n : 1
                if m < n {
                    s.rollbackComputed(id: key, tokens: n - m)
                }
                s.markPendingSamples(counts: [(key, m)])
                for _ in 0 ..< m {
                    s.recordSampled(id: key, token: 5)
                }
                let r = s.record(for: key)!
                if r.generatedTokenCount >= r.request.maxTokens {
                    s.finish(id: key, reason: .length)
                }
            }
            if s.record(for: target)!.numComputedTokens == length {
                break
            }
            precondition(step < 30)
        }
        let policy = CBv2FirstTokenDeadlineAdmission(
            deadline: ContinuousClock.now + .seconds(60),
            conservativePrefillTokensPerSecond: Double(grid), conservativeDecodeTokensPerSecond: 1,
            decodeRateShape: shape)
        let price = EngineLoopV2.priceFirstTokenWork(
            w, request: s.record(for: target)!.request,
            reusedPrefix: false, targetComputedTokens: 0, admission: policy, calibratedSeconds: nil,
            idle: false, clock: .continuous)
        guard case .bounded(_, let duration) = price else { fatalError("unbounded service") }
        let seconds =
            Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
        observe(tokens, w.scheduledTokens, Double(prefill) / Double(grid) + service, seconds)
    }

    func testCohortSweep() throws {
        var cases = 0
        try sweep { live, forecast, shaped, price in
            XCTAssertGreaterThanOrEqual(forecast, live, "case \(cases)")
            XCTAssertGreaterThanOrEqual(price + 1e-10, shaped, "case \(cases)")
            cases += 1
        }
        XCTAssertEqual(cases, 2304)
    }

    func testSurvivorsWidenDuringHoldsAndWholeFallback() throws {
        for grid in [2048, 4096] {
            for layers in [0, 2] {
                for hold in [0, 2] {
                    for canStop in [false, true] {
                        var config = CBv2SchedulerConfig(
                            maxConcurrentRequests: 4, maxBatchedTokensPerStep: grid,
                            prefillChunkSize: grid, maxConcurrentPartialPrefills: 1, maxWaiting: 16)
                        config.decodeStepsBetweenPrefillChunks = hold
                        let s = SchedulerV2(config: config)
                        s.fixedPrefillChunkGrid = grid
                        s.disarmsSoloStripe = true
                        s.projectsCheckpointGrid = true
                        s.mixedPrefillLayers = layers
                        let ids = (1 ... 3).map { CBv2RequestID(UInt64($0)) }
                        for key in ids {
                            try s.enqueue(
                                CBv2Request(
                                    id: key, promptTokens: Array(repeating: 3, count: 10),
                                    maxTokens: key == ids.first ? 6 + 3 * hold : 200,
                                    stopTokens: canStop ? [99] : []))
                        }
                        for _ in 0 ..< 2 {
                            _ = s.plan()
                            s.markPendingSamples(ids: ids)
                            for key in ids { s.recordSampled(id: key, token: 4) }
                        }
                        s.speculationDepthCeiling = { min(3, 8 / max(1, $0) - 1) }
                        s.speculationDraftTokenUpperBound = 3
                        s.speculationPlanner = { [weak s] _ in s?.record(for: ids[0]) == nil ? 3 : 1
                        }
                        let target = CBv2RequestID(4)
                        try s.enqueue(
                            CBv2Request(
                                id: target, promptTokens: Array(repeating: 7, count: grid * 4),
                                maxTokens: 8))
                        let row = try XCTUnwrap(s.record(for: target))
                        let clock = CBv2SchedFakeClock().clock
                        let policy = CBv2FirstTokenDeadlineAdmission(
                            deadline: clock.now() + .seconds(9 + 3 * hold),
                            conservativePrefillTokensPerSecond: Double(grid),
                            conservativeDecodeTokensPerSecond: 1,
                            decodeRateShape: .init(batchRows: 3, tokensPerStep: 1, stepWidth: 2))
                        func price() -> CBv2FirstTokenProjectedWork {
                            guard
                                case .bounded(let w, _) = s.firstTokenWorkProjection(
                                    for: target, mirrorsSpeculationDepth: true)
                            else { return .unbounded() }
                            return EngineLoopV2.priceFirstTokenWork(
                                w, request: row.request, reusedPrefix: false,
                                targetComputedTokens: 0,
                                admission: policy, calibratedSeconds: nil, idle: false, clock: clock
                            )
                        }
                        var work = price()
                        XCTAssertFalse(
                            s.selectDeadlinePrefill(
                                for: row, start: 0, admission: policy, clock: clock, work: &work,
                                reproject: price))
                        guard case .bounded(_, let duration) = work else { return XCTFail() }
                        let expected = canStop ? (hold == 0 ? 11 : 23) : (hold == 0 ? 10 : 19)
                        XCTAssertEqual(duration, .seconds(expected))
                    }
                }
            }
        }
    }

    func testThreeLongSurvivorsCannotReachTwoRowWidth() throws {
        for grid in [2048, 4096] {
            for hold in [0, 2] {
                try simulate(
                    grid: grid, batch: 4, hold: hold, accept: true, limit: 3,
                    depth: 3, length: grid + 64, trailing: 0
                ) { tokens, forecast, live, price in
                    XCTAssertEqual(forecast, tokens)
                    XCTAssertEqual(price, live, accuracy: 1e-10)
                }
            }
        }
    }

    func testHiddenWaiterChainsAndExactPeaks() throws {
        for grid in [2048, 4096] {
            for hold in [0, 2] {
                for widths in [[320, 62, 2], [381, 3], [320]] {
                    let tight = widths.count == 1
                    let ledger = AdmissionV2(
                        layerKinds: [
                            .init(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
                        ], bytesCapacity: (tight ? 395 : 2048) * 4,
                        config: .init(watermarkFraction: 0))
                    var config = CBv2SchedulerConfig(
                        maxConcurrentRequests: 6, maxBatchedTokensPerStep: 385,
                        prefillChunkSize: grid, maxConcurrentPartialPrefills: 1, maxWaiting: 16)
                    config.decodeStepsBetweenPrefillChunks = hold
                    let s = SchedulerV2(config: config, capacity: ledger)
                    s.fixedPrefillChunkGrid = grid
                    s.disarmsSoloStripe = true
                    s.projectsCheckpointGrid = true
                    func put(_ key: UInt64, _ n: Int, _ limit: Int) throws -> CBv2RequestID {
                        let id = CBv2RequestID(key)
                        try s.enqueue(
                            CBv2Request(
                                id: id, promptTokens: Array(repeating: 3, count: n),
                                maxTokens: limit))
                        return id
                    }
                    let decoder = try put(1, 10, 2)
                    _ = s.plan()
                    s.markPendingSamples(ids: [decoder])
                    s.recordSampled(id: decoder, token: 4)
                    s.speculationPlanner = { $0.id == decoder || widths.count == 2 ? 0 : 3 }
                    s.speculationDraftTokenUpperBound = 3
                    for (index, width) in widths.enumerated() {
                        _ = try put(UInt64(index + 2), width, width < 4 ? 100 : 1)
                    }
                    let target = try put(9, tight ? 64 : 321, tight ? 1 : 8)
                    guard case .bounded(let work, let ops) = s.firstTokenWorkProjection(for: target)
                    else { return XCTFail() }
                    XCTAssertTrue(ledger.canGuarantee(projectedOperations: ops))
                    var cost = 0
                    for _ in 0 ..< (2 + hold) {
                        let plan = s.plan()
                        cost += plan.assignments.reduce(0) { $0 + $1.numTokens }
                        if plan.assignments.contains(where: { $0.id == target }) { break }
                        for (id, n) in plan.assignments {
                            if s.record(for: id)?.request.maxTokens == 100 {
                                if n == 4 { s.rollbackComputed(id: id, tokens: 3) }
                                s.markPendingSamples(ids: [id])
                                s.recordSampled(id: id, token: 5)
                            } else {
                                s.finish(id: id, reason: .length)
                                ledger.releaseAll(id: id)
                            }
                        }
                    }
                    XCTAssertEqual(s.record(for: target)?.numComputedTokens, tight ? 64 : 321)
                    XCTAssertGreaterThanOrEqual(work.scheduledTokens, cost)
                }
            }
        }
    }

    func testSerialReleaseAndWholeFallback() throws {
        for grid in [2048, 4096] {
            for layers in [0, 2] {
                let ledger = AdmissionV2(
                    layerKinds: [.init(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)],
                    bytesCapacity: (grid + 16) * 4, config: .init(watermarkFraction: 0))
                let s = SchedulerV2(
                    config: .init(
                        maxConcurrentRequests: 2, maxBatchedTokensPerStep: grid,
                        prefillChunkSize: grid, maxConcurrentPartialPrefills: 1, maxWaiting: 16),
                    capacity: ledger)
                s.fixedPrefillChunkGrid = grid
                s.disarmsSoloStripe = true
                s.projectsCheckpointGrid = true
                s.mixedPrefillLayers = layers
                let first = CBv2RequestID(1)
                let target = CBv2RequestID(2)
                for id in [first, target] {
                    try s.enqueue(
                        CBv2Request(
                            id: id, promptTokens: Array(repeating: 7, count: grid), maxTokens: 1))
                }
                for whole in [false, true] {
                    s.record(for: target)?.requiresWholePrefill = whole
                    guard case .bounded(let work, let ops) = s.firstTokenWorkProjection(for: target)
                    else { return XCTFail() }
                    XCTAssertTrue(ledger.canGuarantee(projectedOperations: ops))
                    XCTAssertEqual(work.prefillTokens, 2 * grid)
                }
                XCTAssertEqual(s.plan().assignments.map(\.id), [first])
                s.finish(id: first, reason: .length)
                ledger.releaseAll(id: first)
                XCTAssertEqual(s.plan().assignments.map(\.id), [target])
            }
        }
    }
}
