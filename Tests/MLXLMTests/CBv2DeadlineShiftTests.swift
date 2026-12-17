import XCTest

@testable import MLXLMCommon

private enum Shift: String, CaseIterable {
    case clamp, adaptive, gate, alwaysPlain, steady, eos, exactFit, noPeer
    case fullJump, fullStop, fullPlain

    func run(
        grid: Int, hold: Int, first: Int, second: Int, size: Int, layers: Int = 0,
        accept: Bool = true
    ) throws
        -> (live: Int, forecast: Int, service: Double, price: Double, peerReserved: Bool)?
    {
        let full = self == .fullJump || self == .fullStop || self == .fullPlain
        let gate = full || self == .gate || self == .alwaysPlain || self == .eos
        let batch = full ? 4 : (gate ? 3 : (self == .adaptive || self == .steady ? 1 : 2))
        let limit = self == .alwaysPlain || self == .fullPlain ? 0 : 3
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: full ? 4 : 6,
            maxBatchedTokensPerStep: grid, prefillChunkSize: grid,
            maxConcurrentPartialPrefills: 1, maxWaiting: 16)
        config.decodeStepsBetweenPrefillChunks = hold
        let s = SchedulerV2(config: config)
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.projectsCheckpointGrid = true
        s.mixedPrefillLayers = layers
        let ids = (1 ... batch).map { CBv2RequestID(UInt64($0)) }
        let stop = self == .eos || self == .fullStop
        for (i, id) in ids.enumerated() {
            let short = i == 0 && batch > 1 && self != .eos
            let maximum = full ? [4, 4, 5, 200][i] : (short ? 3 : 200)
            try s.enqueue(
                CBv2Request(
                    id: id, promptTokens: Array(repeating: 3, count: 10),
                    maxTokens: maximum, stopTokens: stop && i == 0 ? [99] : []))
        }
        for _ in 0 ..< 2 {
            _ = s.plan()
            s.markPendingSamples(ids: ids)
            for id in ids { s.recordSampled(id: id, token: 4) }
        }
        var step = 0
        let ceiling: (Int) -> Int = { gate && $0 > 2 ? 0 : limit }
        s.speculationDraftTokenUpperBound = 3
        s.speculationDepthCeiling = ceiling
        s.speculationPlanner = { [weak s] _ in
            let left =
                s?.running.filter { $0.generatedTokenCount > 0 }.map {
                    $0.request.maxTokens - $0.generatedTokenCount
                } ?? []
            let offer = self == .adaptive && step == 1 ? 0 : ceiling(left.count)
            return EngineLoopV2.mtpDepthWithinOutputBudget(
                offeredDepth: offer, remainingTokens: left)
        }
        let peer = CBv2RequestID(14)
        let target = CBv2RequestID(15)
        func add(_ id: CBv2RequestID, _ length: Int, _ output: Int) throws {
            try s.enqueue(
                CBv2Request(
                    id: id, promptTokens: Array(repeating: 7, count: length),
                    maxTokens: output, priority: id == peer ? 0 : 1))
        }
        let cohort = full ? 2 : batch
        try add(CBv2RequestID(12), grid - size - cohort, first)
        try add(CBv2RequestID(13), size, second)
        let trailing = grid - 64 - (self == .exactFit ? size : 0) - max(1, cohort - 1) * (limit + 1)
        if self != .noPeer { try add(peer, trailing, 1) }
        try add(target, 64, 8)
        guard case .bounded(let tokens, let ops) = s.firstTokenWorkProjection(for: target),
            case .bounded(let shaped, _) = s.firstTokenWorkProjection(
                for: target, mirrorsSpeculationDepth: true)
        else { return nil }
        let shape = CBv2DecodeRateShape(batchRows: 3, tokensPerStep: 1, stepWidth: 4)
        let price =
            Double(shaped.prefillTokens) / Double(grid) + shaped.batchDecodeTokens(rate: shape)! / 8
        let reserved = ops.contains { op in
            if case .reserve(let r) = op { return r.id == peer && r.additionalTokens == trailing }
            return false
        }
        var live = 0
        var service = 0.0
        var turns: [CBv2RequestID: Int] = [:]
        for index in 1 ... 200 {
            step = index
            let plan = s.plan()
            let decoding = plan.assignments.filter { s.record(for: $0.id)!.generatedTokenCount > 0 }
                .count
            if decoding > 0 { service += max(1, Double(decoding) / 3) / 8 }
            for (id, n) in plan.assignments {
                let row = s.record(for: id)!
                let prompt = row.generatedTokenCount == 0
                if prompt {
                    if s.canSlicePrefill(row, start: 0, width: n, sharing: decoding > 0) {
                        turns[id, default: 0] += 1
                        if turns[id]! < 20 {
                            row.prefillSlice = CBv2PrefillLayerSlice(width: n)
                            row.numComputedTokens = 0
                            continue
                        }
                    }
                    row.prefillSlice = nil
                    service += Double(n) / Double(grid)
                }
                live += n
                if id == target { continue }
                let end = stop && id == ids[0] && step == 1
                let samples = prompt || !accept ? 1 : n
                if !prompt && samples < n { s.rollbackComputed(id: id, tokens: n - samples) }
                s.markPendingSamples(counts: [(id, samples)])
                for _ in 0 ..< samples { s.recordSampled(id: id, token: end ? 99 : 6) }
                if end || row.generatedTokenCount >= row.request.maxTokens {
                    s.finish(id: id, reason: end ? .stop : .length)
                }
            }
            if s.record(for: target)!.numComputedTokens == 64 {
                return (live, tokens.scheduledTokens, service, price, reserved)
            }
        }
        preconditionFailure("target did not sample")
    }

    static func sweep(accept: Bool, _ visit: (String, Int, Int, Double, Double, Bool) -> Void)
        throws
    {
        for grid in [2048, 4096] {
            for mode in allCases {
                for hold in [0, 2] {
                    for size in [64, 127] {
                        for first in [1, 2, 8] {
                            for second in [1, 2, 8] {
                                let label = "\(grid)-\(mode)-\(hold)-\(size)-\(first)-\(second)"
                                if let r = try mode.run(
                                    grid: grid, hold: hold, first: first,
                                    second: second, size: size, accept: accept)
                                {
                                    visit(
                                        label, r.live, r.forecast, r.service, r.price,
                                        r.peerReserved)
                                } else {
                                    visit(label, 0, 0, 0, 0, false)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

final class CBv2DeadlineShiftTests: XCTestCase {
    func testShiftSweep() throws {
        var count = 0
        for accept in [false, true] {
            try Shift.sweep(accept: accept) { label, live, forecast, service, price, _ in
                XCTAssertGreaterThan(live, 0, label)
                XCTAssertGreaterThanOrEqual(forecast, live, label)
                XCTAssertGreaterThanOrEqual(price + 1e-10, service, label)
                count += 1
            }
        }
        XCTAssertEqual(count, 1584)
    }

    func testHeldEarlyDecoderCoversRejectionAtTheSameAdmissionSnapshot() throws {
        for grid in [2048, 4096] {
            for mode in [Shift.exactFit, .noPeer] {
                for size in [64, 127] {
                    let accepted = try XCTUnwrap(
                        mode.run(
                            grid: grid, hold: 2, first: 1,
                            second: 8, size: size))
                    let rejected = try XCTUnwrap(
                        mode.run(
                            grid: grid, hold: 2, first: 1,
                            second: 8, size: size, accept: false))
                    XCTAssertEqual(rejected.live, accepted.live + 6)
                    XCTAssertGreaterThanOrEqual(accepted.forecast, rejected.live)
                    XCTAssertEqual(rejected.forecast, accepted.forecast)
                    XCTAssertGreaterThanOrEqual(rejected.price + 1e-10, rejected.service)
                    XCTAssertEqual(rejected.price, accepted.price, accuracy: 1e-10)
                }
            }
        }
    }

    func testShiftControlsAndSlicedPeers() throws {
        for grid in [2048, 4096] {
            for mode in Shift.allCases {
                for hold in [0, 2] {
                    for layers in [0, 2] {
                        let r = try XCTUnwrap(
                            mode.run(
                                grid: grid, hold: hold, first: 1, second: 1,
                                size: 64, layers: layers), "\(mode) H=\(hold) L=\(layers)")
                        XCTAssertGreaterThanOrEqual(r.forecast, r.live)
                        XCTAssertGreaterThanOrEqual(r.price + 1e-10, r.service)
                        if layers == 0, mode == .clamp || mode == .adaptive {
                            XCTAssertTrue(r.peerReserved)
                            XCTAssertEqual(r.live, 2 * grid + 4 * hold)
                        }
                        if layers == 0, mode == .noPeer { XCTAssertFalse(r.peerReserved) }
                    }
                }
            }
        }
    }

    func testEarlierPartialCellExposesTrailingPrompts() throws {
        for grid in [2048, 4096] {
            for gated in [false, true] {
                for accept in [false, true] {
                    try checkPartialCell(grid: grid, gated: gated, accept: accept)
                }
            }
        }
    }

    private func checkPartialCell(grid: Int, gated: Bool, accept: Bool) throws {
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: 3, maxBatchedTokensPerStep: gated ? grid : 2 * grid,
            prefillChunkSize: grid, maxConcurrentPartialPrefills: 1,
            mixedStepPrefillTokenCap: gated ? nil : 256, maxWaiting: 16)
        config.decodeStepsBetweenPrefillChunks = 2
        let s = SchedulerV2(config: config)
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.projectsCheckpointGrid = true
        func add(_ key: Int, _ length: Int, _ output: Int, priority: Int = 1) throws
            -> CBv2RequestID
        {
            let id = CBv2RequestID(UInt64(key))
            try s.enqueue(
                CBv2Request(
                    id: id, promptTokens: Array(repeating: 7, count: length),
                    maxTokens: output, priority: priority))
            return id
        }
        let first = try add(1, 10, gated ? 10 : 7)
        let second = try add(2, 10, gated ? 7 : 4)
        for _ in 0 ..< 2 {
            _ = s.plan()
            s.markPendingSamples(ids: [first, second])
            for id in [first, second] { s.recordSampled(id: id, token: 4) }
        }
        let ceiling: (Int) -> Int = { $0 > (gated ? 1 : 3) ? 0 : 3 }
        s.speculationDraftTokenUpperBound = 3
        s.speculationDepthCeiling = ceiling
        var depth = 0
        s.speculationPlanner = { _ in depth }
        let ahead =
            gated
            ? [(32, 1), (4, 16), (2, 1), (grid + 128, 2), (320, 3), (grid - 128, 1)]
            : [(grid - 66, 1), (64, 2), (grid + 128, 1), (321, 2)]
        for (index, pair) in ahead.enumerated() { _ = try add(index + 10, pair.0, pair.1) }
        let trailing = gated ? [grid - 65, 16, 32] : [grid - 68]
        let peers = try trailing.enumerated().map {
            try add(60 + $0.offset, $0.element, 1, priority: 0)
        }
        let target = try add(90, 64, 8)
        let row = try XCTUnwrap(s.record(for: target))
        let tokens = s.firstTokenWorkProjection(for: target)
        let shaped = s.firstTokenWorkProjection(for: target, mirrorsSpeculationDepth: true)
        guard case .bounded(let work, let ops) = tokens, case .bounded(let batch, _) = shaped
        else { return XCTFail("Expected a finite multi-cell forecast") }
        for (peer, length) in zip(peers, trailing) {
            let reserved = ops.reduce(0) { sum, op in
                if case .reserve(let r) = op, r.id == peer { return sum + r.additionalTokens }
                return sum
            }
            XCTAssertEqual(reserved, length)
        }
        // With all rows forced whole, both work and the KV ledger must match OFF.
        s.mixedPrefillLayers = 2
        for r in s.running + s.waiting { r.requiresWholePrefill = true }
        XCTAssertEqual(tokens, s.firstTokenWorkProjection(for: target))
        XCTAssertEqual(
            shaped, s.firstTokenWorkProjection(for: target, mirrorsSpeculationDepth: true))
        for r in s.running + s.waiting { r.requiresWholePrefill = false }
        s.mixedPrefillLayers = 0
        let policy = CBv2FirstTokenDeadlineAdmission(
            deadline: ContinuousClock.now + .seconds(2.75),
            conservativePrefillTokensPerSecond: Double(grid),
            conservativeDecodeTokensPerSecond: Double(grid))
        var decision = EngineLoopV2.priceFirstTokenWork(
            work, request: row.request, reusedPrefix: false,
            targetComputedTokens: 0, admission: policy, calibratedSeconds: nil, idle: false,
            clock: .continuous)
        XCTAssertFalse(
            s.selectDeadlinePrefill(
                for: row, start: 0, admission: policy, clock: .continuous,
                work: &decision
            ) {
                XCTFail("OFF cannot retry with slicing")
                return .unbounded(reason: .unsupportedScheduler)
            })

        let shape = CBv2DecodeRateShape(batchRows: 3, tokensPerStep: 1, stepWidth: gated ? 4 : 1)
        var live = 0
        var service = 0.0
        for _ in 0 ..< 64 {
            let remaining = s.running.filter { $0.generatedTokenCount > 0 }.map {
                $0.request.maxTokens - $0.generatedTokenCount
            }
            depth = EngineLoopV2.mtpDepthWithinOutputBudget(
                offeredDepth: ceiling(remaining.count), remainingTokens: remaining)
            let plan = s.plan()
            if !remaining.isEmpty { service += max(1, Double(depth + 1) / shape.stepWidth) / 8 }
            for (id, n) in plan.assignments {
                live += n
                let r = try XCTUnwrap(s.record(for: id))
                let prompt = r.generatedTokenCount == 0
                if prompt { service += Double(n) / Double(grid) }
                if id == target || r.numComputedTokens < r.request.promptTokens.count { continue }
                let take = prompt || !accept || (gated && id == first) ? 1 : n
                if !prompt && take < n { s.rollbackComputed(id: id, tokens: n - take) }
                s.markPendingSamples(counts: [(id, take)])
                for _ in 0 ..< take { s.recordSampled(id: id, token: 6) }
                if r.generatedTokenCount >= r.request.maxTokens {
                    s.finish(id: id, reason: .length)
                }
            }
            if row.numComputedTokens == 64 { break }
        }
        XCTAssertEqual(row.numComputedTokens, 64)
        if accept { XCTAssertEqual(live, 3 * grid + (gated ? 388 : 451)) }
        XCTAssertGreaterThanOrEqual(work.scheduledTokens, live)
        let price =
            Double(batch.prefillTokens) / Double(grid)
            + (try XCTUnwrap(batch.batchDecodeTokens(rate: shape))) / 8
        XCTAssertGreaterThanOrEqual(price + 1e-10, service)
    }
}
