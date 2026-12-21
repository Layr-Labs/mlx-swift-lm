// Copyright © 2026 Eigen Labs.

import XCTest

@testable import MLXLMCommon

/// `CBv2SchedulerConfig.prefillTailAlign` on the company-invariant 2,048 grid
/// with the Qwen4-35B-A3B provider geometry (512 chunk, 2,048 stripe).
final class CBv2PrefillTailAlignTests: XCTestCase {
    private struct Trace: Equatable {
        var steps: [[String]] = []
        var held: [[Int]] = []
        var firstSample: [Int]
        var cuts: [[Range<Int>]]
    }

    private func scheduler(
        align: Bool = true, budget: Int = 6208, partial: Int? = 3, concurrent: Int = 4,
        capacity: CBv2SchedMockCapacity? = nil, decodeSteps: Int = 2
    ) -> SchedulerV2 {
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: concurrent, maxBatchedTokensPerStep: budget,
            prefillChunkSize: 512, soloPrefillStripeTokens: 2048,
            maxConcurrentPartialPrefills: partial)
        config.prefillTailAlign = align
        config.alignThreePromptFinishes = false
        config.prefillDecodeBudget = nil
        config.prefillDecodeMaxRows = nil
        config.decodePriorityEnabled = false
        config.prefillHoldWaitersCap = nil
        config.multiDecodeHoldCap = nil
        config.decodeStepsBetweenPrefillChunks = decodeSteps
        let scheduler = SchedulerV2(config: config, capacity: capacity)
        scheduler.fixedPrefillChunkGrid = 2048
        scheduler.disarmsSoloStripe = true
        return scheduler
    }

    private func enqueue(
        _ scheduler: SchedulerV2, _ count: Int, priority: Int = 0, hint: Int? = nil
    ) throws -> CBv2ScheduledRequest {
        var request = CBv2SchedFixtures.request(
            prompt: Array(repeating: 1, count: count), maxTokens: 512, priority: priority)
        request.prefixCheckpointTargetTokens = hint
        return try scheduler.enqueue(request)
    }

    /// Row `i` arrives before plan `arrivals[i]` (0 = before the first plan).
    /// Plans until every row has sampled its first token.
    private func trace(
        _ engine: SchedulerV2, lengths: [Int], arrivals: [Int],
        file: StaticString = #filePath, line: UInt = #line
    ) throws -> Trace {
        var trace = Trace(
            firstSample: Array(repeating: 0, count: lengths.count),
            cuts: Array(repeating: [], count: lengths.count))
        var index: [CBv2RequestID: Int] = [:]
        var step = 0
        while trace.firstSample.contains(0), step < 200 {
            for i in lengths.indices where arrivals[i] == step {
                let row = try enqueue(engine, lengths[i])
                index[row.id] = i
            }
            let plan = engine.plan()
            step += 1
            trace.steps.append(plan.assignments.map { "\(index[$0.id] ?? -1):\($0.numTokens)" })
            trace.held.append(plan.deferredPromptFinishes.compactMap { index[$0] })
            XCTAssertLessThanOrEqual(
                plan.assignments.reduce(0) { $0 + $1.numTokens },
                engine.config.maxBatchedTokensPerStep, file: file, line: line)
            for (id, n) in plan.assignments {
                guard let i = index[id], let row = engine.record(for: id) else { continue }
                let end = row.numComputedTokens
                if end <= lengths[i] { trace.cuts[i].append(end - n ..< end) }
            }
            for id in CBv2SchedSim.confirm(engine, plan: plan) {
                if let i = index[id], trace.firstSample[i] == 0 { trace.firstSample[i] = step }
            }
        }
        XCTAssertFalse(trace.firstSample.contains(0), "unfinished", file: file, line: line)
        return trace
    }

    /// Every prompt range is one grid cell or the prompt's last part of one,
    /// and both arms cut every row identically.
    private func assertSamePartition(
        _ on: Trace, _ off: Trace, lengths: [Int],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(on.cuts, off.cuts, "partition moved", file: file, line: line)
        for (i, cuts) in on.cuts.enumerated() {
            XCTAssertEqual(cuts.first?.lowerBound, 0, file: file, line: line)
            XCTAssertEqual(cuts.last?.upperBound, lengths[i], file: file, line: line)
            for (a, b) in zip(cuts, cuts.dropFirst()) {
                XCTAssertEqual(a.upperBound, b.lowerBound, file: file, line: line)
            }
            for cut in cuts {
                XCTAssertTrue(cut.lowerBound.isMultiple(of: 2048), file: file, line: line)
                XCTAssertLessThanOrEqual(cut.count, 2048, file: file, line: line)
                XCTAssertTrue(
                    cut.upperBound.isMultiple(of: 2048) || cut.upperBound == lengths[i],
                    file: file, line: line)
            }
        }
    }

    private func compare(
        lengths: [Int], arrivals: [Int], budget: Int = 6208, partial: Int? = 3,
        concurrent: Int = 4, file: StaticString = #filePath, line: UInt = #line
    ) throws -> (on: Trace, off: Trace) {
        let on = try trace(
            scheduler(budget: budget, partial: partial, concurrent: concurrent),
            lengths: lengths, arrivals: arrivals, file: file, line: line)
        let off = try trace(
            scheduler(align: false, budget: budget, partial: partial, concurrent: concurrent),
            lengths: lengths, arrivals: arrivals, file: file, line: line)
        assertSamePartition(on, off, lengths: lengths, file: file, line: line)
        return (on, off)
    }

    // MARK: Measured case

    /// SPEED/QX 4K: three 4,118-token prompts at 6,208. One row started a step
    /// earlier and sampled one step before its peers. Held, its 22-token tail
    /// runs with theirs. Arriving together they already finish together.
    func testThreeFourK118PromptsFinishInTheSameStep() throws {
        let lengths = [4118, 4118, 4118]
        let staggered = try compare(lengths: lengths, arrivals: [0, 1, 1])
        XCTAssertEqual(staggered.off.firstSample, [3, 4, 4])
        XCTAssertEqual(staggered.on.firstSample, [4, 4, 4])
        XCTAssertEqual(staggered.on.held, [[], [], [0], []])
        XCTAssertEqual(staggered.on.steps[2], ["1:2048", "2:2048"])
        XCTAssertEqual(staggered.on.steps[3], ["0:22", "1:22", "2:22"])
        XCTAssertEqual(staggered.off.steps[2], ["0:22", "1:2048", "2:2048"])
        // The grid cap keeps every prompt assignment to one cell: no 2,070-token
        // remainder runs whole, so 3 x 2,070 never meets the 6,208 budget.
        for step in staggered.off.steps + staggered.on.steps {
            for item in step {
                XCTAssertLessThanOrEqual(Int(item.split(separator: ":")[1])!, 2048)
            }
        }

        let together = try compare(lengths: lengths, arrivals: [0, 0, 0])
        XCTAssertEqual(together.on, together.off)
        XCTAssertEqual(together.on.firstSample, [3, 3, 3])
    }

    func testTwoAndFourRowVariants() throws {
        let two = try compare(lengths: [4118, 4118], arrivals: [0, 1])
        XCTAssertEqual(two.off.firstSample, [3, 4])
        XCTAssertEqual(two.on.firstSample, [4, 4])

        let four = Array(repeating: 4118, count: 4)
        let one = try compare(
            lengths: four, arrivals: [0, 1, 1, 1], budget: 8256, partial: 4)
        XCTAssertEqual(one.off.firstSample, [3, 4, 4, 4])
        XCTAssertEqual(one.on.firstSample, [4, 4, 4, 4])
        XCTAssertEqual(one.on.held[2], [0])

        let pair = try compare(
            lengths: four, arrivals: [0, 0, 1, 1], budget: 8256, partial: 4)
        XCTAssertEqual(pair.off.firstSample, [3, 3, 4, 4])
        XCTAssertEqual(pair.on.firstSample, [4, 4, 4, 4])
        XCTAssertEqual(pair.on.held[2], [0, 1])
        XCTAssertEqual(pair.on.steps[3], ["0:22", "1:22", "2:22", "3:22"])
    }

    func testMixedLengths() throws {
        let aligned = try compare(lengths: [3000, 4118, 5000], arrivals: [0, 0, 0])
        XCTAssertEqual(aligned.off.firstSample, [2, 3, 3])
        XCTAssertEqual(aligned.on.firstSample, [3, 3, 3])
        XCTAssertEqual(aligned.on.steps[2], ["0:952", "1:22", "2:904"])

        // A peer two cells from its end cannot finish next plan.
        let far = try compare(lengths: [3000, 4118, 7000], arrivals: [0, 0, 0])
        XCTAssertEqual(far.on, far.off)
        XCTAssertEqual(far.on.firstSample[0], 2)

        // 1,952 + 22 + 204 tokens is more than one cell for the joint step.
        let long = try compare(lengths: [4000, 4118, 4300], arrivals: [0, 0, 0])
        XCTAssertEqual(long.on, long.off)
        XCTAssertEqual(long.on.firstSample, [2, 3, 3])
    }

    // MARK: Decode protection and starvation

    func testDecodeRowsDisableTheHold() throws {
        for decodeSteps in [0, 2] {
            let lengths = [100, 4118, 4118, 4118]
            let arrivals = [0, 1, 2, 2]
            let on = try trace(
                scheduler(decodeSteps: decodeSteps), lengths: lengths, arrivals: arrivals)
            let off = try trace(
                scheduler(align: false, decodeSteps: decodeSteps), lengths: lengths,
                arrivals: arrivals)
            XCTAssertEqual(on, off)
            XCTAssertTrue(on.held.allSatisfy(\.isEmpty))
        }
    }

    func testHeldRowRunsNextPlanWhenPeersStall() throws {
        let engine = scheduler()
        let a = try enqueue(engine, 4118)
        CBv2SchedSim.confirm(engine, plan: engine.plan())
        let b = try enqueue(engine, 4118)
        let c = try enqueue(engine, 4118)
        CBv2SchedSim.confirm(engine, plan: engine.plan())
        let hold = engine.plan()
        XCTAssertEqual(hold.deferredPromptFinishes, [a.id])
        XCTAssertEqual(a.promptFinishState, .spent)
        CBv2SchedSim.confirm(engine, plan: hold)
        engine.pause(b.id)
        engine.pause(c.id)
        let next = engine.plan()
        XCTAssertEqual(next.assignments.map(\.id), [a.id])
        XCTAssertEqual(next.assignments.map(\.numTokens), [22])
        XCTAssertTrue(next.deferredPromptFinishes.isEmpty)
        XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: next), [a.id])
    }

    func testAWaiterIsAdmittedNoLaterThanUnaligned() throws {
        let lengths = [4118, 4118, 4118, 4118]
        let arrivals = [0, 1, 1, 3]
        let on = try trace(scheduler(concurrent: 4), lengths: lengths, arrivals: arrivals)
        let off = try trace(
            scheduler(align: false, concurrent: 4), lengths: lengths, arrivals: arrivals)
        func firstWork(_ trace: Trace) -> Int? {
            trace.steps.firstIndex { $0.contains { $0.hasPrefix("3:") } }
        }
        XCTAssertNotNil(firstWork(on))
        XCTAssertEqual(firstWork(on), firstWork(off))
        XCTAssertLessThanOrEqual(on.firstSample[3], off.firstSample[3])
        XCTAssertEqual(Array(on.firstSample.prefix(3)), [4, 4, 4])
    }

    func testRollbackRestoresTheHeldCellReservationAndEligibility() throws {
        for full in [false, true] {
            let ledger = CBv2SchedMockCapacity()
            let engine = scheduler(capacity: ledger)
            engine.reserveFullSequenceTokens = full
            let a = try enqueue(engine, 4118)
            CBv2SchedSim.confirm(engine, plan: engine.plan())
            let b = try enqueue(engine, 4118)
            let c = try enqueue(engine, 4118)
            CBv2SchedSim.confirm(engine, plan: engine.plan())
            let before = ledger.reserved
            let hold = engine.plan()
            XCTAssertEqual(hold.deferredPromptFinishes, [a.id])
            XCTAssertEqual(hold.assignments.map(\.id), [b.id, c.id])
            XCTAssertEqual(ledger.reserved[a.id], before[a.id])
            XCTAssertEqual(a.numComputedTokens, 4096)
            engine.rollback(hold)
            XCTAssertEqual(ledger.reserved, before)
            XCTAssertEqual(a.promptFinishState, .fresh)
            XCTAssertEqual([a, b, c].map(\.numComputedTokens), [4096, 2048, 2048])
            let again = engine.plan()
            XCTAssertEqual(again.deferredPromptFinishes, [a.id])
            CBv2SchedSim.confirm(engine, plan: again)
            let finish = engine.plan()
            XCTAssertEqual(finish.assignments.map(\.numTokens), [22, 22, 22])
            XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: finish), [a.id, b.id, c.id])
        }
    }

    func testInsufficientTailCapacityKeepsTheFinish() throws {
        // Step three reserves 22 + 2 x 2,048 on top of 8,192; the peers' 44
        // tail tokens no longer fit.
        let ledger = CBv2SchedMockCapacity(tokenLimit: 12_310)
        let engine = scheduler(capacity: ledger)
        let a = try enqueue(engine, 4118)
        CBv2SchedSim.confirm(engine, plan: engine.plan())
        _ = try enqueue(engine, 4118)
        _ = try enqueue(engine, 4118)
        CBv2SchedSim.confirm(engine, plan: engine.plan())
        let plan = engine.plan()
        XCTAssertTrue(plan.deferredPromptFinishes.isEmpty)
        XCTAssertTrue(plan.assignments.contains { $0.id == a.id && $0.numTokens == 22 })
    }

    func testNoHoldOutsideTheCohort() throws {
        for mode in [
            "off", "priority", "pause", "cancel", "hint", "preempted", "slice", "spent",
            "longTail",
        ] {
            let engine = scheduler(align: mode != "off")
            let longTail = mode == "longTail"
            let a = try enqueue(engine, longTail ? 6096 : 4118)
            CBv2SchedSim.confirm(engine, plan: engine.plan())
            let peer = longTail ? 4126 : 4118
            let b = try enqueue(engine, peer, hint: mode == "hint" ? 3072 : nil)
            _ = try enqueue(engine, peer, priority: mode == "priority" ? 1 : 0)
            CBv2SchedSim.confirm(engine, plan: engine.plan())
            switch mode {
            case "pause": engine.pause(b.id)
            case "cancel": engine.requestCancel(b.id)
            case "preempted": b.preemptionCount = 1
            case "slice": engine.layerSlicedPrefillEnabled = true
            case "spent": a.promptFinishState = .spent
            default: break
            }
            let plan = engine.plan()
            XCTAssertTrue(plan.deferredPromptFinishes.isEmpty, mode)
            XCTAssertTrue(plan.assignments.contains { $0.id == a.id }, mode)
            XCTAssertEqual(a.remainingTokens, 0, mode)
        }
    }

    func testOtherSchedulersAreUnchanged() throws {
        let lengths = [4118, 4118, 4118]
        let arrivals = [0, 1, 1]
        let variants: [(String, (Bool) -> SchedulerV2)] = [
            ("partialOne", { self.scheduler(align: $0, partial: 1) }),
            (
                "rowCap",
                { align in
                    var config = self.scheduler(align: align).config
                    config.maxPrefillRowsPerStep = 2
                    let s = SchedulerV2(config: config)
                    s.fixedPrefillChunkGrid = 2048
                    s.disarmsSoloStripe = true
                    return s
                }
            ),
            (
                "noInvariantGrid",
                { align in
                    let s = self.scheduler(align: align)
                    s.disarmsSoloStripe = false
                    return s
                }
            ),
            (
                "noGrid",
                { align in
                    let s = self.scheduler(align: align)
                    s.fixedPrefillChunkGrid = nil
                    return s
                }
            ),
        ]
        for (name, make) in variants {
            let on = try trace(make(true), lengths: lengths, arrivals: arrivals)
            let off = try trace(make(false), lengths: lengths, arrivals: arrivals)
            XCTAssertEqual(on, off, name)
            XCTAssertTrue(on.held.allSatisfy(\.isEmpty), name)
        }
    }

    func testThreePromptAlignmentKeepsOwnership() throws {
        func make(_ align: Bool) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 3, maxBatchedTokensPerStep: 6208, prefillChunkSize: 512,
                soloPrefillStripeTokens: 2048, maxConcurrentPartialPrefills: 3)
            config.alignThreePromptFinishes = true
            config.prefillTailAlign = align
            config.prefillDecodeBudget = nil
            config.prefillDecodeMaxRows = nil
            config.decodePriorityEnabled = false
            config.prefillHoldWaitersCap = nil
            config.multiDecodeHoldCap = nil
            let scheduler = SchedulerV2(config: config)
            scheduler.fixedPrefillChunkGrid = 2048
            scheduler.disarmsSoloStripe = true
            return scheduler
        }
        let lengths = [4118, 4118, 4118]
        let on = try trace(make(true), lengths: lengths, arrivals: [0, 1, 1])
        let off = try trace(make(false), lengths: lengths, arrivals: [0, 1, 1])
        XCTAssertEqual(on, off)
    }

    func testSwitchParsing() {
        XCTAssertTrue(CBv2SchedulerConfig.prefillTailAlign(environment: [:]))
        for raw in ["1", "on", "true", "", "2", "yes"] {
            XCTAssertTrue(
                CBv2SchedulerConfig.prefillTailAlign(
                    environment: ["DARKBLOOM_QWEN4_PREFILL_TAIL_ALIGN": raw]), raw)
        }
        for raw in ["0", " 0 ", "off", "OFF", "false", "no"] {
            XCTAssertFalse(
                CBv2SchedulerConfig.prefillTailAlign(
                    environment: ["DARKBLOOM_QWEN4_PREFILL_TAIL_ALIGN": raw]), raw)
        }
        XCTAssertEqual(
            CBv2SchedulerConfig(maxConcurrentRequests: 1).prefillTailAlign,
            CBv2SchedulerConfig.envPrefillTailAlign)
    }
}
