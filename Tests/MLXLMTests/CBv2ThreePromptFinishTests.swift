// Copyright © 2026 Eigen Labs.

import XCTest

@testable import MLXLMCommon

final class CBv2ThreePromptFinishTests: XCTestCase {
    private func scheduler(
        enabled: Bool = true, extended: Bool = false, capacity: CBv2SchedMockCapacity? = nil, budget: Int = 6208
    ) -> SchedulerV2 {
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: 3, maxBatchedTokensPerStep: budget, prefillChunkSize: 512,
            soloPrefillStripeTokens: 2048, maxConcurrentPartialPrefills: 3)
        config.alignThreePromptFinishes = enabled
        config.allowSecondPromptDeferral = extended
        // These cases qualify the opt-in trio policy alone.
        config.prefillTailAlign = false
        config.prefillDecodeBudget = nil
        config.prefillDecodeMaxRows = nil
        config.decodePriorityEnabled = false
        config.prefillHoldWaitersCap = nil
        config.multiDecodeHoldCap = nil
        config.decodeStepsBetweenPrefillChunks = 1
        let scheduler = SchedulerV2(config: config, capacity: capacity)
        scheduler.fixedPrefillChunkGrid = 2048
        scheduler.disarmsSoloStripe = true
        return scheduler
    }

    private func enqueue(
        _ scheduler: SchedulerV2, _ count: Int = 4096, priority: Int = 0, hint: Int? = nil
    ) throws -> CBv2ScheduledRequest {
        var request = CBv2SchedFixtures.request(
            prompt: Array(repeating: 1, count: count), maxTokens: 512, priority: priority)
        request.prefixCheckpointTargetTokens = hint
        return try scheduler.enqueue(request)
    }

    func testThreeColdPromptsFinishTogetherWithoutMovingGridBoundaries() throws {
        for length in [4096, 50_000, 131_072, 300_000] {
            for early in 1 ... 2 {
                let engine = scheduler()
                var rows = try (0 ..< early).map { _ in try enqueue(engine, length) }
                XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: engine.plan()).isEmpty)
                for _ in early ..< 3 { rows.append(try enqueue(engine, length)) }
                var steps = 1
                var samples: [CBv2RequestID] = []
                while samples.isEmpty && steps < 160 {
                    let plan = engine.plan()
                    XCTAssertFalse(plan.assignments.isEmpty)
                    XCTAssertLessThanOrEqual(plan.assignments.reduce(0) { $0 + $1.numTokens }, 6208)
                    for (id, n) in plan.assignments {
                        let end = try XCTUnwrap(engine.record(for: id)).numComputedTokens
                        XCTAssertTrue((end - n).isMultiple(of: 2048))
                        XCTAssertEqual(n, min(2048, length - (end - n)))
                    }
                    samples = CBv2SchedSim.confirm(engine, plan: plan)
                    steps += 1
                }
                XCTAssertEqual(steps, (length + 2047) / 2048 + 1)
                XCTAssertEqual(samples, rows.map(\.id))
                XCTAssertTrue(rows.allSatisfy { $0.isDecodeReady })
                XCTAssertEqual(engine.plan().assignments.map(\.numTokens), [1, 1, 1])
            }
        }
    }

    func testRollbackRefundsTheDeferredCellExactlyOnce() throws {
        for full in [false, true] {
            let ledger = CBv2SchedMockCapacity()
            let engine = scheduler(capacity: ledger)
            engine.reserveFullSequenceTokens = full
            let a = try enqueue(engine)
            _ = engine.plan()
            let initial = ledger.reserved
            let b = try enqueue(engine)
            let c = try enqueue(engine)
            let plan = engine.plan()
            XCTAssertEqual(plan.assignments.map(\.id), [b.id, c.id])
            XCTAssertEqual(a.numComputedTokens, 2048)
            XCTAssertEqual(ledger.reserved[a.id], initial[a.id])
            engine.rollback(plan)
            XCTAssertEqual(ledger.reserved, initial)
            XCTAssertEqual([a, b, c].map(\.numComputedTokens), [2048, 0, 0])
            XCTAssertEqual(engine.plan().assignments.map(\.id), [b.id, c.id])
            let finish = engine.plan()
            XCTAssertEqual(finish.assignments.map(\.id), [a.id, b.id, c.id])
            XCTAssertEqual(ledger.totalReserved, full ? 3 * 4608 : 3 * 4096)
            engine.rollback(finish)
            XCTAssertEqual([a, b, c].map(\.numComputedTokens), [2048, 2048, 2048])
            XCTAssertEqual(ledger.totalReserved, full ? 3 * 4608 : 3 * 2048)
        }
    }

    func testNoDeferralOutsideQualifiedCohort() throws {
        for mode in ["off", "differentPriority", "oneTail", "longTail", "cancel", "pause",
            "fourth", "shortBudget", "two", "refusal", "slice", "hint", "preempted"]
        {
            let cap = CBv2SchedMockCapacity(tokenLimit: mode == "refusal" ? 6144 : .max)
            let engine = scheduler(
                enabled: mode != "off", capacity: cap, budget: mode == "shortBudget" ? 6144 : 6208)
            let a = try enqueue(engine)
            _ = engine.plan()
            let length = mode == "oneTail" ? 2049 : mode == "longTail" ? 6144 : 4096
            let b = try enqueue(engine, length, hint: mode == "hint" ? 3072 : nil)
            if mode != "two" { _ = try enqueue(engine, priority: mode == "differentPriority" ? 1 : 0) }
            if mode == "cancel" { engine.requestCancel(b.id) }
            if mode == "pause" { engine.pause(b.id) }
            if mode == "fourth" { _ = try enqueue(engine) }
            if mode == "slice" { engine.layerSlicedPrefillEnabled = true }
            if mode == "preempted" { b.preemptionCount = 1 }
            let plan = engine.plan()
            XCTAssertTrue(plan.assignments.contains { $0.id == a.id && $0.numTokens == 2048 }, mode)
            XCTAssertEqual(a.numComputedTokens, 4096, mode)
        }
    }

    func testReplacementCannotDeferTheSameRequestAgain() throws {
        let engine = scheduler()
        let a = try enqueue(engine)
        let b = try enqueue(engine)
        _ = engine.plan()
        let c = try enqueue(engine)
        let deferred = engine.plan()
        XCTAssertEqual(deferred.assignments.map(\.id), [c.id])
        XCTAssertEqual(deferred.deferredPromptFinishes, [a.id, b.id])
        engine.requestCancel(c.id)
        XCTAssertNotNil(engine.finish(id: c.id, reason: .cancelled))
        let d = try enqueue(engine)
        let next = engine.plan()
        XCTAssertEqual(next.assignments.map(\.id), [a.id, b.id, d.id])
        XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: next), [a.id, b.id])
    }

    func testInsufficientTailCapacityKeepsOriginalAssignment() throws {
        let ledger = CBv2SchedMockCapacity(tokenLimit: 8192)
        let engine = scheduler(capacity: ledger)
        let a = try enqueue(engine)
        _ = engine.plan()
        let b = try enqueue(engine)
        let c = try enqueue(engine)
        let plan = engine.plan()
        XCTAssertEqual(plan.assignments.map(\.id), [a.id, b.id, c.id])
        XCTAssertEqual(ledger.totalReserved, 8192)
        XCTAssertTrue(plan.deferredPromptFinishes.isEmpty)
        XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: plan), [a.id])
    }

    func testDecodeIncumbentAndNewPromptsKeepParentOrder() throws {
        let engine = scheduler()
        let a = try enqueue(engine, 2048)
        XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: engine.plan()), [a.id])
        let b = try enqueue(engine)
        let c = try enqueue(engine)
        let plan = engine.plan()
        XCTAssertEqual(plan.assignments.map(\.id), [a.id, b.id, c.id])
        XCTAssertEqual(plan.assignments.map(\.numTokens), [1, 2048, 2048])
        XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: plan), [a.id])
        XCTAssertEqual(engine.plan().assignments.map(\.id), [a.id])
    }

    private func stagger(
        _ engine: SchedulerV2, length: Int = 8192
    ) throws -> [CBv2ScheduledRequest] {
        let a = try enqueue(engine, length)
        XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: engine.plan()).isEmpty)
        let b = try enqueue(engine, length)
        XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: engine.plan()).isEmpty)
        let c = try enqueue(engine, length)
        let joined = engine.plan()
        XCTAssertEqual(joined.assignments.map(\.id), [a.id, b.id, c.id])
        XCTAssertTrue(joined.promptFinishUndo.isEmpty)
        XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: joined).isEmpty)
        return [a, b, c]
    }

    func testTwoStepSkewOnlyForAlreadyPresentRows() throws {
        for length in [6146, 8192, 50_000, 131_072, 300_000] {
            let engine = scheduler(extended: true)
            let rows = try stagger(engine, length: length)
            var steps = 3
            var held: [[CBv2RequestID]] = []
            var samples: [CBv2RequestID] = []
            while samples.isEmpty && steps < 160 {
                let p = engine.plan()
                if !p.deferredPromptFinishes.isEmpty { held.append(p.deferredPromptFinishes) }
                XCTAssertFalse(p.assignments.isEmpty)
                XCTAssertLessThanOrEqual(p.assignments.reduce(0) { $0 + $1.numTokens }, 6208)
                for (id, n) in p.assignments {
                    let end = try XCTUnwrap(engine.record(for: id)).numComputedTokens
                    XCTAssertTrue((end - n).isMultiple(of: 2048))
                    XCTAssertEqual(n, min(2048, length - (end - n)))
                }
                samples = CBv2SchedSim.confirm(engine, plan: p)
                steps += 1
            }
            XCTAssertEqual(held, [[rows[0].id], [rows[0].id, rows[1].id]])
            XCTAssertEqual(steps, (length + 2047) / 2048 + 2)
            XCTAssertEqual(samples, rows.map(\.id))
            XCTAssertEqual(engine.plan().assignments.map(\.numTokens), [1, 1, 1])
        }
        let short = scheduler(extended: true)
        let a = try enqueue(short)
        _ = short.plan()
        _ = try enqueue(short)
        XCTAssertEqual(CBv2SchedSim.confirm(short, plan: short.plan()), [a.id])
    }

    func testBothHoldRollbacksRestoreBudgetAndCursor() throws {
        for full in [false, true] {
            let ledger = CBv2SchedMockCapacity()
            let engine = scheduler(extended: true, capacity: ledger)
            engine.reserveFullSequenceTokens = full
            let rows = try stagger(engine)
            let initial = ledger.reserved
            let first = engine.plan()
            XCTAssertEqual(first.deferredPromptFinishes, [rows[0].id])
            XCTAssertEqual(first.assignments.map(\.id), [rows[1].id, rows[2].id])
            XCTAssertEqual(rows.map(\.numComputedTokens), [6144, 6144, 4096])
            let afterFirst = rows.map(\.promptFinishState)
            guard case .oneMore(let cursors) = afterFirst[0] else {
                return XCTFail("expected one permitted continuation")
            }
            XCTAssertEqual(cursors.map(\.start), [6144, 6144, 4096])
            engine.rollback(first)
            XCTAssertEqual(ledger.reserved, initial)
            XCTAssertTrue(rows.allSatisfy { $0.promptFinishState == .fresh })
            XCTAssertEqual(rows.map(\.numComputedTokens), [6144, 4096, 2048])
            _ = engine.plan()
            XCTAssertEqual(rows.map(\.promptFinishState), afterFirst)
            let priorSecond = ledger.reserved
            let second = engine.plan()
            XCTAssertEqual(second.deferredPromptFinishes, [rows[0].id, rows[1].id])
            XCTAssertEqual(second.assignments.map(\.id), [rows[2].id])
            XCTAssertEqual(rows.map(\.promptFinishState), [.spent, .spent, .fresh])
            engine.rollback(second)
            XCTAssertEqual(rows.map(\.promptFinishState), afterFirst)
            XCTAssertEqual(rows.map(\.numComputedTokens), [6144, 6144, 4096])
            XCTAssertEqual(ledger.reserved, priorSecond)
            XCTAssertEqual(engine.plan().deferredPromptFinishes, [rows[0].id, rows[1].id])
            let finish = engine.plan()
            XCTAssertEqual(finish.assignments.map(\.id), rows.map(\.id))
            XCTAssertEqual(ledger.totalReserved, 3 * (full ? 8704 : 8192))
            engine.rollback(finish)
            XCTAssertEqual(ledger.totalReserved, 3 * (full ? 8704 : 6144))
            XCTAssertEqual(rows.map(\.promptFinishState), [.spent, .spent, .fresh])
        }
    }

    func testCapacityAndSingleTokenTailVeto() throws {
        for mode in ["one", "off", "capacity", "singleton", "unequal"] {
            let ledger = CBv2SchedMockCapacity(tokenLimit: mode == "capacity" ? 24_575 : .max)
            let engine = scheduler(
                enabled: mode != "off", extended: mode != "one", capacity: ledger)
            let len = mode == "singleton" ? 8193 : 8192
            let a = try enqueue(engine, len)
            _ = engine.plan()
            _ = try enqueue(engine, len)
            _ = engine.plan()
            _ = try enqueue(engine, mode == "unequal" ? 8191 : len)
            _ = engine.plan()
            let step = engine.plan()
            XCTAssertTrue(step.promptFinishUndo.isEmpty, mode)
            XCTAssertTrue(step.assignments.contains { $0.id == a.id }, mode)
            XCTAssertEqual(a.promptFinishState, .fresh, mode)
        }
    }

    func testSecondHoldRechecksPeerAndScratchUndo() throws {
        for mode in ["replacement", "cursor", "fourth", "filtered", "capacity"] {
            let ledger = CBv2SchedMockCapacity()
            let engine = scheduler(extended: true, capacity: ledger)
            let rows = try stagger(engine)
            let first = engine.plan()
            XCTAssertEqual(first.deferredPromptFinishes, [rows[0].id])
            let prior = rows.map(\.promptFinishState)
            if mode == "filtered" {
                var undo = engine.plan()
                XCTAssertEqual(undo.deferredPromptFinishes, [rows[0].id, rows[1].id])
                engine.requestCancel(rows[2].id)
                XCTAssertNotNil(engine.finish(id: rows[2].id, reason: .cancelled))
                // EngineLoop releases the KV separately from scheduler.finish.
                ledger.releaseAll(id: rows[2].id)
                undo.assignments.removeAll()
                engine.rollback(undo)
                XCTAssertEqual(rows[0].promptFinishState, prior[0])
                XCTAssertEqual(rows[1].promptFinishState, .fresh)
                XCTAssertEqual(ledger.totalReserved, 12_288)
                continue
            }
            if mode == "replacement" {
                let old = rows[2]
                engine.requestCancel(old.id)
                XCTAssertNotNil(engine.finish(id: old.id, reason: .cancelled))
                ledger.releaseAll(id: old.id)
                let replacement = try engine.enqueue(old.request)
                XCTAssertNotEqual(old.arrivalSeq, replacement.arrivalSeq)
                engine.pause(rows[0].id)
                engine.pause(rows[1].id)
                let recovery = engine.plan()
                XCTAssertEqual(recovery.assignments.map(\.id), [replacement.id])
                XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: recovery).isEmpty)
                let catchUp = engine.plan()
                XCTAssertEqual(catchUp.assignments.map(\.id), [replacement.id])
                XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: catchUp).isEmpty)
                XCTAssertEqual(replacement.numComputedTokens, 4096)
                engine.resume(rows[0].id)
                engine.resume(rows[1].id)
            } else if mode == "cursor" {
                // Keep all live row identities and the same one-cell gap.
                // A mismatched continuation alone must veto another deferral.
                guard case .oneMore(let snapshot) = prior[0] else { return XCTFail("missing hold") }
                rows[0].promptFinishState = .oneMore(snapshot.map {
                    CBv2PromptCursor(id: $0.id, arrival: $0.arrival,
                        start: $0.start + ($0.id == rows[2].id ? 2048 : 0))
                })
            } else if mode == "capacity" {
                ledger.tokenLimit = 24_575
            } else {
                _ = try enqueue(engine, 6144)
            }
            let plan = engine.plan()
            XCTAssertTrue(plan.deferredPromptFinishes.isEmpty, mode)
            XCTAssertTrue(plan.assignments.contains { $0.id == rows[0].id }, mode)
        }
    }

    func testTwoStepSoloOrPairLeadAndExactHeadroom() throws {
        for leaders in 1 ... 2 {
            for short in 0 ... 1 {
                let ledger = CBv2SchedMockCapacity(tokenLimit: 3 * 8192 - short)
                let engine = scheduler(extended: true, capacity: ledger)
                var rows = try (0 ..< leaders).map { _ in try enqueue(engine, 8192) }
                for _ in 0 ..< 2 {
                    let p = engine.plan()
                    XCTAssertTrue(p.deferredPromptFinishes.isEmpty)
                    XCTAssertEqual(p.assignments.map(\.numTokens), Array(repeating: 2048, count: leaders))
                    XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: p).isEmpty)
                }
                for _ in leaders ..< 3 { rows.append(try enqueue(engine, 8192)) }
                let all = rows.map(\.id)
                let join = engine.plan()
                XCTAssertEqual(join.assignments.map(\.id), all)
                XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: join).isEmpty)
                let first = engine.plan()
                if short == 1 {
                    XCTAssertTrue(first.deferredPromptFinishes.isEmpty)
                    XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: first), Array(all.prefix(leaders)))
                    continue
                }
                for index in 0 ..< 2 {
                    let p = index == 0 ? first : engine.plan()
                    XCTAssertEqual(p.deferredPromptFinishes, Array(all.prefix(leaders)))
                    XCTAssertEqual(p.assignments.map(\.id), Array(all.dropFirst(leaders)))
                    XCTAssertTrue(p.assignments.allSatisfy { $0.numTokens == 2048 })
                    XCTAssertTrue(CBv2SchedSim.confirm(engine, plan: p).isEmpty)
                }
                let last = engine.plan()
                XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: last), all)
                XCTAssertEqual(ledger.totalReserved, 3 * 8192)
            }
        }
    }

    func testStaleUndoNeverRevivesSameIDSuccessor() throws {
        let ledger = CBv2SchedMockCapacity()
        let engine = scheduler(extended: true, capacity: ledger)
        let rows = try stagger(engine)
        _ = engine.plan()
        let second = engine.plan()
        XCTAssertEqual(second.deferredPromptFinishes, [rows[0].id, rows[1].id])
        let old = rows[0]
        engine.requestCancel(old.id)
        XCTAssertNotNil(engine.finish(id: old.id, reason: .cancelled))
        ledger.releaseAll(id: old.id)
        let next = try engine.enqueue(old.request)
        engine.rollback(second)
        XCTAssertNotEqual(old.arrivalSeq, next.arrivalSeq)
        XCTAssertEqual(next.promptFinishState, .fresh)
        XCTAssertEqual(next.numComputedTokens, 0)
        XCTAssertNil(ledger.reserved[next.id])
        XCTAssertEqual(rows[1].promptFinishState, .fresh)
        XCTAssertEqual(rows[2].numComputedTokens, 4096)
    }

    func testRemainderBoundariesAndFirstAllocationVeto() throws {
        let inputs = [1, 2, 2048, 2049, 2050, 4096, 4097]
        let expected: [Int?] = [nil, 1, 1, nil, 2, 2, nil]
        XCTAssertEqual(inputs.map { SchedulerV2.promptTailCells($0, extended: true) }, expected)
        XCTAssertNil(SchedulerV2.promptTailCells(2050, extended: false))
        let engine = scheduler(extended: true)
        let a = try enqueue(engine, 6144)
        _ = engine.plan()
        _ = try enqueue(engine, 6144)
        _ = engine.plan()
        _ = try enqueue(engine, 6144)
        let admission = engine.plan()
        XCTAssertTrue(admission.promptFinishUndo.isEmpty)
        XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: admission), [a.id])
    }

    func testNoSecondHoldWhenLagExceedsTwoPlans() throws {
        let engine = scheduler(extended: true)
        let a = try enqueue(engine, 10_240)
        for _ in 0 ..< 3 { _ = engine.plan() }
        _ = try enqueue(engine, 10_240)
        _ = try enqueue(engine, 10_240)
        _ = engine.plan()
        let p = engine.plan()
        XCTAssertTrue(p.promptFinishUndo.isEmpty)
        XCTAssertEqual(CBv2SchedSim.confirm(engine, plan: p), [a.id])
    }

    func testGraphEventsAreBoundToOneFullyCommittedVerify() throws {
        for distinct in [2, 3] {
            var dropped = CBv2MTPActivationWindow(width: 2)
            let packet = dropped
            packet.graphEvents.markPlane()
            packet.graphEvents.markEarly()
            // A copied middle row is excluded. A canceled request can
            // instead leave fewer than three distinct finalized rows.
            for _ in 0 ..< (distinct == 3 ? 2 : 3) {
                dropped.record(drafted: 1, accepted: 1)
            }
            XCTAssertNil(dropped.committedLine(distinctRows: distinct))
        }
        var clean = CBv2MTPActivationWindow(width: 2)
        let packet = clean
        packet.graphEvents.markPlane()
        let scope = CBv2ThreeRowPrefold.Scope(graphEvents: packet.graphEvents)
        CBv2ThreeRowPrefold.$scope.withValue(scope) {
            XCTAssertTrue(CBv2ThreeRowPrefold.active)
            CBv2ThreeRowPrefold.scope?.graphEvents?.markEarly()
        }
        XCTAssertFalse(CBv2ThreeRowPrefold.active)
        for _ in 0 ..< 3 { clean.record(drafted: 1, accepted: 1) }
        let lines = try XCTUnwrap(clean.committedLine(distinctRows: 3)).split(separator: "\n")
        XCTAssertEqual(lines.map { String($0.prefix { $0 != " " }) }, [
            "QWEN4_B3_PLANE_GRAPH_V1", "QWEN4_B3_EARLY_GRAPH_V1", "CBV2_MTP_B3_COMMIT_V1",
        ])
    }

    func testSingleHoldRequiresAllRealGridCells() throws {
        let ledger = CBv2SchedMockCapacity()
        let engine = scheduler(capacity: ledger)
        let a = try enqueue(engine)
        _ = engine.plan()
        let b = try enqueue(engine)
        let c = try enqueue(engine)
        let plan = engine.plan()
        XCTAssertEqual(plan.deferredPromptFinishes, [a.id])
        XCTAssertFalse(plan.beginsPromptPair || plan.endsPromptPair)
        let ids: Set<CBv2RequestID> = [b.id, c.id]
        let ranges = [b.id: 0 ..< 2048, c.id: 0 ..< 2048]
        func receipt(
            _ participants: Set<CBv2RequestID>, _ work: [CBv2RequestID: Range<Int>],
            _ ends: [Int?] = [2048, 2048], sampled: Bool = false
        ) -> String? {
            plan.promptFinishReceipt(
                plannedEnds: ends, participants: participants, computedRanges: work, sampled: sampled)
        }
        XCTAssertNil(receipt([], [:]))
        XCTAssertNil(receipt([b.id], [b.id: 0 ..< 2048]))
        XCTAssertNil(receipt([a.id, b.id], ranges))
        XCTAssertNil(receipt(ids, [b.id: 0 ..< 2048, c.id: 0 ..< 2047]))
        XCTAssertNil(receipt(ids, ranges, [nil, 2048]))
        XCTAssertNil(receipt(ids, ranges, [2048]))
        XCTAssertNil(receipt(ids, ranges, sampled: true))
        XCTAssertEqual(receipt(ids, ranges), "CBV2_B3_PREFILL_RETURN_V1 deferred=1 advanced=2\n")
        XCTAssertEqual(a.promptFinishState, .spent)
        for row in [b, c] {
            engine.requestCancel(row.id)
            XCTAssertNotNil(engine.finish(id: row.id, reason: .cancelled))
            ledger.releaseAll(id: row.id)
        }
        engine.restorePromptFinishState(plan)
        XCTAssertEqual(a.promptFinishState, .fresh)
        XCTAssertEqual(a.numComputedTokens, 2048)
        XCTAssertEqual(ledger.totalReserved, 2048)
        XCTAssertEqual(engine.plan().assignments.map(\.id), [a.id])
    }

    func testNoLaunchRestoresOnlyPostponedRows() throws {
        let ledger = CBv2SchedMockCapacity()
        let engine = scheduler(extended: true, capacity: ledger)
        let rows = try stagger(engine)
        let first = engine.plan()
        XCTAssertTrue(first.beginsPromptPair)
        let prior = rows.map(\.promptFinishState)
        let second = engine.plan()
        XCTAssertTrue(second.endsPromptPair)
        engine.requestCancel(rows[2].id)
        XCTAssertNotNil(engine.finish(id: rows[2].id, reason: .cancelled))
        ledger.releaseAll(id: rows[2].id)
        engine.restorePromptFinishState(second)
        XCTAssertEqual(rows[0].promptFinishState, prior[0])
        XCTAssertEqual(rows[1].promptFinishState, .fresh)
        XCTAssertEqual(ledger.totalReserved, 12_288)
        let p = engine.plan()
        XCTAssertTrue(p.promptFinishUndo.isEmpty)
        XCTAssertEqual(p.assignments.map(\.id), [rows[0].id, rows[1].id])
    }

    func testRunningReservationRefusalKeepsOriginalPreemption() throws {
        let ledger = CBv2SchedMockCapacity(tokenLimit: 18_431)
        let engine = scheduler(extended: true, capacity: ledger)
        let rows = try stagger(engine)
        let plan = engine.plan()
        XCTAssertTrue(plan.promptFinishUndo.isEmpty)
        XCTAssertEqual(plan.preemptions, [rows[2].id])
        XCTAssertEqual(plan.assignments.map(\.id), [rows[0].id, rows[1].id])
        XCTAssertEqual(ledger.totalReserved, 14_336)
        engine.rollback(plan)
        XCTAssertEqual(rows.map(\.numComputedTokens), [6144, 4096, 0])
        XCTAssertEqual(ledger.totalReserved, 10_240)
        XCTAssertEqual(rows[2].preemptionCount, 1)
        XCTAssertTrue(rows.allSatisfy { $0.promptFinishState == .fresh })
    }

    func testSingleHoldScratchFallbackWithNewAndResidentMover() throws {
        for extended in [false, true] {
            for length in [4096, 6144] {
                for full in [false, true] {
                    let ledger = CBv2SchedMockCapacity()
                    let engine = scheduler(extended: extended, capacity: ledger)
                    engine.reserveFullSequenceTokens = full
                    let a = try enqueue(engine, length)
                    let b = try enqueue(engine, length)
                    _ = engine.plan()
                    let c = try enqueue(engine, length)
                    if length == 6144 { _ = engine.plan() }
                    let held = engine.plan()
                    XCTAssertEqual(held.assignments.map(\.id), [c.id])
                    XCTAssertEqual(held.deferredPromptFinishes, [a.id, b.id])
                    XCTAssertFalse(held.beginsPromptPair || held.endsPromptPair)
                    engine.rollback(held)
                    XCTAssertEqual(c.numComputedTokens, length - 4096)
                    let afterRefund = ledger.reserved
                    XCTAssertFalse(engine.retryPromptGroupAfterScratchRefusal(held, mover: a))
                    XCTAssertTrue(engine.retryPromptGroupAfterScratchRefusal(held, mover: c))
                    XCTAssertFalse(engine.retryPromptGroupAfterScratchRefusal(held, mover: c))
                    XCTAssertEqual(afterRefund, ledger.reserved)
                    let retry = engine.plan()
                    XCTAssertTrue(retry.promptFinishUndo.isEmpty)
                    XCTAssertEqual(retry.assignments.map(\.id), [a.id, b.id, c.id])
                    XCTAssertEqual(retry.assignments.map(\.numTokens), [2048, 2048, 2048])
                    engine.rollback(retry)
                    XCTAssertEqual(afterRefund, ledger.reserved)
                    XCTAssertTrue(engine.plan().promptFinishUndo.isEmpty)
                }
            }
        }
    }

    func testSoleMoverScratchFallbackCannotLoop() throws {
        for firstHold in [true, false] {
            let ledger = CBv2SchedMockCapacity()
            let engine = scheduler(extended: true, capacity: ledger)
            let rows: [CBv2ScheduledRequest]
            if firstHold {
                let a = try enqueue(engine, 8192)
                let b = try enqueue(engine, 8192)
                _ = engine.plan()
                _ = engine.plan()
                let c = try enqueue(engine, 8192)
                _ = engine.plan()
                rows = [a, b, c]
            } else {
                rows = try stagger(engine)
                _ = engine.plan()
            }
            let prior = rows.map(\.promptFinishState)
            let held = engine.plan()
            XCTAssertEqual(held.assignments.map(\.id), [rows[2].id])
            XCTAssertEqual(held.beginsPromptPair, firstHold)
            XCTAssertEqual(held.endsPromptPair, !firstHold)
            engine.rollback(held)
            XCTAssertEqual(rows.map(\.promptFinishState), prior)
            XCTAssertTrue(engine.retryPromptGroupAfterScratchRefusal(held, mover: rows[2]))
            XCTAssertFalse(engine.retryPromptGroupAfterScratchRefusal(held, mover: rows[2]))
            let retry = engine.plan()
            XCTAssertEqual(retry.assignments.map(\.id), rows.map(\.id))
            XCTAssertTrue(retry.promptFinishUndo.isEmpty)
            engine.rollback(retry)
            XCTAssertTrue(engine.plan().promptFinishUndo.isEmpty)
        }
    }
}
