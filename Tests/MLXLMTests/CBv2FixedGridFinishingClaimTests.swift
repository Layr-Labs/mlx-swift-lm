// Copyright © 2026 Eigen Labs.
//
// The finishing lane's counterpart under a fixed prefill chunk grid
// (`CBv2SchedulerConfig.finishingPromptsClaimUnderFixedGrid`, Qwen4-35B-A3B's
// company-invariant grid): a waiting one-cell text prompt behind a full
// complement of partial prefills claims the next step's cell, finishes its
// prompt there, and the mid-prefill row's next cell waits one step. Off by
// default. Pure scheduler bookkeeping: no MLX arrays and no engine thread.

import Foundation
import XCTest

@testable import MLXLMCommon

final class CBv2FixedGridFinishingClaimTests: XCTestCase {

    private static let grid = 256

    /// Qwen4-35B-A3B's production shape by default: the step budget equals the
    /// grid (2,048 / 2,048 there; 256 / 256 here), and the company-invariant
    /// grid disarms the solo stripe (EngineV2).
    private func scheduler(
        claim: Bool, partialPrefills: Int? = 1, chunk: Int = grid, budget: Int = grid,
        companyInvariant: Bool = true, slots: Int = 6, spacing: Int = 0,
        capacity: CBv2StepCapacity? = nil
    ) -> SchedulerV2 {
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: slots, maxBatchedTokensPerStep: budget,
            prefillChunkSize: chunk, maxConcurrentPartialPrefills: partialPrefills, maxWaiting: 16)
        config.finishingPromptsPassPartialCap = true
        config.finishingPromptsClaimUnderFixedGrid = claim
        config.decodeStepsBetweenPrefillChunks = spacing
        let scheduler = SchedulerV2(config: config, capacity: capacity)
        // As the engine installs it for a company-invariant model (EngineV2).
        scheduler.fixedPrefillChunkGrid = Self.grid
        scheduler.disarmsSoloStripe = companyInvariant
        return scheduler
    }

    /// A short prompt driven to decode-ready.
    private func decodingRow(_ scheduler: SchedulerV2, token: Int) throws -> CBv2Request {
        let request = CBv2SchedFixtures.request(
            prompt: Array(repeating: token, count: 10), maxTokens: 200)
        try scheduler.enqueue(request)
        CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
        XCTAssertEqual(scheduler.record(for: request.id)?.isDecodeReady, true)
        return request
    }

    @discardableResult
    private func enqueue(_ scheduler: SchedulerV2, length: Int, token: Int = 7) throws
        -> CBv2Request
    {
        let request = CBv2SchedFixtures.request(
            prompt: Array(repeating: token, count: length), maxTokens: 8)
        try scheduler.enqueue(request)
        return request
    }

    private func tokens(_ plan: CBv2StepPlan, _ id: CBv2RequestID) -> Int {
        plan.assignments.first { $0.id == id }?.numTokens ?? 0
    }

    private func promptDone(_ scheduler: SchedulerV2, _ id: CBv2RequestID) -> Bool {
        guard let rec = scheduler.record(for: id) else { return true }
        return rec.numComputedTokens >= rec.request.promptTokens.count
    }

    /// Steps until both prompts are computed: each step's tokens for `long` and
    /// `short`, and the step's total.
    private func run(
        _ scheduler: SchedulerV2, long: CBv2RequestID, short: CBv2RequestID, limit: Int = 20
    ) -> [(long: Int, short: Int, total: Int)] {
        var steps = [(long: Int, short: Int, total: Int)]()
        for _ in 0 ..< limit where !(promptDone(scheduler, long) && promptDone(scheduler, short)) {
            let plan = scheduler.plan()
            steps.append(
                (
                    tokens(plan, long), tokens(plan, short),
                    plan.assignments.reduce(0) { $0 + $1.numTokens }
                ))
            CBv2SchedSim.confirm(scheduler, plan: plan)
        }
        return steps
    }

    /// A long prompt mid-prefill, then a short one arrives.
    private func longThenShort(
        _ scheduler: SchedulerV2, longLength: Int = 1_000, shortLength: Int = 100
    ) throws -> (long: CBv2Request, short: CBv2Request) {
        let long = try enqueue(scheduler, length: longLength, token: 5)
        let first = scheduler.plan()
        XCTAssertEqual(tokens(first, long.id), Self.grid, "the long prompt's first cell")
        CBv2SchedSim.confirm(scheduler, plan: first)
        let short = try enqueue(scheduler, length: shortLength, token: 9)
        return (long, short)
    }

    func testDemandHintsPreserveColdGridAndForecastBesideDecoder() throws {
        for grid in [2_048, 4_096] {
            for claim in [false, true] {
                var config = CBv2SchedulerConfig(
                    maxConcurrentRequests: 4, maxBatchedTokensPerStep: grid,
                    prefillChunkSize: grid, maxConcurrentPartialPrefills: 1, enablePrefixCache: true
                )
                config.finishingPromptsClaimUnderFixedGrid = claim
                config.demandedLatestCheckpointMinimumTokens = 1_024
                let s = SchedulerV2(config: config)
                s.fixedPrefillChunkGrid = grid
                s.disarmsSoloStripe = true
                s.projectsCheckpointGrid = true
                _ = try decodingRow(s, token: 1)
                let row = CBv2Request(
                    id: .init(99_999), promptTokens: Array(repeating: 7, count: grid + 1_500),
                    maxTokens: 1, cacheSalt: "tenant")
                try s.enqueue(row)
                for (step, count) in [grid, 1_500].enumerated() {
                    guard case .bounded(let work, _) = s.firstTokenWorkProjection(for: row.id)
                    else { return XCTFail("expected a bounded grid forecast") }
                    XCTAssertEqual(work.scheduledSteps, 2 - step)
                    let plan = s.plan()
                    XCTAssertEqual(tokens(plan, row.id), count)
                    CBv2SchedSim.confirm(s, plan: plan)
                }
            }
        }
    }

    func testForecastChargesTheHeadAndDisplacedPromptWithoutSpendingTheClaim() throws {
        let s = scheduler(claim: true)
        let (long, short) = try longThenShort(s)
        guard case .bounded(let head, _) = s.firstTokenWorkProjection(for: short.id),
            case .bounded(let displaced, _) = s.firstTokenWorkProjection(for: long.id)
        else { return XCTFail("Expected finite fixed-grid projections") }
        // Admission includes the long row's unvisited suffix even if the
        // short row claims the next step in the actual schedule.
        XCTAssertEqual(head.scheduledSteps, 4)
        XCTAssertEqual(head.prefillTokens, 1_000 - 256 + 100)
        XCTAssertEqual(displaced.scheduledSteps, 4)
        XCTAssertEqual(displaced.prefillTokens, 1_000 - 256 + 100)
        XCTAssertNil(s.fixedGridFinishingClaimID)
        CBv2SchedSim.confirm(s, plan: s.plan())
        XCTAssertEqual(s.fixedGridFinishingClaimID, short.id)
        guard case .bounded(let armed, _) = s.firstTokenWorkProjection(for: short.id) else {
            return XCTFail("Expected the armed claim to fit")
        }
        XCTAssertEqual(armed.scheduledSteps, 3)
        XCTAssertEqual(armed.prefillTokens, 1_000 - 512 + 100)
        XCTAssertEqual(s.fixedGridFinishingClaimID, short.id)
        XCTAssertTrue(s.finishingClaimsPassed.isEmpty)
        let steps = run(s, long: long.id, short: short.id)
        XCTAssertEqual(steps.first?.short, 100)
        XCTAssertEqual(steps.count + 1, displaced.scheduledSteps)
    }

    func testForecastHonorsBothSpentPasses() throws {
        let s = scheduler(claim: true)
        let (long, _) = try longThenShort(s, longLength: 6 * Self.grid, shortLength: 200)
        try enqueue(s, length: 200)
        let third = try enqueue(s, length: 200)
        guard case .bounded(let initial, _) = s.firstTokenWorkProjection(for: third.id) else {
            return XCTFail("Expected a finite projection through both claims")
        }
        for _ in 0 ..< 4 { CBv2SchedSim.confirm(s, plan: s.plan()) }
        XCTAssertEqual(s.finishingClaimsPassed[long.id], 2)
        guard case .bounded(let remaining, _) = s.firstTokenWorkProjection(for: third.id) else {
            return XCTFail("Expected the third waiter to stay behind the long prompt")
        }
        let steps = run(s, long: long.id, short: third.id)
        XCTAssertEqual(steps.map(\.short), [0, 0, 0, 200])
        XCTAssertEqual(remaining.scheduledSteps, steps.count)
        XCTAssertEqual(initial.scheduledSteps, steps.count + 4)
    }

    func testForecastRefusesWhenThePromptTailSpendsTheDecoderReserve() throws {
        let s = scheduler(claim: true)
        let (long, decoder) = try longThenShort(s, longLength: 770)
        CBv2SchedSim.confirm(s, plan: s.plan())
        CBv2SchedSim.confirm(s, plan: s.plan())
        XCTAssertEqual(s.record(for: decoder.id)?.isDecodeReady, true)
        let head = try enqueue(s, length: 254)
        CBv2SchedSim.confirm(s, plan: s.plan())
        XCTAssertEqual(s.fixedGridFinishingClaimID, head.id)
        XCTAssertEqual(s.record(for: long.id)?.numComputedTokens, 768)
        XCTAssertEqual(
            s.firstTokenWorkProjection(for: head.id),
            .unbounded(reason: .invalidProjectionAssignment))
        let plan = s.plan()
        XCTAssertEqual(tokens(plan, head.id), 254)
        XCTAssertEqual(tokens(plan, long.id), 2)
        XCTAssertEqual(tokens(plan, decoder.id), 0)
    }

    func testOptionalSuccessorCannotPayMandatorySpacing() throws {
        let s = scheduler(claim: true, slots: 2, spacing: 2)
        let decoder = try decodingRow(s, token: 3)
        let terminal = CBv2SchedFixtures.request(prompt: [4, 5], maxTokens: 1)
        try s.enqueue(terminal)
        let head = try enqueue(s, length: 12)
        let launched = s.plan()
        XCTAssertEqual(tokens(launched, decoder.id), 1)
        XCTAssertEqual(tokens(launched, terminal.id), 2)
        XCTAssertEqual(s.decodeOnlyStepsOwed, 2)
        XCTAssertEqual(
            s.firstTokenWorkProjection(for: head.id, inFlightAssignments: launched.assignments),
            .unbounded(reason: .chainedStepUnprojectable))
        guard
            case .bounded(let work, _) = s.firstTokenWorkProjection(
                for: head.id, inFlightAssignments: launched.assignments,
                inFlightAllowsChainedSuccessor: false)
        else { return XCTFail("A known skipped successor leaves both holds to charge") }
        XCTAssertEqual(work.scheduledSteps, 4)
        XCTAssertEqual(work.decodeTokens, 4)
        XCTAssertEqual(work.prefillTokens, 14)
        XCTAssertEqual(s.decodeOnlyStepsOwed, 2)
    }

    func testOffByDefaultAndTheGridContractIsUnchanged() {
        XCTAssertFalse(CBv2SchedulerConfig().finishingPromptsClaimUnderFixedGrid)
        XCTAssertFalse(CBv2SchedulerConfig.finishingPromptLaneOnGrid(environment: [:]))
        for on in ["1", " TRUE ", "yes", "on"] {
            XCTAssertTrue(
                CBv2SchedulerConfig.finishingPromptLaneOnGrid(
                    environment: ["DARKBLOOM_CBV2_FINISHING_PROMPT_LANE_ON_GRID": on]), on)
        }
        for off in ["", "0", "off", "false", "2"] {
            XCTAssertFalse(
                CBv2SchedulerConfig.finishingPromptLaneOnGrid(
                    environment: ["DARKBLOOM_CBV2_FINISHING_PROMPT_LANE_ON_GRID": off]), off)
        }
        // The non-grid finishing lane stays off under the fixed grid either way.
        XCTAssertFalse(scheduler(claim: true).finishingPromptsMayPassPartialCap)
        XCTAssertFalse(scheduler(claim: false).finishingPromptsMayPassPartialCap)
    }

    /// Off: the short prompt waits for the long prompt's whole remainder.
    /// RED for the claim: with it on, the short prompt still waited.
    func testOffTheShortPromptWaitsForTheWholeLongPrefill() throws {
        let s = scheduler(claim: false)
        let (long, short) = try longThenShort(s)
        let steps = run(s, long: long.id, short: short.id)
        XCTAssertEqual(
            steps.map(\.long).filter { $0 > 1 }, [256, 256, 232], "the long prompt's cells")
        let lastLongCell = try XCTUnwrap(steps.lastIndex { $0.long > 1 })
        let firstShort = try XCTUnwrap(steps.firstIndex { $0.short > 0 })
        XCTAssertGreaterThan(firstShort, lastLongCell, "\(steps)")
        XCTAssertEqual(steps[firstShort].short, 100)
        XCTAssertNil(s.fixedGridFinishingClaimID)
    }

    func testOnTheShortPromptClaimsTheNextCellAndFinishes() throws {
        let s = scheduler(claim: true)
        let (long, short) = try longThenShort(s)
        let steps = run(s, long: long.id, short: short.id)
        // Step 0 arms the claim (the long prompt holds the cell); step 1 runs
        // the short prompt whole; the long prompt resumes on its grid.
        XCTAssertGreaterThanOrEqual(steps.count, 2, "\(steps)")
        XCTAssertEqual(steps[0].long, Self.grid)
        XCTAssertEqual(steps[0].short, 0)
        XCTAssertEqual(steps[1].short, 100, "the whole short prompt in the claim step")
        XCTAssertEqual(steps[1].long, 0, "the long prompt's next cell waits one step")
        XCTAssertEqual(
            steps.map(\.long).filter { $0 > 1 }, [256, 256, 232], "cuts stay on the grid")
        XCTAssertTrue(
            steps.allSatisfy { $0.total <= Self.grid }, "never past the step budget: \(steps)")
        XCTAssertNil(s.fixedGridFinishingClaimID)
    }

    /// Tokens: with the claim on, every prompt keeps exactly the cuts it has
    /// with the claim off (the short prompt one whole cell, the long prompt
    /// its grid cells), so under the company-invariant grid each cell's
    /// arithmetic, and so each prompt's tokens, is designed to be unchanged.
    func testTheClaimLeavesEveryPromptsCutsAsWithoutIt() throws {
        func cuts(claim: Bool) throws -> (long: [Int], short: [Int]) {
            let s = scheduler(claim: claim)
            let (long, short) = try longThenShort(s)
            let steps = run(s, long: long.id, short: short.id)
            return (
                [Self.grid] + steps.map(\.long).filter { $0 > 1 },
                steps.map(\.short).filter { $0 > 1 }
            )
        }
        let off = try cuts(claim: false)
        let on = try cuts(claim: true)
        XCTAssertEqual(off.long, [256, 256, 256, 232])
        XCTAssertEqual(off.short, [100])
        XCTAssertEqual(on.long, off.long, "the long prompt's cells")
        XCTAssertEqual(on.short, off.short, "the short prompt's one cell")
        // And the short prompt's cut is the one it has alone.
        let alone = scheduler(claim: true)
        let solo = try enqueue(alone, length: 100, token: 9)
        XCTAssertEqual(tokens(alone.plan(), solo.id), 100)
    }

    /// Off the company-invariant grid (a partition-dependent model's fixed
    /// grid, `disarmsSoloStripe` false) no claim is ever armed.
    func testTheClaimNeedsTheCompanyInvariantGrid() throws {
        let s = scheduler(claim: true, companyInvariant: false)
        let (long, short) = try longThenShort(s)
        let steps = run(s, long: long.id, short: short.id)
        let lastLongCell = try XCTUnwrap(steps.lastIndex { $0.long > 1 })
        let firstShort = try XCTUnwrap(steps.firstIndex { $0.short > 0 })
        XCTAssertGreaterThan(firstShort, lastLongCell, "\(steps)")
        XCTAssertNil(s.fixedGridFinishingClaimID)
    }

    /// The claimed row records the chunk size it records alone
    /// (`plannedPrefillChunkSize` feeds its recurrent checkpoint metadata),
    /// also when the plain chunk is above the grid.
    func testTheClaimedRowRecordsItsAloneChunkSize() throws {
        let alone = scheduler(claim: true, chunk: 2 * Self.grid)
        let solo = try enqueue(alone, length: 100, token: 9)
        CBv2SchedSim.confirm(alone, plan: alone.plan())
        let aloneSize = try XCTUnwrap(alone.record(for: solo.id)?.plannedPrefillChunkSize)
        XCTAssertEqual(aloneSize, 2 * Self.grid)

        let s = scheduler(claim: true, chunk: 2 * Self.grid)
        let (long, short) = try longThenShort(s)
        var claimed: Int?
        for _ in 0 ..< 6 where claimed == nil {
            let plan = s.plan()
            if tokens(plan, short.id) == 100 {
                claimed = s.record(for: short.id)?.plannedPrefillChunkSize
            }
            CBv2SchedSim.confirm(s, plan: plan)
        }
        XCTAssertEqual(try XCTUnwrap(claimed, "the short prompt never claimed"), aloneSize)
        _ = long
    }

    /// Decode rows keep their tokens in a claim step: the claim is admitted
    /// only beside one token per live decode row. Here the step budget holds
    /// a cell beside three decode rows (grid + 3), so the long prompt's cell
    /// fills the partial cap every prompt step and the short prompt can only
    /// get in by the claim. (At Qwen4's production shape, budget = grid, a
    /// long cell behind decode rows does not fit and its deferred steps admit
    /// the short prompt the ordinary way.)
    func testDecodeRowsKeepTheirTokensInAClaimStep() throws {
        let s = scheduler(claim: true, budget: Self.grid + 3)
        let decoders = try (0 ..< 3).map { try decodingRow(s, token: 20 + $0) }
        let long = try enqueue(s, length: 1_000, token: 5)
        let first = s.plan()
        XCTAssertEqual(
            tokens(first, long.id), Self.grid, "the long prompt's first cell beside the decode rows"
        )
        XCTAssertTrue(decoders.allSatisfy { tokens(first, $0.id) == 1 })
        CBv2SchedSim.confirm(s, plan: first)
        let short = try enqueue(s, length: 100, token: 9)
        var armed = false
        var claimStep: (decodes: [Int], long: Int)?
        for _ in 0 ..< 10 where claimStep == nil {
            let plan = s.plan()
            if s.fixedGridFinishingClaimID == short.id { armed = true }
            if tokens(plan, short.id) == 100 {
                claimStep = (decoders.map { tokens(plan, $0.id) }, tokens(plan, long.id))
            }
            CBv2SchedSim.confirm(s, plan: plan)
        }
        let step = try XCTUnwrap(claimStep, "the short prompt never ran")
        XCTAssertTrue(armed, "it ran by the claim")
        XCTAssertEqual(step.long, 0, "the long prompt's cell waits one step")
        XCTAssertFalse(promptDone(s, long.id), "before the long prompt finished")
        XCTAssertEqual(step.decodes, [1, 1, 1], "every decode row keeps its token")
    }

    func testAPromptSpanningTwoCellsNeverClaims() throws {
        let s = scheduler(claim: true)
        let (long, short) = try longThenShort(s, shortLength: Self.grid + 1)
        let steps = run(s, long: long.id, short: short.id)
        XCTAssertEqual(
            steps.prefix(3).map(\.short), [0, 0, 0],
            "waits for the long prompt, as with the claim off")
        XCTAssertEqual(steps.prefix(3).map(\.long), [256, 256, 232])
    }

    func testAYoungerShortPromptDoesNotJumpALongHeadWaiter() throws {
        let s = scheduler(claim: true)
        let long = try enqueue(s, length: 1_000, token: 5)
        CBv2SchedSim.confirm(s, plan: s.plan())
        let second = try enqueue(s, length: 600, token: 6)
        let short = try enqueue(s, length: 100, token: 9)
        let plan = s.plan()
        XCTAssertEqual(tokens(plan, long.id), Self.grid)
        XCTAssertNil(s.fixedGridFinishingClaimID, "FCFS: only the head waiter may claim")
        CBv2SchedSim.confirm(s, plan: plan)
        XCTAssertEqual(tokens(s.plan(), short.id), 0)
        _ = second
    }

    /// Each mid-prefill row is passed by at most two claims, so its extra wait
    /// is bounded; claim steps never follow each other.
    func testAMidPrefillRowIsPassedByAtMostTwoClaims() throws {
        let s = scheduler(claim: true)
        let long = try enqueue(s, length: 2_000, token: 5)
        CBv2SchedSim.confirm(s, plan: s.plan())
        var shorts = [CBv2Request]()
        var longCuts = [Int]()
        var shortStarts = [Int]()
        for step in 0 ..< 14 where !promptDone(s, long.id) {
            if step < 4 { shorts.append(try enqueue(s, length: 50, token: 10 + step)) }
            let plan = s.plan()
            longCuts.append(tokens(plan, long.id))
            for short in shorts where tokens(plan, short.id) == 50 { shortStarts.append(step) }
            CBv2SchedSim.confirm(s, plan: plan)
        }
        XCTAssertEqual(shortStarts.count >= 2, true, "\(shortStarts)")
        XCTAssertEqual(longCuts.filter { $0 == 0 }.count, 2, "two claims passed it: \(longCuts)")
        XCTAssertFalse(
            zip(longCuts, longCuts.dropFirst()).contains { $0 == 0 && $1 == 0 },
            "no two claim steps in a row")
    }

    func testOnlyAWholeRemainderInOneCellClaims() throws {
        let s = scheduler(claim: true)
        let long = try enqueue(s, length: 1_000, token: 5)
        CBv2SchedSim.confirm(s, plan: s.plan())
        let short = try enqueue(s, length: 100, token: 9)
        let rec = try XCTUnwrap(s.record(for: short.id))
        XCTAssertTrue(SchedulerV2.claimsWholeCell(rec, grid: Self.grid))
        XCTAssertFalse(SchedulerV2.claimsWholeCell(rec, grid: 64), "two cells of 64")
        _ = long
    }

    // MARK: - Live MTP decode rows (T2-B3-2)

    /// A claim step beside a live MTP decode row is priced by the per-row
    /// 1+min(upper bound, depth ceiling) width instead of refusing every
    /// deadline-admitted request while any decode row is live.
    func testClaimProjectionStaysBoundedWithSpeculationPlanner() throws {
        let s = scheduler(claim: true, budget: Self.grid + 3)
        _ = try decodingRow(s, token: 3)
        let long = try enqueue(s, length: 1_000, token: 5)
        let first = s.plan()
        XCTAssertEqual(tokens(first, long.id), Self.grid)
        CBv2SchedSim.confirm(s, plan: first)
        s.speculationPlanner = { _ in 3 }
        s.speculationDraftTokenUpperBound = 3
        s.speculationDepthCeiling = { _ in 3 }
        let short = try enqueue(s, length: 100, token: 9)
        let projection = s.firstTokenWorkProjection(
            for: short.id, mirrorsSpeculationDepth: true)
        guard case .bounded(let work, _) = projection else {
            return XCTFail("Expected a bounded claim projection, got \(projection)")
        }
        XCTAssertGreaterThanOrEqual(work.scheduledSteps, 2)
        XCTAssertEqual(work.prefillTokens, Self.grid + 100)
        XCTAssertEqual(
            work.decodeTokens, 8,
            "the live decode row is charged its 1+3 width on both projected steps")
    }

    // MARK: - Warm prefix-reuse rows (T2-B3-3)

    /// A prefix-reuse row whose whole remainder survives its plan clamp claims
    /// one cell like a cold text prompt.
    private func warmRecord(
        _ s: SchedulerV2, promptLength: Int, matched: Int, maxTokens: Int = 8,
        maximumSequenceLength: Int? = nil, nominalBytesPerToken: Int? = nil
    ) throws -> (CBv2Request, CBv2PrefixReusePlan) {
        let request = CBv2SchedFixtures.request(
            prompt: Array(repeating: 4, count: promptLength), maxTokens: maxTokens)
        try s.enqueue(request)
        let capability = CBv2PrefixReuseCapability.derive(
            layerKinds: CBv2SchedFixtures.tinyLayerKinds(), backend: .contiguousUnquantized)
        let plan = try XCTUnwrap(
            capability.plan(
                matchedBoundary: matched,
                maximumSequenceLength: maximumSequenceLength,
                nominalFullKVBytesPerToken: nominalBytesPerToken))
        let record = try XCTUnwrap(s.record(for: request.id))
        record.prefixReusePlan = plan
        record.numComputedTokens = plan.replayStart
        return (request, plan)
    }

    func testWarmPrefixReuseTargetProjectsBounded() throws {
        let s = scheduler(claim: true)
        let long = try enqueue(s, length: 1_000, token: 5)
        CBv2SchedSim.confirm(s, plan: s.plan())
        let (target, plan) = try warmRecord(s, promptLength: 1_000, matched: 768)
        XCTAssertEqual(plan.replayStart, 768, "the complete-checkpoint resume cursor")
        let projection = s.firstTokenWorkProjection(for: target.id)
        guard case .bounded(let work, _) = projection else {
            return XCTFail("Expected a bounded warm-prefix projection, got \(projection)")
        }
        XCTAssertEqual(work.prefillTokens, 232 + Self.grid)
        // The long prompt's remaining cells then the claimed warm remainder.
        let second = s.plan()
        XCTAssertEqual(tokens(second, long.id), Self.grid)
        CBv2SchedSim.confirm(s, plan: second)
        XCTAssertEqual(s.fixedGridFinishingClaimID, target.id)
        let claimPlan = s.plan()
        XCTAssertEqual(tokens(claimPlan, target.id), 232, "the warm remainder claims its cell")
        XCTAssertEqual(tokens(claimPlan, long.id), 0, "the long prompt's cell waits one step")
        CBv2SchedSim.confirm(s, plan: claimPlan)
        XCTAssertTrue(promptDone(s, target.id))
    }

    func testPrefixReusingClaimNeedsAWholeClampedRemainder() throws {
        let s = scheduler(claim: true)
        let (target, plan) = try warmRecord(s, promptLength: 1_000, matched: 768)
        let rec = try XCTUnwrap(s.record(for: target.id))
        XCTAssertTrue(SchedulerV2.claimsWholeCell(rec, grid: Self.grid))
        var forced = plan
        forced.recurrentChunkSize = 232
        forced.recurrentPromptLength = 1_000
        rec.prefixReusePlan = forced
        XCTAssertTrue(
            SchedulerV2.claimsWholeCell(rec, grid: Self.grid),
            "a recurrent stride equal to the remainder keeps the cell whole")
        forced.recurrentChunkSize = 200
        rec.prefixReusePlan = forced
        XCTAssertFalse(
            SchedulerV2.claimsWholeCell(rec, grid: Self.grid),
            "a recurrent stride shorter than the remainder truncates it")
    }

    func testClaimedReuseRowRecordsItsAloneReuseChunkSize() throws {
        let s = scheduler(claim: true)
        let long = try enqueue(s, length: 1_000, token: 5)
        CBv2SchedSim.confirm(s, plan: s.plan())
        let (warm, plan) = try warmRecord(s, promptLength: 1_000, matched: 768)
        var forced = plan
        forced.recurrentChunkSize = 232
        forced.recurrentPromptLength = 1_000
        let rec = try XCTUnwrap(s.record(for: warm.id))
        rec.prefixReusePlan = forced
        var claimed: Int?
        for _ in 0 ..< 4 where claimed == nil {
            let p = s.plan()
            if tokens(p, warm.id) == 232 {
                claimed = s.record(for: warm.id)?.plannedPrefillChunkSize
            }
            CBv2SchedSim.confirm(s, plan: p)
        }
        XCTAssertEqual(try XCTUnwrap(claimed, "the warm row never claimed"), 232)
        _ = long
    }

    func testPrefixReusingClaimReservesReuseBytes() throws {
        let capacity = FixedGridClaimRecordingCapacity()
        let s = scheduler(claim: true, capacity: capacity)
        let long = try enqueue(s, length: 1_000, token: 5)
        CBv2SchedSim.confirm(s, plan: s.plan())
        let (warm, plan) = try warmRecord(
            s, promptLength: 1_000, matched: 768, maximumSequenceLength: 768,
            nominalBytesPerToken: 0)
        let rec = try XCTUnwrap(s.record(for: warm.id))
        let expectedTokens = rec.capacityTokensForChunk(start: 768, count: 232)
        let expectedBytes = plan.capacityBytesForChunk(start: 768, count: 232)
        XCTAssertGreaterThan(expectedBytes, 0, "the fixture plan charges native KV bytes")
        var claimed = false
        for _ in 0 ..< 4 where !claimed {
            let p = s.plan()
            claimed = tokens(p, warm.id) == 232
            CBv2SchedSim.confirm(s, plan: p)
        }
        XCTAssertTrue(claimed)
        XCTAssertTrue(
            capacity.reserves.contains { $0.tokens == expectedTokens && $0.bytes == expectedBytes },
            "got \(capacity.reserves)")
        _ = long
    }
}

private final class FixedGridClaimRecordingCapacity: CBv2StepCapacity {
    private(set) var reserves: [(tokens: Int, bytes: Int)] = []

    func reserve(id: CBv2RequestID, additionalTokens: Int) throws {
        reserves.append((additionalTokens, 0))
    }

    func reserve(id: CBv2RequestID, additionalTokens: Int, additionalBytes: Int) throws {
        reserves.append((additionalTokens, additionalBytes))
    }

    func unreserve(id: CBv2RequestID, tokens: Int) {}

    func releaseAll(id: CBv2RequestID) {}

    func hasHeadroom(additionalTokens: Int) -> Bool { true }
}
