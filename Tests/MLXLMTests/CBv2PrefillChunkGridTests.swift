// Copyright © 2026 Eigen Labs.
//
// The model-scoped prefill grid (`SchedulerV2.prefillChunkAlignment`, from
// `CBv2ModelCapabilities.prefillChunkAlignment`): a gridded prompt is cut only
// at multiples of the alignment and at its end, each cell runs whole or waits
// for its first claim, and decode rows go first. Default off. Pure scheduler
// bookkeeping: no MLX arrays and no engine thread, except the default check.

import Foundation
import XCTest

@testable import MLXLMCommon

final class CBv2PrefillChunkGridTests: XCTestCase {

    // MARK: Fixtures

    private func scheduler(
        alignment: Int?, budget: Int = 2048, chunk: Int = 256, stripe: Int? = nil,
        partialPrefills: Int? = nil, mixedCap: Int? = nil
    ) -> SchedulerV2 {
        let scheduler = SchedulerV2(
            config: .init(
                maxConcurrentRequests: 6, maxBatchedTokensPerStep: budget,
                prefillChunkSize: chunk, soloPrefillStripeTokens: stripe,
                maxConcurrentPartialPrefills: partialPrefills, mixedStepPrefillTokenCap: mixedCap,
                maxWaiting: 16))
        scheduler.prefillChunkAlignment = alignment
        return scheduler
    }

    @discardableResult
    private func enqueue(
        _ scheduler: SchedulerV2, length: Int, maxTokens: Int = 8, token: Int = 7
    ) throws -> CBv2Request {
        let request = CBv2SchedFixtures.request(
            prompt: Array(repeating: token, count: length), maxTokens: maxTokens)
        try scheduler.enqueue(request)
        return request
    }

    /// A short prompt driven to decode-ready.
    private func decodingRow(_ scheduler: SchedulerV2, maxTokens: Int = 200) throws -> CBv2Request {
        let request = try enqueue(scheduler, length: 10, maxTokens: maxTokens, token: 3)
        CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
        XCTAssertEqual(scheduler.record(for: request.id)?.isDecodeReady, true)
        return request
    }

    private func tokens(_ plan: CBv2StepPlan, _ id: CBv2RequestID) -> Int {
        plan.assignments.first { $0.id == id }?.numTokens ?? 0
    }

    /// Each plan's tokens for `id` until its prompt is computed.
    private func cuts(
        _ scheduler: SchedulerV2, _ id: CBv2RequestID, limit: Int = 40
    ) -> [Int] {
        var cuts = [Int]()
        for _ in 0 ..< limit {
            guard let rec = scheduler.record(for: id),
                rec.numComputedTokens < rec.request.promptTokens.count
            else { break }
            let plan = scheduler.plan()
            cuts.append(tokens(plan, id))
            CBv2SchedSim.confirm(scheduler, plan: plan)
        }
        return cuts
    }

    // MARK: Default off

    func testDefaultOffKeepsOrdinaryCuts() async throws {
        XCTAssertNil(CBv2ModelCapabilities().prefillChunkAlignment)
        XCTAssertNil(CBv2ModelCapabilities.attentionOnly.prefillChunkAlignment)
        XCTAssertNil(CBv2ModelCapabilities.initialRecurrentTarget.prefillChunkAlignment)
        XCTAssertNil(SchedulerV2(config: .init()).prefillChunkAlignment)
        let harness = CBv2SchedHarness()
        XCTAssertNil(harness.engine.loopForTesting.scheduler.prefillChunkAlignment)
        await harness.engine.shutdown()

        // Without a grid the step budget still cuts a prompt short beside a
        // decode row, and the decode row keeps its place.
        let plain = scheduler(alignment: nil, budget: 256)
        let decode = try decodingRow(plain)
        let prompt = try enqueue(plain, length: 600)
        let plan = plain.plan()
        XCTAssertEqual(plan.assignments.map(\.id), [decode.id, prompt.id])
        XCTAssertEqual(plan.assignments.map(\.numTokens), [1, 255])
    }

    // MARK: Cuts

    func testMixedLayerBudgetDistinguishesShortPromptsFromRestoredTails() {
        XCTAssertFalse(CBv2PrefillLayerSlice.exceedsBudget(start: 0, width: 320))
        XCTAssertTrue(CBv2PrefillLayerSlice.exceedsBudget(start: 0, width: 321))
        for grid in [2048, 4096] {
            XCTAssertTrue(CBv2PrefillLayerSlice.exceedsBudget(start: 0, width: grid))
            XCTAssertFalse(CBv2PrefillLayerSlice.exceedsBudget(start: grid, width: 127))
            XCTAssertTrue(CBv2PrefillLayerSlice.exceedsBudget(start: grid, width: 128))
        }
    }

    func testProjectionRefusesUnpricedLayerTurnsOnBothGrids() throws {
        for grid in [2_048, 4_096] {
            for authenticated in [false, true] {
                for width in [320, 321] {
                    let s = scheduler(
                        alignment: nil, budget: grid, chunk: grid, partialPrefills: 1, mixedCap: 256
                    )
                    s.fixedPrefillChunkGrid = grid
                    s.disarmsSoloStripe = true
                    s.projectsCheckpointGrid = authenticated
                    s.mixedPrefillLayers = 2
                    _ = try decodingRow(s)
                    let prompt = try enqueue(s, length: width)
                    let forecast = s.firstTokenWorkProjection(for: prompt.id)
                    XCTAssertEqual(tokens(s.plan(), prompt.id), width)
                    if width == 320 {
                        guard case .bounded(let work, _) = forecast else {
                            return XCTFail("a short first cell stays whole")
                        }
                        XCTAssertEqual(work.scheduledSteps, 1)
                    } else {
                        XCTAssertEqual(forecast, .unbounded(reason: .unsupportedScheduler))
                        let row = try XCTUnwrap(s.record(for: prompt.id))
                        row.numComputedTokens = 0
                        row.prefillSlice = CBv2PrefillLayerSlice(width: width)
                        XCTAssertEqual(
                            s.firstTokenWorkProjection(for: row.id),
                            .unbounded(reason: .unsupportedScheduler))
                    }
                }
            }
        }
    }

    func testSmallerDraftDepthCanExposeASecondMixedCell() throws {
        for grid in [2_048, 4_096] {
            for warm in [false, true] {
                for depth in [0, 1] {
                    for layers in [0, 2] {
                        try checkSecondWaiter(grid: grid, warm: warm, depth: depth, layers: layers)
                    }
                    try checkSecondWaiter(
                        grid: grid, warm: warm, depth: depth, layers: 2, short: true)
                }
            }
        }
    }

    private func checkSecondWaiter(
        grid: Int, warm: Bool, depth: Int, layers: Int, short: Bool = false
    ) throws {
        let width = short ? (warm ? 127 : 320) : grid - 65 - depth
        let s = scheduler(
            alignment: nil, budget: width + 65 + depth, chunk: grid, partialPrefills: 1)
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.projectsCheckpointGrid = true
        s.mixedPrefillLayers = layers
        _ = try decodingRow(s, maxTokens: 2)
        s.speculationPlanner = { _ in depth }
        s.speculationDraftTokenUpperBound = 2
        try enqueue(s, length: 64, maxTokens: 1)
        let start = warm ? grid : 0
        let target = try enqueue(s, length: start + width)
        let row = try XCTUnwrap(s.record(for: target.id))
        if warm {
            let capability = CBv2PrefixReuseCapability.derive(
                layerKinds: CBv2SchedFixtures.tinyLayerKinds(), backend: .pagedFP16)
            row.prefixReusePlan = try XCTUnwrap(
                capability.plan(
                    matchedBoundary: grid, maximumSequenceLength: start + width + 8,
                    additionalStagedBackingBytes: 128, reserveFullSequenceTokens: true))
            row.numComputedTokens = grid
        }
        let forecast = s.firstTokenWorkProjection(
            for: target.id, unmaterializedPrefixAdoption: warm)
        XCTAssertEqual(s.plan().assignments.map(\.numTokens), [1 + depth, 64, width])
        if layers > 0 && !short {
            XCTAssertTrue(s.canSlicePrefill(row, start: start, width: width, sharing: true))
            XCTAssertEqual(forecast, .unbounded(reason: .unsupportedScheduler))
        } else if case .unbounded = forecast {
            XCTFail("the second waiter cannot suspend")
        }
    }

    func testEarlyWaiterCanBecomeADecoderOnTheNextTurn() throws {
        for grid in [2_048, 4_096] {
            for depth in 0 ... 2 {
                for middleLimit in [1, 100] {
                    for width in [320, 321] {
                        let s = scheduler(
                            alignment: nil, budget: 385 + depth, chunk: grid, partialPrefills: 1)
                        s.fixedPrefillChunkGrid = grid
                        s.disarmsSoloStripe = true
                        s.projectsCheckpointGrid = true
                        s.mixedPrefillLayers = 2
                        let decoder = try decodingRow(s, maxTokens: 2)
                        s.speculationPlanner = { _ in depth }
                        s.speculationDraftTokenUpperBound = 3
                        let first = try enqueue(s, length: 320, maxTokens: 1)
                        let middle = try enqueue(s, length: 64, maxTokens: middleLimit)
                        let target = try enqueue(s, length: width)
                        let forecast = s.firstTokenWorkProjection(for: target.id)

                        XCTAssertEqual(s.plan().assignments.map(\.numTokens), [1 + depth, 320, 64])
                        s.finish(id: decoder.id, reason: .length)
                        s.finish(id: first.id, reason: .length)
                        s.markPendingSamples(ids: [middle.id])
                        s.recordSampled(id: middle.id, token: 4)
                        if middleLimit == 1 { s.finish(id: middle.id, reason: .length) }
                        XCTAssertEqual(
                            s.plan().assignments.map(\.numTokens),
                            middleLimit == 1 ? [width] : [1 + depth, width])
                        if width == 321 {
                            XCTAssertEqual(forecast, .unbounded(reason: .unsupportedScheduler))
                        } else if case .unbounded = forecast {
                            XCTFail("all three prompts fit the unsliced budget")
                        }
                    }
                }
            }
        }
    }

    func testIdleColdDeadlineDependsOnSlicingAndWidth() throws {
        for grid in [2_048, 4_096] {
            for layers in [0, 2] {
                for width in [320, 321, grid + 1] {
                    let s = scheduler(alignment: nil, budget: grid, chunk: grid, partialPrefills: 1)
                    s.fixedPrefillChunkGrid = grid
                    s.disarmsSoloStripe = true
                    s.projectsCheckpointGrid = true
                    s.mixedPrefillLayers = layers
                    let target = try enqueue(s, length: width)
                    let forecast = s.firstTokenWorkProjection(for: target.id)
                    if layers > 0 && width > 320 {
                        XCTAssertEqual(forecast, .unbounded(reason: .unsupportedScheduler))
                    } else if case .unbounded = forecast {
                        XCTFail("unsliced work should remain priceable")
                    }
                }
            }
        }
    }

    func testShortDeadlineCannotIgnoreRunnableSliceEligiblePeer() throws {
        let s = scheduler(alignment: nil, budget: 2_048, chunk: 2_048, partialPrefills: 1)
        s.fixedPrefillChunkGrid = 2_048
        s.disarmsSoloStripe = true
        s.mixedPrefillLayers = 2
        let peer = try enqueue(s, length: 321)
        let target = try enqueue(s, length: 64)
        XCTAssertEqual(
            s.firstTokenWorkProjection(for: target.id),
            .unbounded(reason: .unsupportedScheduler))
        s.finish(id: peer.id, reason: .length)
        guard case .bounded = s.firstTokenWorkProjection(for: target.id) else {
            return XCTFail("retired work must no longer block the short request")
        }
    }

    func testWarmPreviewChargesOnlyTheSuffixAndRejectsOnlyPossibleSlices() throws {
        for grid in [2_048, 4_096] {
            for authenticated in [false, true] {
                for backend: CBv2PrefixReuseBackend in [.contiguousUnquantized, .pagedFP16] {
                    for layers in [0, 2] {
                        for company in [false, true] {
                            for width in [127, 128] {
                                try checkWarmPreview(
                                    grid: grid, authenticated: authenticated, backend: backend,
                                    layers: layers, company: company, width: width)
                            }
                        }
                    }
                }
            }
        }
    }

    private func checkWarmPreview(
        grid: Int, authenticated: Bool, backend: CBv2PrefixReuseBackend,
        layers: Int, company: Bool, width: Int
    ) throws {
        let s = scheduler(
            alignment: nil, budget: grid, chunk: grid, partialPrefills: 1, mixedCap: 256)
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.projectsCheckpointGrid = authenticated
        s.mixedPrefillLayers = layers
        if layers > 0 {
            s.speculationPlanner = { _ in 2 }
            s.speculationDraftTokenUpperBound = 2
        }
        let decoder = try company ? decodingRow(s) : nil
        let request = try enqueue(s, length: grid + width)
        let rec = try XCTUnwrap(s.record(for: request.id))
        let capability = CBv2PrefixReuseCapability.derive(
            layerKinds: CBv2SchedFixtures.tinyLayerKinds(), backend: backend)
        let plan = try XCTUnwrap(
            capability.plan(
                matchedBoundary: grid, maximumSequenceLength: grid + width + request.maxTokens,
                additionalStagedBackingBytes: 128, reserveFullSequenceTokens: true))
        rec.prefixReusePlan = plan
        rec.numComputedTokens = plan.replayStart
        func forecast() -> CBv2FirstTokenWorkProjection {
            s.firstTokenWorkProjection(for: request.id, unmaterializedPrefixAdoption: true)
        }
        if layers > 0, width == 128 {
            XCTAssertEqual(forecast(), .unbounded(reason: .unsupportedScheduler))
            if let decoder {
                s.finish(id: decoder.id, reason: .length)
                XCTAssertEqual(forecast(), .unbounded(reason: .unsupportedScheduler))
            }
            return
        }
        guard case .bounded(let work, let operations) = forecast() else {
            return XCTFail("unsliced warm cells must remain admissible")
        }
        XCTAssertEqual(work.prefillTokens, width)
        XCTAssertEqual(work.scheduledSteps, 1)
        XCTAssertEqual(
            operations.first,
            .reserve(
                .init(
                    id: request.id, additionalTokens: plan.capacityReservationTokens,
                    additionalBytes: plan.initialAdditionalCapacityBytes)))
        XCTAssertEqual(
            operations.filter {
                if case .reserve(let reservation) = $0 { return reservation.id == request.id }
                return false
            }.count, 1)
        XCTAssertEqual(tokens(s.plan(), request.id), width)
    }

    func testSuspendedCellKeepsOneReservationAcrossRetries() throws {
        let capacity = CBv2SchedMockCapacity(tokenLimit: 4096)
        let scheduler = SchedulerV2(
            config: .init(maxBatchedTokensPerStep: 2048, prefillChunkSize: 2048),
            capacity: capacity)
        scheduler.fixedPrefillChunkGrid = 2048
        let prompt = try enqueue(scheduler, length: 4096)
        XCTAssertEqual(tokens(scheduler.plan(), prompt.id), 2048)
        let row = try XCTUnwrap(scheduler.record(for: prompt.id))
        row.prefillSlice = CBv2PrefillLayerSlice(width: 2048)
        row.numComputedTokens = 0
        let retry = scheduler.plan()
        XCTAssertEqual(tokens(retry, prompt.id), 2048)
        XCTAssertEqual(capacity.totalReserved, 2048)
        scheduler.rollback(retry)
        XCTAssertEqual(row.numComputedTokens, 0)
        XCTAssertEqual(capacity.totalReserved, 2048)
        XCTAssertEqual(tokens(scheduler.plan(), prompt.id), 2048)
        row.prefillSlice = nil
        XCTAssertEqual(tokens(scheduler.plan(), prompt.id), 2048)
        XCTAssertEqual(capacity.totalReserved, 4096)
    }

    func testCellEndsAtTheGridThePromptEndOrTheRowEnd() {
        func cell(_ start: Int, prompt: Int = 600, end: Int = 600) -> Int? {
            SchedulerV2.prefillGridCell(
                alignment: 256, start: start, promptTokens: prompt, end: end, plan: nil,
                hasBlocks: false)
        }
        XCTAssertEqual(cell(0), 256)
        XCTAssertEqual(cell(256), 256)
        XCTAssertEqual(cell(300), 212)
        XCTAssertEqual(cell(512), 88)
        // A recompute after preemption cuts at the grid, the prompt end, then
        // the row end.
        XCTAssertEqual(cell(500, end: 620), 12)
        XCTAssertEqual(cell(512, end: 620), 88)
        XCTAssertEqual(cell(600, end: 620), 20)
        XCTAssertNil(cell(599))  // one token left: a decode row
        XCTAssertNil(
            SchedulerV2.prefillGridCell(
                alignment: nil, start: 0, promptTokens: 600, end: 600, plan: nil,
                hasBlocks: false))
        XCTAssertNil(
            SchedulerV2.prefillGridCell(
                alignment: 256, start: 0, promptTokens: 600, end: 600, plan: nil,
                hasBlocks: true))
    }

    /// The same prompt gets the same cuts alone, under the solo stripe, and
    /// beside a decode row; neither the plain chunk nor the stripe applies.
    func testCutsDependOnThePromptAlone() throws {
        let alone = scheduler(alignment: 256, chunk: 512, stripe: 1024)
        let soloPrompt = try enqueue(alone, length: 600)
        XCTAssertEqual(cuts(alone, soloPrompt.id), [256, 256, 88])

        let beside = scheduler(alignment: 256, chunk: 512, stripe: 1024)
        let decode = try decodingRow(beside)
        let prompt = try enqueue(beside, length: 600)
        XCTAssertEqual(cuts(beside, prompt.id), [256, 256, 88])
        XCTAssertEqual(beside.record(for: decode.id)?.generatedTokenCount, 4)

        // Ungridded, the stripe and the plain chunk cut it differently.
        let plain = scheduler(alignment: nil, chunk: 512, stripe: 1024)
        let plainPrompt = try enqueue(plain, length: 600)
        XCTAssertEqual(cuts(plain, plainPrompt.id), [600])
    }

    /// A step holds one cell even when the configured step limit is smaller.
    func testAStepHoldsOneCell() throws {
        let small = scheduler(alignment: 256, budget: 128, chunk: 128)
        let prompt = try enqueue(small, length: 600)
        XCTAssertEqual(cuts(small, prompt.id), [256, 256, 88])
    }

    // MARK: Whole or none, and fairness

    /// Under a budget of one cell, a cell never runs partly: it waits one
    /// step, then takes the whole next step by first claim. Decode rows go
    /// first otherwise, so each side waits at most one step at a time.
    func testCellsRunWholeAndNeitherSideStarves() throws {
        let tight = scheduler(alignment: 256, budget: 256)
        let decode = try decodingRow(tight)
        let prompt = try enqueue(tight, length: 1300)
        var promptCuts = [Int]()
        var decodeWaits = 0
        var promptWaits = 0
        var steps = 0
        while let rec = tight.record(for: prompt.id),
            rec.numComputedTokens < rec.request.promptTokens.count, steps < 40
        {
            let start = rec.numComputedTokens
            let plan = tight.plan()
            let n = tokens(plan, prompt.id)
            if n > 0 {
                XCTAssertEqual(start % 256, 0, "a cut off the grid at \(start)")
                promptCuts.append(n)
                promptWaits = 0
            } else {
                promptWaits += 1
                XCTAssertLessThanOrEqual(promptWaits, 1, "prompt starved at step \(steps)")
            }
            if tokens(plan, decode.id) > 0 {
                decodeWaits = 0
            } else {
                decodeWaits += 1
                XCTAssertLessThanOrEqual(decodeWaits, 1, "decode starved at step \(steps)")
            }
            CBv2SchedSim.confirm(tight, plan: plan)
            steps += 1
        }
        XCTAssertEqual(promptCuts, [256, 256, 256, 256, 256, 20])
        // The ungridded scheduler would have split every chunk around the decode row.
        XCTAssertGreaterThan(tight.record(for: decode.id)?.generatedTokenCount ?? 0, 4)
    }

    /// A long prompt admitted before a short one keeps taking whole cells,
    /// but the short one, once decoding, is planned first.
    func testDecodeRowsArePlannedBeforeEarlierPromptRows() throws {
        let grid = scheduler(alignment: 256, budget: 300)
        let long = try enqueue(grid, length: 2000)
        let short = try enqueue(grid, length: 20, maxTokens: 64, token: 5)
        var plan = grid.plan()
        XCTAssertEqual(plan.assignments.map(\.numTokens), [256, 20])
        CBv2SchedSim.confirm(grid, plan: plan)
        plan = grid.plan()
        XCTAssertEqual(plan.assignments.map(\.id), [short.id, long.id])
        XCTAssertEqual(plan.assignments.map(\.numTokens), [1, 256])
        // The planning order does not leak: the running order is unchanged.
        XCTAssertEqual(grid.running.map(\.id), [long.id, short.id])
    }

    /// A quota below one cell never splits it: the cell runs by first claim,
    /// exempt from the quota, every other step.
    func testQuotaBelowACellDefersToTheClaim() throws {
        let capped = scheduler(alignment: 256, mixedCap: 100)
        let decode = try decodingRow(capped)
        let prompt = try enqueue(capped, length: 600)
        var observed = [Int]()
        for _ in 0 ..< 8 {
            guard capped.record(for: prompt.id)?.isDecodeReady == false else { break }
            let plan = capped.plan()
            observed.append(tokens(plan, prompt.id))
            XCTAssertEqual(tokens(plan, decode.id) > 0 || tokens(plan, prompt.id) > 0, true)
            CBv2SchedSim.confirm(capped, plan: plan)
        }
        XCTAssertEqual(observed.filter { $0 > 0 }, [256, 256, 88])
        XCTAssertFalse(observed.contains { $0 > 0 && $0 < 88 })
    }

    // MARK: Deadline projection

    /// The first-token projection plans the same whole cells, and fails
    /// closed where `plan()` would defer a cell to a claim it does not model.
    func testProjectionMirrorsCellsAndFailsClosedOnAWait() throws {
        let roomy = scheduler(alignment: 256, partialPrefills: 1)
        try decodingRow(roomy)
        let target = try enqueue(roomy, length: 600)
        guard case .bounded(let work, _) = roomy.firstTokenWorkProjection(for: target.id) else {
            return XCTFail("cells that fit must project bounded work")
        }
        XCTAssertEqual(cuts(roomy, target.id), [256, 256, 88])
        XCTAssertEqual(work.prefillTokens, 600)
        XCTAssertEqual(work.scheduledSteps, 3)

        let tight = scheduler(alignment: 256, budget: 256, partialPrefills: 1)
        try decodingRow(tight)
        let waiting = try enqueue(tight, length: 600)
        XCTAssertEqual(
            tight.firstTokenWorkProjection(for: waiting.id),
            .unbounded(reason: .prefixGeometryBlocked))
    }

    /// Reconciled grid contract: `prefillChunkAlignment` disables the
    /// finishing-prompt partial-cap lane and suppresses `fixedPrefillChunkGrid`
    /// so the two grid modes cannot collide or overshoot the step budget.
    func testAlignmentSuppressesFixedGridAndFinishingPromptLane() throws {
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: 6, maxBatchedTokensPerStep: 256,
            prefillChunkSize: 128, maxConcurrentPartialPrefills: 1, maxWaiting: 16)
        config.finishingPromptsPassPartialCap = true

        let aligned = SchedulerV2(config: config)
        XCTAssertTrue(aligned.finishingPromptsMayPassPartialCap)
        aligned.prefillChunkAlignment = 256
        aligned.fixedPrefillChunkGrid = 128
        XCTAssertFalse(aligned.finishingPromptsMayPassPartialCap)

        let decode = try decodingRow(aligned)
        let prompt = try enqueue(aligned, length: 600)
        var promptCuts = [Int]()
        for _ in 0 ..< 16 {
            guard let rec = aligned.record(for: prompt.id),
                rec.numComputedTokens < rec.request.promptTokens.count
            else { break }
            let plan = aligned.plan()
            let total = plan.assignments.reduce(0) { $0 + $1.numTokens }
            XCTAssertLessThanOrEqual(total, 256, "fixedPrefillChunkGrid must not overshoot budget")
            let n = tokens(plan, prompt.id)
            if n > 0 { promptCuts.append(n) }
            CBv2SchedSim.confirm(aligned, plan: plan)
        }
        XCTAssertEqual(promptCuts, [256, 256, 88])
        XCTAssertGreaterThan(aligned.record(for: decode.id)?.generatedTokenCount ?? 0, 1)

        let fixedOnly = SchedulerV2(config: config)
        fixedOnly.fixedPrefillChunkGrid = 128
        XCTAssertFalse(fixedOnly.finishingPromptsMayPassPartialCap)
    }
}
