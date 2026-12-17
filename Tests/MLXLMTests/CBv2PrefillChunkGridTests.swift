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

    // Simulate every possible peer verifying on every layer turn.
    private func assertCoversSlice(
        _ forecast: CBv2FirstTokenWorkProjection, prefill: Int, width: Int,
        peers: Int = 1, precedingDecode: Int = 0, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        guard case .bounded(let work, _) = forecast else {
            return XCTFail("expected finite work: \(forecast)", file: file, line: line)
        }
        let shape = CBv2DecodeRateShape(batchRows: 5, tokensPerStep: 1, stepWidth: Double(width))
        var decode = precedingDecode
        var batches = precedingDecode > 0 ? 1 : 0
        for _ in stride(from: 0, to: 40, by: 2) {
            decode += peers * width
            batches += 1
        }
        XCTAssertEqual(work.prefillTokens, prefill, file: file, line: line)
        XCTAssertGreaterThanOrEqual(work.scheduledSteps, batches, file: file, line: line)
        if peers == 0 {
            XCTAssertEqual(work.decodeTokens, 0, file: file, line: line)
            XCTAssertEqual(work.decodeSteps, [:], file: file, line: line)
            return
        }
        XCTAssertGreaterThanOrEqual(work.decodeTokens, decode, file: file, line: line)
        XCTAssertGreaterThanOrEqual(
            try XCTUnwrap(work.batchDecodeTokens(rate: shape)),
            Double(batches), file: file, line: line)
    }

    func testOffCutoffsCoverLiveBatchOnBothGrids() throws {
        for grid in [2048, 4096] {
            for warm in [false, true] {
                for company in [false, true] {
                    for width in warm ? [127, 128] : [320, 321] {
                        let s = scheduler(
                            alignment: nil, budget: grid, chunk: grid, partialPrefills: 1,
                            mixedCap: 256)
                        s.fixedPrefillChunkGrid = grid
                        s.disarmsSoloStripe = true
                        s.projectsCheckpointGrid = warm
                        if company { _ = try decodingRow(s) }
                        let t = try enqueue(s, length: width + (warm ? grid : 0))
                        if warm {
                            let row = try XCTUnwrap(s.record(for: t.id))
                            row.prefixReusePlan = try XCTUnwrap(
                                CBv2PrefixReuseCapability.derive(
                                    layerKinds: CBv2SchedFixtures.tinyLayerKinds(),
                                    backend: .pagedFP16
                                ).plan(matchedBoundary: grid))
                            row.numComputedTokens = grid
                        }
                        guard
                            case .bounded(let work, _) = s.firstTokenWorkProjection(
                                for: t.id, unmaterializedPrefixAdoption: warm)
                        else { return XCTFail() }
                        let live = s.plan()
                        XCTAssertEqual(tokens(live, t.id), width)
                        XCTAssertEqual(work.prefillTokens, width)
                        XCTAssertGreaterThanOrEqual(
                            work.scheduledTokens, live.assignments.reduce(0) { $0 + $1.numTokens })
                    }
                }
            }
        }
    }

    func testProjectionPricesLayerTurnsOnBothGrids() throws {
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
                    let decoder = try decodingRow(s)
                    let prompt = try enqueue(s, length: width)
                    let forecast = s.firstTokenWorkProjection(for: prompt.id)
                    XCTAssertEqual(tokens(s.plan(), prompt.id), width)
                    if width == 320 {
                        guard case .bounded(let work, _) = forecast else {
                            return XCTFail("a short first cell stays whole")
                        }
                        XCTAssertEqual(work.scheduledSteps, 1)
                    } else {
                        try assertCoversSlice(forecast, prefill: width, width: 1)
                        let row = try XCTUnwrap(s.record(for: prompt.id))
                        row.numComputedTokens = 0
                        row.prefillSlice = CBv2PrefillLayerSlice(width: width)
                        let retry = s.firstTokenWorkProjection(
                            for: row.id, inFlightAssignments: [(decoder.id, 1)])
                        try assertCoversSlice(retry, prefill: width, width: 1)
                        if case .bounded(_, let operations) = retry {
                            XCTAssertFalse(
                                operations.contains {
                                    if case .reserve(let r) = $0 { return r.id == row.id }
                                    return false
                                })
                        }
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
            try assertCoversSlice(forecast, prefill: width + 64, width: 3)
        } else if case .bounded(let work, _) = forecast {
            XCTAssertGreaterThanOrEqual(work.scheduledTokens, width + 65 + depth)
        } else {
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
                            try assertCoversSlice(
                                forecast, prefill: 705, width: 4,
                                peers: middleLimit == 1 ? 1 : 2, precedingDecode: 1 + depth)
                            if case .bounded(let work, _) = forecast {
                                XCTAssertEqual(work.decodeTokens, middleLimit == 1 ? 88 : 176)
                            }
                        } else if case .unbounded = forecast {
                            XCTFail("all three prompts fit the unsliced budget")
                        }
                    }
                }
            }
        }
    }

    func testWholeGridAccountsForEarlyDecoderWithoutSlicing() throws {
        for grid in [2_048, 4_096] {
            for depth in 0 ... 2 {
                let s = scheduler(
                    alignment: nil, budget: 385 + depth, chunk: grid, partialPrefills: 1)
                s.fixedPrefillChunkGrid = grid
                s.disarmsSoloStripe = true
                s.projectsCheckpointGrid = true
                let decoder = try decodingRow(s, maxTokens: 2)
                s.speculationPlanner = { _ in depth }
                s.speculationDraftTokenUpperBound = 3
                let first = try enqueue(s, length: 320, maxTokens: 1)
                let middle = try enqueue(s, length: 64, maxTokens: 100)
                let target = try enqueue(s, length: 321)
                guard case .bounded(let work, let ops) = s.firstTokenWorkProjection(for: target.id)
                else { return XCTFail("expected whole-cell projection") }
                XCTAssertEqual(work.prefillTokens, 705)
                XCTAssertEqual(work.decodeTokens, 24)
                XCTAssertEqual(work.scheduledSteps, 3)
                XCTAssertTrue(
                    ops.prefix {
                        if case .release = $0 { return false }
                        return true
                    }.contains {
                        if case .reserve(let r) = $0 {
                            return r.id == middle.id && r.additionalTokens == 64
                        }
                        return false
                    })
                XCTAssertEqual(s.plan().assignments.map(\.numTokens), [1 + depth, 320, 64])
                s.finish(id: decoder.id, reason: .length)
                s.finish(id: first.id, reason: .length)
                s.markPendingSamples(ids: [middle.id])
                s.recordSampled(id: middle.id, token: 4)
                XCTAssertEqual(s.plan().assignments.map(\.numTokens), [1 + depth, 321])
                let row = try XCTUnwrap(s.record(for: target.id))
                XCTAssertFalse(s.canSlicePrefill(row, start: 0, width: 321, sharing: true))
                let clock = CBv2SchedFakeClock()
                let policy = CBv2FirstTokenDeadlineAdmission(
                    deadline: clock.clock.now() + .seconds(1),
                    conservativePrefillTokensPerSecond: 1, conservativeDecodeTokensPerSecond: 1)
                var price = CBv2FirstTokenProjectedWork.bounded(
                    work: work, serviceDuration: .seconds(2))
                XCTAssertFalse(
                    s.selectDeadlinePrefill(
                        for: row, start: 0, admission: policy,
                        clock: clock.clock, work: &price
                    ) {
                        XCTFail("unexpected fallback")
                        return .unbounded(reason: .unsupportedScheduler)
                    })
                XCTAssertFalse(row.requiresWholePrefill || row.timing.deadlineWholePrefill)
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
                        try assertCoversSlice(forecast, prefill: width, width: 1, peers: 0)
                    } else if case .bounded(let work, _) = forecast {
                        XCTAssertEqual(work.decodeTokens, 0)
                    } else {
                        XCTFail("unsliced work should remain priceable")
                    }
                }
            }
        }
    }

    func testLongPromptFitsAmpleDeadlineWithOrWithoutDecoders() throws {
        for grid in [2_048, 4_096] {
            for company in [0, 3] {
                for layers in [2, 3] {
                    var config = CBv2SchedulerConfig(
                        maxConcurrentRequests: 4, maxBatchedTokensPerStep: grid,
                        prefillChunkSize: grid, maxConcurrentPartialPrefills: 1)
                    config.decodeStepsBetweenPrefillChunks = 1
                    let s = SchedulerV2(config: config)
                    s.fixedPrefillChunkGrid = grid
                    s.disarmsSoloStripe = true
                    s.mixedPrefillLayers = layers
                    for _ in 0 ..< company { try enqueue(s, length: 1, maxTokens: 1_000) }
                    if company > 0 { CBv2SchedSim.confirm(s, plan: s.plan()) }
                    s.speculationPlanner = { _ in 0 }
                    s.speculationDraftTokenUpperBound = 7
                    let target = try enqueue(s, length: 32_768)
                    let forecast = s.firstTokenWorkProjection(for: target.id)
                    guard case .bounded(let work, _) = forecast else {
                        return XCTFail("long prompt must have a finite projection: \(forecast)")
                    }
                    let turns = (layers == 2 ? 20 : 14) * (32_768 / grid)
                    let steps = turns + (turns - 1)
                    XCTAssertEqual(work.prefillTokens, 32_768)
                    XCTAssertEqual(work.mixedSteps, company == 0 ? 0 : turns)
                    XCTAssertEqual(work.scheduledSteps, steps)
                    XCTAssertEqual(
                        work.decodeSteps, company == 0 ? [:] : [.init(rows: 3, width: 8): steps])
                    XCTAssertEqual(work.decodeTokens, steps * company * 8)

                    let now = ContinuousClock.now
                    func policy(_ rate: Double?) -> CBv2FirstTokenDeadlineAdmission {
                        .init(
                            deadline: now.advanced(by: .seconds(60)),
                            conservativePrefillTokensPerSecond: 8_192,
                            conservativeDecodeTokensPerSecond: rate,
                            decodeRateShape: .init(batchRows: 3, tokensPerStep: 2, stepWidth: 4))
                    }
                    func price(_ admission: CBv2FirstTokenDeadlineAdmission)
                        -> CBv2FirstTokenProjectedWork
                    {
                        EngineLoopV2.priceFirstTokenWork(
                            work, request: target, reusedPrefix: false,
                            targetComputedTokens: 0, admission: admission, calibratedSeconds: nil,
                            idle: company == 0, clock: .continuous)
                    }
                    if company == 0 {
                        XCTAssertEqual(
                            price(policy(nil)), .bounded(work: work, serviceDuration: .seconds(4)))
                    } else {
                        XCTAssertEqual(
                            price(policy(nil)), .unbounded(reason: .decodeRateUnavailable))
                    }
                    let admission = policy(100)
                    guard case .bounded(_, let duration) = price(admission) else {
                        return XCTFail("measured step rate should price the full cohort")
                    }
                    XCTAssertEqual(
                        duration, .seconds(company == 0 ? 4 : 4.0 + Double(steps * 4) / 100))
                    XCTAssertTrue(admission.canFinish(duration, at: now))
                    XCTAssertFalse(
                        admission.canFinish(duration, at: admission.deadline - .seconds(1)))
                }
            }
        }
    }

    func testDeadlineChoosesSlicingThenWholeCellsThenRefusal() throws {
        for grid in [2_048, 4_096] {
            for warm in [false, true] {
                for seconds in [60, 5, 1] {
                    try checkDeadlineChoice(grid: grid, warm: warm, seconds: seconds)
                }
            }
        }
    }

    private func checkDeadlineChoice(grid: Int, warm: Bool, seconds: Int) throws {
        let s = scheduler(alignment: nil, budget: grid, chunk: grid, partialPrefills: 1)
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.projectsCheckpointGrid = true
        s.speculationPlanner = { _ in 0 }
        s.speculationDraftTokenUpperBound = 3
        let start = warm ? grid : 0
        let decoder = try decodingRow(s)
        let target = try enqueue(s, length: start + 2 * grid + 321)
        let row = try XCTUnwrap(s.record(for: target.id))
        let plan =
            warm
            ? CBv2PrefixReuseCapability.derive(
                layerKinds: CBv2SchedFixtures.tinyLayerKinds(), backend: .pagedFP16
            ).plan(matchedBoundary: grid) : nil
        if warm { XCTAssertNotNil(plan) }
        let clock = CBv2SchedFakeClock()
        let admission = CBv2FirstTokenDeadlineAdmission(
            deadline: clock.clock.now() + .seconds(seconds),
            conservativePrefillTokensPerSecond: Double(grid), conservativeDecodeTokensPerSecond: 50
        )
        func project() -> CBv2FirstTokenProjectedWork {
            row.numComputedTokens = start
            row.prefixReusePlan = plan
            defer {
                row.numComputedTokens = 0
                row.prefixReusePlan = nil
            }
            guard
                case .bounded(let work, _) = s.firstTokenWorkProjection(
                    for: target.id, unmaterializedPrefixAdoption: warm)
            else { return .unbounded(reason: .unsupportedScheduler) }
            return EngineLoopV2.priceFirstTokenWork(
                work, request: target, reusedPrefix: warm, targetComputedTokens: start,
                admission: admission, calibratedSeconds: nil, idle: false, clock: clock.clock)
        }
        let parent = project()
        s.mixedPrefillLayers = 2
        let sliced = project()
        var work = sliced
        let accepted = s.selectDeadlinePrefill(
            for: row, start: start, admission: admission,
            clock: clock.clock, work: &work, reproject: project)
        XCTAssertEqual(accepted, seconds != 1)
        XCTAssertEqual(work, seconds == 60 ? sliced : parent)
        XCTAssertEqual(row.timing.deadlineWholePrefill, seconds == 5)
        XCTAssertEqual(row.requiresWholePrefill, seconds == 5)
        guard accepted else { return }

        // Restore after the verdict, retry, then discard the KV and restart cold.
        s.finish(id: decoder.id, reason: .length)
        row.numComputedTokens = start
        row.prefixReusePlan = plan
        let first = s.plan()
        XCTAssertEqual(tokens(first, target.id), grid)
        s.rollback(first)
        XCTAssertEqual(
            s.canSlicePrefill(row, start: start, width: grid, sharing: true), seconds == 60)
        XCTAssertTrue(s.requeueOnCapacity(target.id))
        XCTAssertTrue(s.record(for: target.id) === row)
        XCTAssertEqual(row.numComputedTokens, 0)
        XCTAssertNil(row.prefixReusePlan)
        for offset in stride(from: 0, to: target.promptTokens.count, by: grid) {
            let step = s.plan()
            let width = tokens(step, target.id)
            XCTAssertEqual(width, min(grid, target.promptTokens.count - offset))
            XCTAssertEqual(
                s.canSlicePrefill(row, start: offset, width: width, sharing: true),
                seconds == 60)
            CBv2SchedSim.confirm(s, plan: step)
        }
        XCTAssertEqual(row.timing.deadlineWholePrefill, seconds == 5)
        let ordinary = try enqueue(s, length: grid)
        XCTAssertTrue(
            s.canSlicePrefill(
                try XCTUnwrap(s.record(for: ordinary.id)),
                start: 0, width: grid, sharing: true))
    }

    func testDeadlineFallbackUsesRemainingBudgetAndKeepsPeerSlicing() throws {
        let s = scheduler(alignment: nil, budget: 2_048, chunk: 2_048, partialPrefills: 1)
        s.fixedPrefillChunkGrid = 2_048
        s.disarmsSoloStripe = true
        s.mixedPrefillLayers = 2
        let peer = try enqueue(s, length: 321)
        let target = try enqueue(s, length: 321)
        let row = try XCTUnwrap(s.record(for: target.id))
        let clock = CBv2SchedFakeClock()
        let policy = CBv2FirstTokenDeadlineAdmission(
            deadline: clock.clock.now() + .seconds(3),
            conservativePrefillTokensPerSecond: 1_000, conservativeDecodeTokensPerSecond: 20)
        func project() -> CBv2FirstTokenProjectedWork {
            guard case .bounded(let work, _) = s.firstTokenWorkProjection(for: target.id) else {
                return .unbounded(reason: .unsupportedScheduler)
            }
            return EngineLoopV2.priceFirstTokenWork(
                work, request: target, reusedPrefix: false,
                targetComputedTokens: 0, admission: policy, calibratedSeconds: nil, idle: false,
                clock: clock.clock)
        }
        var work = project()
        func fits() -> Bool {
            s.selectDeadlinePrefill(
                for: row, start: 0, admission: policy,
                clock: clock.clock, work: &work, reproject: project)
        }
        XCTAssertTrue(fits())
        XCTAssertFalse(row.requiresWholePrefill)
        clock.advance(seconds: 1)
        XCTAssertTrue(fits())
        XCTAssertTrue(row.requiresWholePrefill)
        XCTAssertFalse(try XCTUnwrap(s.record(for: peer.id)).requiresWholePrefill)
        guard case .bounded(let selected, _) = work else { return XCTFail("missing fallback") }
        XCTAssertEqual(selected.decodeTokens, 21)  // 20 peer turns and one whole target
        clock.advance(seconds: 1)
        XCTAssertFalse(fits())
    }

    func testShortDeadlineCannotIgnoreRunnableSliceEligiblePeer() throws {
        let s = scheduler(alignment: nil, budget: 2_048, chunk: 2_048, partialPrefills: 1)
        s.fixedPrefillChunkGrid = 2_048
        s.disarmsSoloStripe = true
        s.mixedPrefillLayers = 2
        let peer = try enqueue(s, length: 321)
        let target = try enqueue(s, length: 64)
        try assertCoversSlice(s.firstTokenWorkProjection(for: target.id), prefill: 385, width: 1)
        s.finish(id: peer.id, reason: .length)
        guard case .bounded = s.firstTokenWorkProjection(for: target.id) else {
            return XCTFail("retired work must no longer block the short request")
        }
    }

    func testWarmPreviewPricesOnlyTheSuffixAndItsPossibleSlices() throws {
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
        guard case .bounded(let work, let operations) = forecast() else {
            return XCTFail("warm cells must remain priceable")
        }
        XCTAssertEqual(work.prefillTokens, width)
        if layers > 0, width == 128 {
            try assertCoversSlice(forecast(), prefill: width, width: 3, peers: company ? 1 : 0)
            if let decoder {
                s.finish(id: decoder.id, reason: .length)
                try assertCoversSlice(forecast(), prefill: width, width: 3, peers: 0)
            }
        } else {
            XCTAssertEqual(work.scheduledSteps, 1)
            XCTAssertEqual(work.decodeTokens, company ? (layers > 0 ? 3 : 1) : 0)
        }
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

    private func pressureScheduler(grid: Int, tokens: Int) -> (SchedulerV2, AdmissionV2) {
        let ledger = AdmissionV2(
            layerKinds: [.init(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)],
            bytesCapacity: tokens * 4, config: .init(watermarkFraction: 0))
        let s = SchedulerV2(
            config: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: grid,
                prefillChunkSize: grid, maxConcurrentPartialPrefills: 1), capacity: ledger)
        s.fixedPrefillChunkGrid = grid
        s.disarmsSoloStripe = true
        s.mixedPrefillLayers = 2
        s.speculationPlanner = { _ in 0 }
        s.speculationDraftTokenUpperBound = 3
        return (s, ledger)
    }

    func testSlotWaitRetainsAcceptedDraftsThroughWholeFallback() throws {
        for grid in [2_048, 4_096] {
            for capacity in [850, 925, 1_024, 1_200] {
                let (s, ledger) = pressureScheduler(grid: grid, tokens: capacity)
                s.projectsCheckpointGrid = true
                let slow = try enqueue(s, length: 10, maxTokens: 151)
                let survivor = try enqueue(s, length: 10, maxTokens: 800)
                CBv2SchedSim.confirm(s, plan: s.plan())
                s.speculationPlanner = { [weak s] row in
                    if let a = s?.record(for: slow.id), a.generatedTokenCount >= 148 { return 0 }
                    return row.request.maxTokens - row.generatedTokenCount >= 4 ? 3 : 0
                }
                let target = try enqueue(s, length: 321)
                let row = try XCTUnwrap(s.record(for: target.id))
                func check(_ launched: CBv2StepPlan? = nil) throws {
                    defer { row.requiresWholePrefill = false }
                    for whole in [false, true] {
                        row.requiresWholePrefill = whole
                        guard
                            case .bounded(let work, let ops) = s.firstTokenWorkProjection(
                                for: target.id, inFlightAssignments: launched?.assignments ?? [],
                                mirrorsSpeculationDepth: true)
                        else { return XCTFail("missing slot wait forecast") }
                        XCTAssertEqual(work.scheduledSteps, whole ? 152 : 171)
                        XCTAssertEqual(
                            ledger.canGuarantee(projectedOperations: ops), capacity >= 1_024)
                    }
                }
                try check()
                var firstAssignment: Int?
                for step in 1 ... 203 {
                    let plan = s.plan()
                    XCTAssertTrue(plan.preemptions.isEmpty)
                    if step == 1 { try check(plan) }
                    if tokens(plan, target.id) > 0 {
                        firstAssignment = step
                        break
                    }
                    for (id, count) in plan.assignments {
                        let accepted = id == slow.id ? 1 : count
                        if accepted < count { s.rollbackComputed(id: id, tokens: count - accepted) }
                        s.markPendingSamples(counts: [(id, accepted)])
                        for _ in 0 ..< accepted { s.recordSampled(id: id, token: 4) }
                        let decoder = try XCTUnwrap(s.record(for: id))
                        if decoder.generatedTokenCount >= decoder.request.maxTokens {
                            s.finish(id: id, reason: .length)
                            ledger.releaseAll(id: id)
                        }
                    }
                    if step == 150 {
                        XCTAssertEqual(ledger.bytesReserved, 601 * 4)
                        XCTAssertNotNil(s.record(for: survivor.id))
                    }
                }
                XCTAssertEqual(firstAssignment, capacity < 926 ? 203 : 151)
            }
        }
    }

    func testGuaranteeCoversDecoderGrowthUntilCellCompletion() throws {
        for grid in [2_048, 4_096] {
            for tokens in [340, 512] {
                let (s, ledger) = pressureScheduler(grid: grid, tokens: tokens)
                _ = try decodingRow(s, maxTokens: 100)
                let target = try enqueue(s, length: 321)
                let row = try XCTUnwrap(s.record(for: target.id))
                for whole in [false, true] {
                    row.requiresWholePrefill = whole
                    guard
                        case .bounded(let work, let ops) = s.firstTokenWorkProjection(
                            for: target.id)
                    else { return XCTFail("expected priced work") }
                    XCTAssertEqual(work.decodeTokens, whole ? 4 : 80)
                    XCTAssertEqual(
                        ledger.canGuarantee(projectedOperations: ops), whole || tokens == 512)
                }
            }
        }
    }

    func testNarrowVerifyCanSeatSlicedPeerAfterExemptTarget() throws {
        for grid in [2_048, 4_096] {
            let s = scheduler(alignment: nil, budget: 386, chunk: grid, partialPrefills: 1)
            s.fixedPrefillChunkGrid = grid
            s.disarmsSoloStripe = true
            s.mixedPrefillLayers = 2
            _ = try decodingRow(s)
            s.speculationPlanner = { _ in 0 }
            s.speculationDraftTokenUpperBound = 3
            let target = try enqueue(s, length: 64)
            let peer = try enqueue(s, length: 321)
            let forecast = s.firstTokenWorkProjection(for: target.id)
            try assertCoversSlice(forecast, prefill: 385, width: 4, peers: 2)
            if case .bounded(let work, _) = forecast {
                XCTAssertEqual(work.decodeSteps, [.init(rows: 2, width: 4): 21])
            }
            guard case .bounded(_, let ops) = forecast else { return XCTFail("missing forecast") }
            XCTAssertTrue(
                ops.contains {
                    if case .reserve(let r) = $0 {
                        return r.id == peer.id && r.additionalTokens == 321
                    }
                    return false
                })
            XCTAssertEqual(s.plan().assignments.map(\.numTokens), [1, 64, 321])
        }
    }

    func testEarlyDecoderSpacingCoversSlicedWholeAndExemptTargets() throws {
        for grid in [2_048, 4_096] {
            for spacing in [0, 2] {
                for warm in [false, true] {
                    for peer in [false, true] {
                        for layers in [0, 2] {
                            try checkEarlyDecoder(
                                grid: grid, spacing: spacing, warm: warm, peer: peer, layers: layers
                            )
                        }
                    }
                }
            }
        }
    }

    private func checkEarlyDecoder(grid: Int, spacing: Int, warm: Bool, peer: Bool, layers: Int)
        throws
    {
        for width in [warm ? 127 : 320, 321] {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 385,
                prefillChunkSize: grid, maxConcurrentPartialPrefills: 1)
            config.decodeStepsBetweenPrefillChunks = spacing
            let s = SchedulerV2(config: config)
            s.fixedPrefillChunkGrid = grid
            s.disarmsSoloStripe = true
            s.mixedPrefillLayers = layers
            s.projectsCheckpointGrid = true
            let decoder = try decodingRow(s, maxTokens: 2)
            s.speculationPlanner = { _ in 0 }
            s.speculationDraftTokenUpperBound = 3
            let first = try enqueue(s, length: 320, maxTokens: 1)
            let early = try enqueue(s, length: 64, maxTokens: 500)
            if peer { try enqueue(s, length: 321, maxTokens: 1) }
            let start = warm ? grid : 0
            let target = try enqueue(s, length: start + width)
            let row = try XCTUnwrap(s.record(for: target.id))
            if warm {
                row.prefixReusePlan = try XCTUnwrap(
                    CBv2PrefixReuseCapability.derive(
                        layerKinds: CBv2SchedFixtures.tinyLayerKinds(), backend: .pagedFP16
                    ).plan(matchedBoundary: grid))
                row.numComputedTokens = grid
            }
            let shape = CBv2DecodeRateShape(batchRows: 3, tokensPerStep: 1, stepWidth: 4)
            for whole in [false, true] {
                row.requiresWholePrefill = whole
                guard
                    case .bounded(let work, _) = s.firstTokenWorkProjection(
                        for: target.id,
                        unmaterializedPrefixAdoption: warm, mirrorsSpeculationDepth: true)
                else { return XCTFail("expected priced work") }
                let turns =
                    layers == 0
                    ? (peer ? 3 : 2) : 1 + (peer ? 20 : 0) + (whole || width < 321 ? 1 : 20)
                let live = turns + (turns - 1) * spacing
                XCTAssertGreaterThanOrEqual(
                    try XCTUnwrap(work.batchDecodeTokens(rate: shape)), Double(live))
                XCTAssertGreaterThanOrEqual(work.decodeTokens, layers == 0 ? live : live * 2 * 4)
            }
            XCTAssertEqual(s.plan().assignments.map(\.numTokens), [1, 320, 64])
            s.finish(id: decoder.id, reason: .length)
            s.finish(id: first.id, reason: .length)
            s.markPendingSamples(ids: [early.id])
            s.recordSampled(id: early.id, token: 4)
            for _ in 0 ..< spacing {
                let hold = s.plan()
                XCTAssertEqual(hold.assignments.map(\.id), [early.id])
                CBv2SchedSim.confirm(s, plan: hold)
            }
        }
    }

    func testPressureOnTurnTenCannotEvictSuspendedCell() throws {
        for grid in [2_048, 4_096] {
            let (s, ledger) = pressureScheduler(grid: grid, tokens: 340)
            let decoder = try decodingRow(s, maxTokens: 100)
            let target = try enqueue(s, length: 321)
            let row = try XCTUnwrap(s.record(for: target.id))
            let slice = CBv2PrefillLayerSlice(width: 321)
            for turn in 1 ... 10 {
                let plan = s.plan()
                XCTAssertEqual(tokens(plan, target.id), 321)
                XCTAssertEqual(plan.preemptions, turn == 10 ? [decoder.id] : [])
                if turn == 10 {
                    XCTAssertTrue(row.prefillSlice === slice)
                    XCTAssertTrue(ledger.hasHeadroom(additionalTokens: 19))
                    XCTAssertFalse(ledger.hasHeadroom(additionalTokens: 20))
                    break
                }
                row.prefillSlice = slice
                row.numComputedTokens = 0
                XCTAssertFalse(s.requeueOnCapacity(target.id))
                s.markPendingSamples(ids: [decoder.id])
                s.recordSampled(id: decoder.id, token: 4)
            }
            XCTAssertEqual(row.preemptionCount, 0)
            row.prefillSlice = nil
            XCTAssertTrue(s.requeueOnCapacity(target.id))
            XCTAssertTrue(ledger.hasHeadroom(additionalTokens: 340))
        }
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
