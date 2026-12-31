// Copyright © 2026 Eigen Labs.
//
// Preparation hold (`EngineV2.beginPromptPreparation()`,
// `DARKBLOOM_CBV2_PREP_HOLD_MAX_MS`): an idle engine holds a lone queued
// request's first step while other announced requests still tokenize, so a
// concurrent burst starts in one step. Running work and lone requests are
// never held.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

private final class CBv2PrepHoldModel: CBv2SteppableModel {
    let inner = TinyTestModel.make(seed: 0x4B1E, headDim: 64, fullAttentionOnly: true)

    init() {
        inner.update(
            parameters: ModuleParameters.unflattened(
                inner.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(inner)
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        inner.forward(tokens: tokens, caches: caches)
    }
}

final class CBv2PromptPreparationHoldTests: XCTestCase {
    private func engine(holdMs: UInt64 = 500, arrivalOrder: Int? = nil) async throws -> EngineV2 {
        let model = CBv2PrepHoldModel()
        let kinds = model.inner.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 1 << 24, dtype: .bfloat16, maxPrefillChunk: 8,
                segmentSizeBytes: 1 << 18))
        var schedulerConfig = CBv2SchedulerConfig(
            maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64, prefillChunkSize: 8,
            maxWaiting: 32, enablePrefixCache: false)
        schedulerConfig.arrivalOrderShortPromptTokens = arrivalOrder
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: 0x4B1E),
            schedulerConfig: schedulerConfig,
            loopConfig: CBv2EngineLoopConfig(idleRecheckInterval: 0.02))
        engine.loopForTesting.setPrepHoldForTesting(nanos: holdMs * 1_000_000)
        // Let the first step find no work and arm the idle recheck.
        try await Task.sleep(nanoseconds: 300_000_000)
        return engine
    }

    private func request(_ id: UInt64, _ prompt: [Int], maxTokens: Int = 4) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens,
            prefixCacheEnabled: false)
    }

    private struct Submitted {
        let stream: AsyncStream<CBv2Event>
        let at: UInt64
    }

    private func submit(
        _ engine: EngineV2, _ request: CBv2Request, _ preparation: CBv2PromptPreparation?
    ) throws -> Submitted {
        let at = DispatchTime.now().uptimeNanoseconds
        let stream = try EngineV2.$promptPreparation.withValue(preparation) {
            try engine.submit(request)
        }
        return Submitted(stream: stream, at: at)
    }

    /// Absolute uptime of the first step that planned the request.
    private func admitted(_ submitted: Submitted) async throws -> (UInt64, [Int]) {
        let collected = await cbv2SchedCollect(submitted.stream, timeoutSeconds: 10)
        let timing = try XCTUnwrap(collected.usage?.timing)
        XCTAssertGreaterThan(timing.admittedNanos, 0)
        return (submitted.at + timing.enqueueBacklogNanos + timing.admittedNanos, collected.tokens)
    }

    private func pause(_ nanos: UInt64) {
        let start = DispatchTime.now().uptimeNanoseconds
        while DispatchTime.now().uptimeNanoseconds &- start < nanos {}
    }

    /// Three announced requests queued 25 ms apart start in one step, with the
    /// tokens they produce without the hold.
    func testStaggeredPreparationsStartTogether() async throws {
        var outputs: [[[Int]]] = []
        for hold in [true, false] {
            let engine = try await engine(holdMs: hold ? 500 : 0)
            let preparations = (0 ..< 3).map { _ in engine.beginPromptPreparation() }
            defer { preparations.forEach { engine.endPromptPreparation($0) } }
            var submitted: [Submitted] = []
            for (index, preparation) in preparations.enumerated() {
                if index > 0 { pause(25_000_000) }
                submitted.append(
                    try submit(
                        engine, request(UInt64(10 + index), [3, 1, 4, index + 1]), preparation))
            }
            var admits: [UInt64] = []
            var tokens: [[Int]] = []
            for item in submitted {
                let (at, output) = try await admitted(item)
                admits.append(at)
                tokens.append(output)
            }
            outputs.append(tokens)
            let spread = admits.max()! - admits.min()!
            if hold {
                XCTAssertLessThan(spread, 5_000_000, "spread \(spread) ns")
                XCTAssertGreaterThanOrEqual(admits[0], submitted[2].at)
                XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 1)
                XCTAssertEqual(engine.loopForTesting.prepHoldCapReleaseCountForTesting, 0)
            } else {
                XCTAssertGreaterThan(spread, 30_000_000, "spread \(spread) ns")
                XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 0)
            }
            XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0)
            await engine.shutdown()
        }
        XCTAssertEqual(outputs[0], outputs[1])
    }

    /// A preparation that never queues holds the first request only to the cap.
    func testTheCapReleasesTheHold() async throws {
        let engine = try await engine(holdMs: 60)
        let first = engine.beginPromptPreparation()
        let stuck = engine.beginPromptPreparation()
        let submitted = try submit(engine, request(30, [2, 7, 1]), first)
        let (at, tokens) = try await admitted(submitted)
        XCTAssertEqual(tokens.count, 4)
        let waited = at - submitted.at
        XCTAssertGreaterThanOrEqual(waited, 50_000_000, "waited \(waited) ns")
        XCTAssertLessThan(waited, 400_000_000, "waited \(waited) ns")
        XCTAssertEqual(engine.loopForTesting.prepHoldCapReleaseCountForTesting, 1)
        engine.endPromptPreparation(stuck)
        XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0)
        await engine.shutdown()
    }

    /// A lone announced request, and a request with no preparation, start at once.
    func testALoneRequestIsNotDelayed() async throws {
        let engine = try await engine()
        let lone = engine.beginPromptPreparation()
        let announced = try submit(engine, request(40, [5, 3]), lone)
        let (announcedAt, _) = try await admitted(announced)
        XCTAssertLessThan(announcedAt - announced.at, 5_000_000)
        try await Task.sleep(nanoseconds: 200_000_000)
        let plain = try submit(engine, request(41, [5, 4]), nil)
        let (plainAt, _) = try await admitted(plain)
        XCTAssertLessThan(plainAt - plain.at, 5_000_000)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 0)
        engine.endPromptPreparation(lone)
        XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0)
        await engine.shutdown()
    }

    /// With a request decoding, a newly queued one is not held for another
    /// that still prepares.
    func testDecodeInProgressMeansNoHold() async throws {
        let engine = try await engine()
        let decoding = try engine.submit(request(50, [9, 8, 7], maxTokens: 400))
        var iterator = decoding.makeAsyncIterator()
        _ = await iterator.next()
        let preparing = engine.beginPromptPreparation()
        let arriving = engine.beginPromptPreparation()
        let submitted = try submit(engine, request(51, [1, 2]), arriving)
        let (at, _) = try await admitted(submitted)
        XCTAssertLessThan(at - submitted.at, 50_000_000)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 0)
        engine.endPromptPreparation(preparing)
        engine.cancel(CBv2RequestID(50))
        while await iterator.next() != nil {}
        await engine.shutdown()
    }

    /// A failed or cancelled preparation ends the hold early, and ending twice,
    /// or after its submit ended it, never counts below zero.
    func testEndedPreparationsReleaseAndNeverGoNegative() async throws {
        let engine = try await engine()
        let first = engine.beginPromptPreparation()
        let cancelled = engine.beginPromptPreparation()
        let submitted = try submit(engine, request(60, [6, 1, 6]), first)
        pause(30_000_000)
        engine.endPromptPreparation(cancelled)
        let endedAt = DispatchTime.now().uptimeNanoseconds
        let (at, _) = try await admitted(submitted)
        // `at` can read a few microseconds early (submit-side clock).
        XCTAssertGreaterThanOrEqual(at + 1_000_000, endedAt)
        XCTAssertLessThan(at, endedAt + 20_000_000)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 1)
        XCTAssertEqual(engine.loopForTesting.prepHoldCapReleaseCountForTesting, 0)
        for _ in 0 ..< 3 {
            engine.endPromptPreparation(first)
            engine.endPromptPreparation(cancelled)
        }
        XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0)
        let late = engine.beginPromptPreparation()
        XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 1)
        late.end()
        late.end()
        XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0)
        await engine.shutdown()
    }

    /// A preparation begun on another engine is not ended by this engine's submit.
    func testAnotherEnginesPreparationIsUntouched() async throws {
        let engine = try await engine()
        let other = try await self.engine()
        let foreign = other.beginPromptPreparation()
        let submitted = try submit(engine, request(70, [4, 4]), foreign)
        _ = try await admitted(submitted)
        XCTAssertEqual(other.loopForTesting.promptPreparationsPending, 1)
        foreign.end()
        XCTAssertEqual(other.loopForTesting.promptPreparationsPending, 0)
        await engine.shutdown()
        await other.shutdown()
    }

    /// Starts a lone request and checks it was not held.
    private func assertLoneRequestStartsAtOnce(
        _ engine: EngineV2, _ id: UInt64, file: StaticString = #filePath, line: UInt = #line
    ) async throws {
        let submitted = try submit(engine, request(id, [7, 7, 2]), nil)
        let (at, _) = try await admitted(submitted)
        XCTAssertLessThan(at - submitted.at, 5_000_000, file: file, line: line)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 0, file: file, line: line)
    }

    /// H32: a preparation released without `end()` ends itself, so it never
    /// holds a later lone request to the cap.
    func testADroppedPreparationEndsItself() async throws {
        let engine = try await engine()
        do {
            let dropped = engine.beginPromptPreparation()
            XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 1)
            withExtendedLifetime(dropped) {}
        }
        XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0)
        try await assertLoneRequestStartsAtOnce(engine, 80)
        await engine.shutdown()
    }

    /// A task cancelled while it prepares, with and without its own `end()`.
    func testACancelledPreparationEnds() async throws {
        let engine = try await engine()
        for endsItself in [true, false] {
            let started = expectation(description: "prepared")
            let task = Task {
                let preparation = engine.beginPromptPreparation()
                defer { if endsItself { preparation.end() } }
                started.fulfill()
                try await Task.sleep(nanoseconds: 10_000_000_000)
                withExtendedLifetime(preparation) {}
            }
            await fulfillment(of: [started], timeout: 5)
            XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 1)
            task.cancel()
            _ = try? await task.value
            XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0, "\(endsItself)")
        }
        try await assertLoneRequestStartsAtOnce(engine, 81)
        await engine.shutdown()
    }

    /// A request announced on one engine but submitted to another leaves no
    /// count behind on the first once it is released.
    func testARequestServedByAnotherEngineReleasesItsPreparation() async throws {
        let engine = try await engine()
        let other = try await self.engine()
        do {
            let preparation = engine.beginPromptPreparation()
            let routed = try submit(other, request(82, [3, 9]), preparation)
            _ = try await admitted(routed)
            XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 1)
            withExtendedLifetime(preparation) {}
        }
        XCTAssertEqual(engine.loopForTesting.promptPreparationsPending, 0)
        try await assertLoneRequestStartsAtOnce(engine, 83)
        await engine.shutdown()
        await other.shutdown()
    }

    /// Queues three announced requests 25 ms apart on the company-invariant
    /// 8-token grid and returns when each was first planned.
    private func gridBurst(
        _ engine: EngineV2, prompt: Int, firstID: UInt64
    ) async throws -> (admits: [UInt64], submitted: [Submitted]) {
        engine.loopForTesting.setCompanyInvariantGridForTesting(8)
        let preparations = (0 ..< 3).map { _ in engine.beginPromptPreparation() }
        var submitted: [Submitted] = []
        for (index, preparation) in preparations.enumerated() {
            if index > 0 { pause(25_000_000) }
            let tokens = (0 ..< prompt).map { 1 + ($0 + index) % 9 }
            submitted.append(
                try submit(engine, request(firstID + UInt64(index), tokens), preparation))
        }
        var admits: [UInt64] = []
        for item in submitted { admits.append(try await admitted(item).0) }
        return (admits, submitted)
    }

    /// 4K-like: 2-token final cells (3 x 2 fit one 8-token cell), so tail
    /// alignment absorbs the head start and the first request starts at once.
    func testAShortTailBurstIsLeftToTailAlignment() async throws {
        let engine = try await engine()
        let burst = try await gridBurst(engine, prompt: 18, firstID: 90)
        XCTAssertLessThan(burst.admits[0] - burst.submitted[0].at, 5_000_000)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 0)
        // The second request defers too when the first has already finished.
        XCTAssertGreaterThanOrEqual(engine.loopForTesting.prepHoldDeferredCountForTesting, 1)
        await engine.shutdown()
    }

    /// 50K/200K-like: 6-token final cells (3 x 6 exceed one cell), so tail
    /// alignment could not hold the early row; the burst is held and starts together.
    func testALongTailBurstIsHeld() async throws {
        let engine = try await engine()
        let burst = try await gridBurst(engine, prompt: 22, firstID: 95)
        XCTAssertLessThan(burst.admits.max()! - burst.admits.min()!, 5_000_000)
        XCTAssertGreaterThanOrEqual(burst.admits[0], burst.submitted[2].at)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 1)
        XCTAssertEqual(engine.loopForTesting.prepHoldDeferredCountForTesting, 0)
        await engine.shutdown()
    }

    /// Under arrival order a long prompt is read alone, so it starts at once,
    /// while a burst of short ones is still held. Tokens match the held burst's.
    func testArrivalOrderStartsALongPromptWithoutItsPeers() async throws {
        let engine = try await engine(arrivalOrder: 16)
        let long = try await gridBurst(engine, prompt: 22, firstID: 110)
        XCTAssertLessThan(long.admits[0] - long.submitted[0].at, 5_000_000)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 0)
        let short = try await gridBurst(engine, prompt: 14, firstID: 120)
        XCTAssertLessThan(short.admits.max()! - short.admits.min()!, 5_000_000)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 1)
        await engine.shutdown()
    }

    /// The same mixed burst with arrival order off and on: every request
    /// produces the same tokens, and the short one overtakes the long ones.
    func testArrivalOrderChangesNoTokens() async throws {
        var outputs: [[[Int]]] = []
        for order in [nil, 16] {
            let engine = try await engine(holdMs: 0, arrivalOrder: order)
            engine.loopForTesting.setCompanyInvariantGridForTesting(8)
            var submitted: [Submitted] = []
            for (index, length) in [120, 90, 12, 70].enumerated() {
                let tokens = (0 ..< length).map { 1 + ($0 * 3 + index) % 9 }
                submitted.append(
                    try submit(engine, request(UInt64(130 + index), tokens, maxTokens: 12), nil))
            }
            var tokens: [[Int]] = []
            var first: [UInt64] = []
            for item in submitted {
                let collected = await cbv2SchedCollect(item.stream, timeoutSeconds: 20)
                tokens.append(collected.tokens)
                first.append(item.at + (try XCTUnwrap(collected.usage?.timing).firstTokenNanos))
            }
            XCTAssertTrue(tokens.allSatisfy { $0.count == 12 })
            outputs.append(tokens)
            if order != nil {
                XCTAssertLessThan(first[2], first[0])
                XCTAssertLessThan(first[0], first[1])
                XCTAssertLessThan(first[1], first[3])
            }
            await engine.shutdown()
        }
        XCTAssertEqual(outputs[0], outputs[1])
    }

    /// With the deferral off the short-tail burst is held as before.
    func testDeferralOffHoldsTheShortTailBurst() async throws {
        let engine = try await engine()
        engine.loopForTesting.setPrepHoldDefersToTailAlignForTesting(false)
        let burst = try await gridBurst(engine, prompt: 18, firstID: 100)
        XCTAssertLessThan(burst.admits.max()! - burst.admits.min()!, 5_000_000)
        XCTAssertEqual(engine.loopForTesting.prepHoldCountForTesting, 1)
        XCTAssertEqual(engine.loopForTesting.prepHoldDeferredCountForTesting, 0)
        await engine.shutdown()
    }

    /// The deferral rule on the provider geometry (2,048 grid, 6,208 budget).
    func testTailAlignmentAbsorbsOnlyShortFinalCells() throws {
        func absorbs(
            _ prompt: Int, peers: Int = 2, partial: Int? = 3, tailAlign: Bool = true,
            align: Bool = false, grid: Int? = 2048, computed: Int = 0
        ) throws -> Bool {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 6208, prefillChunkSize: 512,
                soloPrefillStripeTokens: 2048, maxConcurrentPartialPrefills: partial)
            config.prefillTailAlign = tailAlign
            config.alignThreePromptFinishes = align
            config.prefillDecodeBudget = nil
            config.maxPrefillRowsPerStep = nil
            let scheduler = SchedulerV2(config: config)
            scheduler.fixedPrefillChunkGrid = grid
            scheduler.disarmsSoloStripe = true
            let row = try scheduler.enqueue(
                CBv2SchedFixtures.request(prompt: Array(repeating: 1, count: prompt), maxTokens: 8))
            row.numComputedTokens = computed
            return scheduler.prefillTailAlignAbsorbsOneCellLead(of: row, peers: peers)
        }
        // SPEED's prompts: 4K (tails 22) and 131K (116) fit; 50K (918) and 200K (1,521) do not.
        XCTAssertTrue(try absorbs(4118))
        XCTAssertTrue(try absorbs(131_188))
        XCTAssertFalse(try absorbs(50_070))
        XCTAssertFalse(try absorbs(200_177))
        XCTAssertTrue(try absorbs(50_070, peers: 1))
        XCTAssertFalse(try absorbs(4096), "a full final cell")
        XCTAssertFalse(try absorbs(2000), "one cell")
        XCTAssertFalse(try absorbs(4097), "a one-token tail")
        XCTAssertFalse(try absorbs(4118, peers: 0))
        XCTAssertFalse(try absorbs(4118, partial: 1))
        XCTAssertFalse(try absorbs(4118, tailAlign: false))
        XCTAssertFalse(try absorbs(4118, align: true))
        XCTAssertFalse(try absorbs(4118, grid: nil))
        XCTAssertFalse(try absorbs(4118, computed: 2048), "not a cold row")
        XCTAssertTrue(
            EngineLoopV2.prepHoldDefersToTailAlign(environment: [:]))
        for raw in ["0", " off ", "FALSE", "no"] {
            XCTAssertFalse(
                EngineLoopV2.prepHoldDefersToTailAlign(
                    environment: ["DARKBLOOM_CBV2_PREP_HOLD_DEFER_TO_TAIL_ALIGN": raw]), raw)
        }
        XCTAssertTrue(
            EngineLoopV2.prepHoldDefersToTailAlign(
                environment: ["DARKBLOOM_CBV2_PREP_HOLD_DEFER_TO_TAIL_ALIGN": "1"]))
    }

    func testSwitchParsing() {
        let key = "DARKBLOOM_CBV2_PREP_HOLD_MAX_MS"
        XCTAssertEqual(EngineLoopV2.prepHoldNanos(environment: [:]), 500_000_000)
        XCTAssertEqual(EngineLoopV2.prepHoldNanos(environment: [key: "0"]), 0)
        XCTAssertEqual(EngineLoopV2.prepHoldNanos(environment: [key: " 250 "]), 250_000_000)
        XCTAssertEqual(EngineLoopV2.prepHoldNanos(environment: [key: "10000"]), 10_000_000_000)
        for invalid in ["", "-1", "10001", "off", "1.5"] {
            XCTAssertEqual(EngineLoopV2.prepHoldNanos(environment: [key: invalid]), 500_000_000)
        }
    }
}
