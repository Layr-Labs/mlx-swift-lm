// Copyright © 2026 Eigen Labs.
//
// The idle wake (`CBv2IdleWakeModel`; Qwen4 `DARKBLOOM_QWEN4_IDLE_WAKE`, on for
// A3B): an enqueue on an idle loop starts a step without waiting for the idle
// recheck timer, and a truly idle loop rechecks every 25 ms after 100 ms. One
// step chain at a time across bursts. The same tokens as the timer pickup.
// Drain / shutdown unchanged; the residency heartbeat stays on time.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

/// Plain model that does NOT conform to `CBv2IdleWakeModel` — verifies the
/// universal idle-wake default (`idleWake = true`, `longBackoff = true`,
/// `coalesce = false`).
private final class CBv2PlainNonConformingModel: CBv2SteppableModel {
    let inner = TinyTestModel.make(seed: 0x4B1D, headDim: 64, fullAttentionOnly: true)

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

/// TinyTestModel (bf16, paged head dim) that opts in or out of the kick.
private final class CBv2WakeModel: CBv2SteppableModel, CBv2IdleWakeModel {
    let inner = TinyTestModel.make(seed: 0x4B1C, headDim: 64, fullAttentionOnly: true)
    let kicks: Bool
    let longBackoff: Bool
    let coalesce: Bool
    var cbv2WakesIdleEngine: Bool { kicks }
    var cbv2IdleWakeLongBackoff: Bool { longBackoff }
    var cbv2IdleWakeCoalesce: Bool { coalesce }

    init(kicks: Bool, longBackoff: Bool = true, coalesce: Bool = false) {
        self.kicks = kicks
        self.longBackoff = longBackoff
        self.coalesce = coalesce
        inner.update(
            parameters: ModuleParameters.unflattened(
                inner.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(inner)
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        inner.forward(tokens: tokens, caches: caches)
    }
}

final class CBv2IdleWakeTests: XCTestCase {
    private func engine(
        kicks: Bool, idleInterval: TimeInterval, longBackoff: Bool = true, coalesce: Bool = false,
        maxConcurrentPartialPrefills: Int? = nil
    ) throws -> EngineV2 {
        let model = CBv2WakeModel(kicks: kicks, longBackoff: longBackoff, coalesce: coalesce)
        let kinds = model.inner.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 1 << 24, dtype: .bfloat16, maxPrefillChunk: 8,
                segmentSizeBytes: 1 << 18))
        return EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: 0x4B1C),
            schedulerConfig: .init(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64,
                // Room for every tight-loop submit at once (submit refuses past
                // maxWaiting before the engine queue sees the request).
                prefillChunkSize: 8,
                maxConcurrentPartialPrefills: maxConcurrentPartialPrefills,
                maxWaiting: 32, enablePrefixCache: false),
            loopConfig: CBv2EngineLoopConfig(idleRecheckInterval: idleInterval))
    }

    private func request(_ id: UInt64, prompt: [Int]) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 6,
            prefixCacheEnabled: false)
    }

    /// With a 10 s idle recheck, a request on an idle loop still finishes in
    /// well under a second: the kick started its first step.
    func testEnqueueOnAnIdleLoopStartsWithoutTheTimer() async throws {
        let engine = try engine(kicks: true, idleInterval: 10)
        XCTAssertTrue(engine.loopForTesting.idleWakeForTesting)
        // Let the loop's first step find no work and arm its 10 s recheck.
        try await Task.sleep(nanoseconds: 300_000_000)
        let start = Date()
        let collected = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: [3, 1, 4, 1, 5])), timeoutSeconds: 8)
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertNotNil(collected.finishReason)
        XCTAssertEqual(collected.tokens.count, 6)
        XCTAssertLessThan(elapsed, 3, "the request waited for the idle timer")
        XCTAssertGreaterThanOrEqual(engine.loopForTesting.enqueueKickCountForTesting, 1)
        await engine.shutdown()
    }

    /// When QUAL's (A) arrival lands relative to the long request's end.
    private enum ArrivalPoint {
        /// After the second-to-last token: the final step is running.
        case duringFinalStep
        /// On the finished event (gap 0): the request is retiring.
        case onFinish
    }

    /// QUAL's (A) case with a 10 s idle recheck: the next request arrives during
    /// the long request's final step, or on its finish. It must start on the next
    /// step. If the loop went idle between the finishing step and the arrival's
    /// registration, only the kick picks it up in time.
    private func checkArrival(_ point: ArrivalPoint, id: UInt64) async throws {
        let engine = try engine(kicks: true, idleInterval: 10)
        try await Task.sleep(nanoseconds: 300_000_000)
        let maxTokens = 24
        let long = CBv2Request(
            id: CBv2RequestID(id), promptTokens: [4, 6, 8, 1, 3],
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens,
            prefixCacheEnabled: false)
        let longStream = try engine.submit(long)
        var seen = 0
        var follow: AsyncStream<CBv2Event>?
        var submitted = Date()
        for await event in longStream {
            switch event {
            case .delta(_, let tokens, _):
                seen += tokens.count
                if point == .duringFinalStep, follow == nil, seen >= maxTokens - 1 {
                    submitted = Date()
                    follow = try engine.submit(request(id + 1, prompt: [2, 2, 3]))
                }
            case .finished:
                if point == .onFinish, follow == nil {
                    submitted = Date()
                    follow = try engine.submit(request(id + 1, prompt: [2, 2, 3]))
                }
            }
        }
        let next = try XCTUnwrap(follow)
        let collected = await cbv2SchedCollect(next, timeoutSeconds: 8)
        XCTAssertNotNil(collected.finishReason)
        XCTAssertEqual(collected.tokens.count, 6)
        XCTAssertLessThan(
            Date().timeIntervalSince(submitted), 3, "the arrival waited for the idle timer")
        await engine.shutdown()
    }

    func testArrivalDuringTheFinalStepIsPickedUp() async throws {
        try await checkArrival(.duringFinalStep, id: 200)
    }

    func testArrivalOnFinishIsPickedUp() async throws {
        try await checkArrival(.onFinish, id: 210)
    }

    /// Bursts of requests with idle gaps between them: one live recheck chain
    /// (its fire rate over a quiet window matches one 20 ms timer, not two).
    func testBurstsKeepOneStepChain() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.02)
        for burst in 0 ..< 3 {
            var streams: [AsyncStream<CBv2Event>] = []
            for row in 0 ..< 3 {
                streams.append(
                    try engine.submit(
                        request(UInt64(10 + burst * 3 + row), prompt: [2, 7, 1, 8, row])))
            }
            for stream in streams { _ = await cbv2SchedCollect(stream) }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        let before = engine.loopForTesting.idleRecheckFireCountForTesting
        try await Task.sleep(nanoseconds: 600_000_000)
        let fires = engine.loopForTesting.idleRecheckFireCountForTesting - before
        // One 20 ms chain fires ~30 times in 600 ms; two would fire ~60.
        XCTAssertGreaterThan(fires, 5)
        XCTAssertLessThan(fires, 45, "more than one idle recheck chain is live")
        await engine.shutdown()
    }

    /// Requests submitted in a tight loop. Some land while the idle recheck is
    /// pending, some just after it fired, some while a step runs. Afterwards one
    /// live recheck chain remains: a stale (fired or superseded) recheck never
    /// starts a second chain. The empty-plan branch (waiting requests that do not
    /// fit) also re-arms through the same kickable recheck.
    func testTightLoopEnqueuesKeepOneStepChain() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.02)
        var streams: [AsyncStream<CBv2Event>] = []
        for index in 0 ..< 16 {
            streams.append(
                try engine.submit(request(UInt64(100 + index), prompt: [9, 2, index % 7 + 1])))
            if index % 3 == 0 { try await Task.sleep(nanoseconds: 1_000_000) }
        }
        for stream in streams { _ = await cbv2SchedCollect(stream) }
        try await Task.sleep(nanoseconds: 100_000_000)
        let before = engine.loopForTesting.idleRecheckFireCountForTesting
        try await Task.sleep(nanoseconds: 600_000_000)
        let fires = engine.loopForTesting.idleRecheckFireCountForTesting - before
        XCTAssertGreaterThan(fires, 5)
        XCTAssertLessThan(fires, 45, "more than one idle recheck chain is live")
        await engine.shutdown()
    }

    /// The kick changes only when a step runs: the same greedy tokens as the timer
    /// pickup, for requests submitted on an idle loop.
    func testTokensMatchTheTimerPickup() async throws {
        var results: [[[Int]]] = []
        for kicks in [true, false] {
            let engine = try engine(kicks: kicks, idleInterval: 0.02)
            XCTAssertEqual(engine.loopForTesting.idleWakeForTesting, kicks)
            var tokens: [[Int]] = []
            for (index, prompt) in [[3, 1, 4], [1, 5, 9, 2, 6], [5, 3]].enumerated() {
                try await Task.sleep(nanoseconds: 50_000_000)
                let collected = await cbv2SchedCollect(
                    try engine.submit(request(UInt64(40 + index), prompt: prompt)))
                tokens.append(collected.tokens)
            }
            if !kicks { XCTAssertEqual(engine.loopForTesting.enqueueKickCountForTesting, 0) }
            await engine.shutdown()
            results.append(tokens)
        }
        XCTAssertEqual(results[0], results[1])
    }

    /// The 25 ms backoff stage: 100 ms of true idle moves the recheck from the
    /// configured 1 ms interval to 25 ms, and the long-backoff switch keeps it
    /// at 25 ms past 1 s.
    func testIdleRechecksBackOff() {
        func delay(_ idleNanos: UInt64, longBackoff: Bool = false) -> TimeInterval {
            EngineLoopV2.idleRecheckDelay(
                idleForNanos: idleNanos, hasWork: false, draining: false,
                longBackoff: longBackoff, heartbeatDueNanos: nil, nowNanos: 2_000_000_000,
                idleRecheckInterval: 0.001)
        }
        XCTAssertEqual(delay(0), 0.001)
        XCTAssertEqual(delay(99_999_999), 0.001)
        XCTAssertEqual(delay(100_000_000), 0.025)
        XCTAssertEqual(delay(999_999_999), 0.025)
        XCTAssertEqual(delay(1_000_000_000), 0.025)
        XCTAssertEqual(delay(1_000_000_000, longBackoff: true), 0.2)
        XCTAssertEqual(
            EngineLoopV2.idleRecheckDelay(
                idleForNanos: 5_000_000_000, hasWork: true, draining: false, longBackoff: true,
                heartbeatDueNanos: nil, nowNanos: 2_000_000_000, idleRecheckInterval: 0.001),
            0.001)
        XCTAssertEqual(
            EngineLoopV2.idleRecheckDelay(
                idleForNanos: 5_000_000_000, hasWork: false, draining: true, longBackoff: true,
                heartbeatDueNanos: nil, nowNanos: 2_000_000_000, idleRecheckInterval: 0.001),
            0.001)
    }

    /// The stage thresholds in the default configuration: 100 ms of true idle
    /// enters the 25 ms stage and 1 s enters the 200 ms long-backoff stage.
    func testIdleRecheckBackoffThresholds() {
        XCTAssertEqual(EngineLoopV2.idleWakeBackoffAfterNanos, 100_000_000)
        XCTAssertEqual(EngineLoopV2.idleWakeBackoffSeconds, 0.025)
        XCTAssertEqual(EngineLoopV2.idleWakeLongBackoffAfterNanos, 1_000_000_000)
        XCTAssertEqual(EngineLoopV2.idleWakeLongBackoffSeconds, 0.2)
    }

    /// With the default long backoff, the 25 ms stage holds through the first
    /// second of true idle and the 200 ms stage takes over from 1 s.
    func testDefaultLongBackoffStartsAfterOneSecond() {
        func delay(_ idleNanos: UInt64) -> TimeInterval {
            EngineLoopV2.idleRecheckDelay(
                idleForNanos: idleNanos, hasWork: false, draining: false, longBackoff: true,
                heartbeatDueNanos: nil, nowNanos: 2_000_000_000,
                idleRecheckInterval: 0.001)
        }
        XCTAssertEqual(delay(150_000_000), 0.025)
        XCTAssertEqual(delay(950_000_000), 0.025)
        XCTAssertEqual(delay(999_999_999), 0.025)
        XCTAssertEqual(delay(1_000_000_000), 0.2)
        XCTAssertEqual(delay(2_050_000_000), 0.2)
    }

    /// After a long (backed-off) idle, a request is admitted at once: the kick,
    /// not the 25 ms recheck, starts its first step.
    func testArrivalAfterALongIdleIsAdmittedAtOnce() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.001)
        try await Task.sleep(nanoseconds: 600_000_000)
        let collected = await cbv2SchedCollect(try engine.submit(request(300, prompt: [7, 7, 1])))
        let timing = try XCTUnwrap(collected.usage?.timing)
        XCTAssertLessThan(timing.admittedNanos, 5_000_000, "admitted \(timing.admittedNanos) ns")
        XCTAssertGreaterThanOrEqual(engine.loopForTesting.enqueueKickCountForTesting, 1)
        await engine.shutdown()
    }

    /// The residency heartbeat still fires on time through backed-off rechecks.
    func testHeartbeatStaysOnTimeWithTheBackoff() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.001)
        engine.setIdleResidencyHeartbeat(interval: .milliseconds(200))
        try await Task.sleep(nanoseconds: 1_150_000_000)
        let beats = engine.loopForTesting.idleHeartbeatCountForTesting
        XCTAssertGreaterThanOrEqual(beats, 4, "\(beats) heartbeats in ~1.15 s at 200 ms")
        XCTAssertLessThanOrEqual(beats, 6)
        await engine.shutdown()
    }

    /// Shutdown after a backed-off idle drains as before (no extra wait).
    func testShutdownAfterALongIdleIsPrompt() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.001)
        _ = await cbv2SchedCollect(try engine.submit(request(310, prompt: [1, 2, 3])))
        try await Task.sleep(nanoseconds: 400_000_000)
        let start = Date()
        await engine.shutdown()
        XCTAssertLessThan(Date().timeIntervalSince(start), 1.0)
    }

    /// Stage 2: from 1 s of true idle the live recheck fires every 200 ms
    /// (about 5 a second instead of 40).
    func testLongIdleRechecksEvery200Milliseconds() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.001)
        try await Task.sleep(nanoseconds: 1_300_000_000)
        let before = engine.loopForTesting.idleRecheckFireCountForTesting
        try await Task.sleep(nanoseconds: 1_000_000_000)
        let fires = engine.loopForTesting.idleRecheckFireCountForTesting - before
        XCTAssertGreaterThanOrEqual(fires, 3)
        XCTAssertLessThanOrEqual(fires, 8, "\(fires) rechecks in 1 s of long idle")
        await engine.shutdown()
    }

    /// The provider's 1 s heartbeat through the 200 ms stage: each beat on its
    /// due time (the recheck wakes for it), so three in ~3.3 s, not two.
    func testHeartbeatStaysOnTimeThroughTheLongBackoff() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.001)
        engine.setIdleResidencyHeartbeat(interval: .milliseconds(1000))
        try await Task.sleep(nanoseconds: 3_300_000_000)
        let beats = engine.loopForTesting.idleHeartbeatCountForTesting
        XCTAssertEqual(beats, 3, "\(beats) heartbeats in ~3.3 s at 1 s")
        await engine.shutdown()
    }

    /// The second stage's switch: without it (`cbv2IdleWakeLongBackoff` false,
    /// `DARKBLOOM_QWEN4_IDLE_WAKE_LONG_BACKOFF=0` for Qwen4) a long idle keeps
    /// the 25 ms recheck (about 40 a second).
    func testWithoutTheLongBackoffTheRecheckStaysAt25Milliseconds() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.001, longBackoff: false)
        try await Task.sleep(nanoseconds: 1_300_000_000)
        let before = engine.loopForTesting.idleRecheckFireCountForTesting
        try await Task.sleep(nanoseconds: 1_000_000_000)
        let fires = engine.loopForTesting.idleRecheckFireCountForTesting - before
        XCTAssertGreaterThan(
            fires, 20, "\(fires) rechecks in 1 s of long idle without the long backoff")
        XCTAssertLessThan(fires, 80)
        await engine.shutdown()
    }

    /// Spin (not sleep) for `nanos`: host work between a burst's submits.
    private func spin(_ nanos: UInt64) {
        let start = DispatchTime.now().uptimeNanoseconds
        while DispatchTime.now().uptimeNanoseconds &- start < nanos {}
    }

    /// Burst coalescing: eight submits 0.1 ms apart on an idle loop join the
    /// window the first one's kick opened (one kick, seven joins), and emit the
    /// same tokens as with the immediate kick.
    func testBurstOnAnIdleLoopJoinsOneWindow() async throws {
        var tokens: [[[Int]]] = []
        for coalesce in [true, false] {
            let engine = try engine(kicks: true, idleInterval: 0.02, coalesce: coalesce)
            try await Task.sleep(nanoseconds: 300_000_000)
            var streams: [AsyncStream<CBv2Event>] = []
            for row in 0 ..< 8 {
                streams.append(
                    try engine.submit(request(UInt64(400 + row), prompt: [3, 1, 4, row + 1])))
                spin(100_000)
            }
            var run: [[Int]] = []
            for stream in streams { run.append(await cbv2SchedCollect(stream).tokens) }
            tokens.append(run)
            if coalesce {
                XCTAssertEqual(engine.loopForTesting.enqueueKickCountForTesting, 1)
                XCTAssertEqual(engine.loopForTesting.idleKickJoinCountForTesting, 7)
            } else {
                XCTAssertEqual(engine.loopForTesting.idleKickJoinCountForTesting, 0)
            }
            await engine.shutdown()
        }
        XCTAssertEqual(tokens[0], tokens[1])
    }

    /// A lone request after a long idle waits only the quiet gap (0.4 ms plus
    /// timer slack), well under the old 1 ms recheck's average.
    func testLoneRequestIsAdmittedAfterTheQuietGap() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.001, coalesce: true)
        try await Task.sleep(nanoseconds: 600_000_000)
        let collected = await cbv2SchedCollect(try engine.submit(request(420, prompt: [2, 7])))
        let timing = try XCTUnwrap(collected.usage?.timing)
        XCTAssertLessThan(timing.admittedNanos, 3_000_000, "admitted \(timing.admittedNanos) ns")
        XCTAssertEqual(engine.loopForTesting.idleKickJoinCountForTesting, 0)
        await engine.shutdown()
    }

    /// Submits that keep arriving every 0.3 ms don't hold the first request
    /// past the 1.5 ms cap.
    func testTheWindowIsCapped() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.02, coalesce: true)
        try await Task.sleep(nanoseconds: 300_000_000)
        var streams: [AsyncStream<CBv2Event>] = []
        for row in 0 ..< 12 {
            streams.append(try engine.submit(request(UInt64(440 + row), prompt: [5, row + 1])))
            spin(300_000)
        }
        var first: CBv2RequestTiming?
        for (index, stream) in streams.enumerated() {
            let collected = await cbv2SchedCollect(stream)
            if index == 0 { first = collected.usage?.timing }
        }
        let timing = try XCTUnwrap(first)
        XCTAssertLessThan(timing.admittedNanos, 4_000_000, "admitted \(timing.admittedNanos) ns")
        XCTAssertLessThan(engine.loopForTesting.idleKickJoinCountForTesting, 11)
        await engine.shutdown()
    }

    /// After coalesced bursts, one live recheck chain remains (the fire rate
    /// over a quiet window matches one 20 ms timer, not two).
    func testCoalescedBurstsKeepOneStepChain() async throws {
        let engine = try engine(kicks: true, idleInterval: 0.02, coalesce: true)
        for burst in 0 ..< 3 {
            try await Task.sleep(nanoseconds: 150_000_000)
            var streams: [AsyncStream<CBv2Event>] = []
            for row in 0 ..< 4 {
                streams.append(
                    try engine.submit(
                        request(UInt64(460 + burst * 4 + row), prompt: [8, 2, row + 1])))
                spin(100_000)
            }
            for stream in streams { _ = await cbv2SchedCollect(stream) }
        }
        try await Task.sleep(nanoseconds: 100_000_000)
        let before = engine.loopForTesting.idleRecheckFireCountForTesting
        try await Task.sleep(nanoseconds: 600_000_000)
        let fires = engine.loopForTesting.idleRecheckFireCountForTesting - before
        XCTAssertGreaterThan(fires, 5)
        XCTAssertLessThan(fires, 45, "more than one idle recheck chain is live")
        await engine.shutdown()
    }

    /// Universal default: a model that does not conform to `CBv2IdleWakeModel`
    /// gets `idleWake == true`, `idleWakeLongBackoff == true`, and
    /// `idleWakeCoalesce == false`, and wakes immediately on a 10 s idle timer.
    func testNonConformingModelDefaultsToUniversalIdleWakeWithoutCoalesce() async throws {
        let model = CBv2PlainNonConformingModel()
        let kinds = model.inner.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 1 << 24, dtype: .bfloat16, maxPrefillChunk: 8,
                segmentSizeBytes: 1 << 18))
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: 0x4B1D),
            schedulerConfig: .init(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 8, maxWaiting: 32, enablePrefixCache: false),
            loopConfig: CBv2EngineLoopConfig(idleRecheckInterval: 10))
        XCTAssertTrue(engine.loopForTesting.idleWakeForTesting)
        XCTAssertTrue(engine.loopForTesting.idleWakeLongBackoffForTesting)
        XCTAssertFalse(engine.loopForTesting.idleWakeCoalesceForTesting)
        try await Task.sleep(nanoseconds: 300_000_000)
        let start = Date()
        let collected = await cbv2SchedCollect(
            try engine.submit(request(500, prompt: [3, 1, 4, 1, 5])), timeoutSeconds: 8)
        XCTAssertNotNil(collected.finishReason)
        XCTAssertEqual(collected.tokens.count, 6)
        XCTAssertLessThan(Date().timeIntervalSince(start), 3)
        XCTAssertGreaterThanOrEqual(engine.loopForTesting.enqueueKickCountForTesting, 1)
        await engine.shutdown()
    }

    /// Rejected first-token deadline admissions must NOT phantom-kick an idle
    /// engine; only an accepted admission wakes the idle loop directly.
    func testRejectedDeadlineAdmissionDoesNotPhantomKickIdleEngine() async throws {
        let engine = try engine(kicks: true, idleInterval: 10, maxConcurrentPartialPrefills: 1)
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertEqual(engine.loopForTesting.enqueueKickCountForTesting, 0)
        let unreachable = CBv2FirstTokenDeadlineAdmission(
            deadline: ContinuousClock.now.advanced(by: .milliseconds(-10)),
            conservativePrefillTokensPerSecond: 100,
            conservativeDecodeTokensPerSecond: 100)
        let rejected = try await engine.submit(
            request(510, prompt: [1, 2, 3, 4]), firstTokenDeadline: unreachable)
        guard case .deadlineUnreachable = rejected else {
            await engine.shutdown()
            return XCTFail("expected deadlineUnreachable, got \(rejected)")
        }
        XCTAssertEqual(
            engine.loopForTesting.enqueueKickCountForTesting, 0,
            "rejected deadline admission must not phantom-kick an idle loop")
        let reachable = CBv2FirstTokenDeadlineAdmission(
            deadline: ContinuousClock.now.advanced(by: .seconds(5)),
            conservativePrefillTokensPerSecond: 100,
            conservativeDecodeTokensPerSecond: 100)
        let start = Date()
        let admitted = try await engine.submit(
            request(511, prompt: [1, 2, 3, 4]), firstTokenDeadline: reachable)
        guard case .admitted(let stream, _, _, _) = admitted else {
            await engine.shutdown()
            return XCTFail("expected admitted, got \(admitted)")
        }
        let collected = await cbv2SchedCollect(stream, timeoutSeconds: 8)
        XCTAssertEqual(collected.tokens.count, 6)
        XCTAssertLessThan(Date().timeIntervalSince(start), 3)
        XCTAssertEqual(engine.loopForTesting.enqueueKickCountForTesting, 1)
        await engine.shutdown()
    }
}
