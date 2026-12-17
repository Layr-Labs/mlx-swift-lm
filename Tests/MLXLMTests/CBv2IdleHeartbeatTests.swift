import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// `EngineV2.setIdleResidencyHeartbeat`: off by default; once set, one tiny
/// evaluation per interval of continuous idle, none while requests run (a step
/// restarts the clock), none after it is turned off or the engine shuts down;
/// intervals below 100 ms are raised to 100 ms; tokens are unchanged. Timing
/// bounds are loose (the engine runs on its own queue).
@Suite("CBv2 idle residency heartbeat", .serialized)
struct CBv2IdleHeartbeatTests {
    private func engine(seed: UInt64) throws -> EngineV2 {
        let model = TinyTestModel.make(seed: seed, headDim: 64, fullAttentionOnly: true)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        let kinds = model.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 1 << 24, dtype: .bfloat16, maxPrefillChunk: 8,
                segmentSizeBytes: 1 << 18))
        return EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: seed),
            schedulerConfig: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 8, maxWaiting: 4, enablePrefixCache: false))
    }

    private func request(_ id: UInt64, tokens: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: [3, 1, 4, 1, 5, 9, 2, 6],
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: tokens,
            prefixCacheEnabled: false)
    }

    private func sleep(milliseconds: UInt64) async throws {
        try await Task.sleep(nanoseconds: milliseconds * 1_000_000)
    }

    @Test func offByDefaultThenEveryIntervalOfIdle() async throws {
        let engine = try engine(seed: 0x4EA1)
        try await sleep(milliseconds: 300)
        #expect(engine.loopForTesting.idleHeartbeatCountForTesting == 0)
        engine.setIdleResidencyHeartbeat(interval: .milliseconds(100))
        try await sleep(milliseconds: 560)
        let idle = engine.loopForTesting.idleHeartbeatCountForTesting
        #expect(idle >= 3 && idle <= 6, "\(idle) heartbeats in ~560 ms at 100 ms")
        // Off again: no more.
        engine.setIdleResidencyHeartbeat(interval: nil)
        try await sleep(milliseconds: 50)
        let stopped = engine.loopForTesting.idleHeartbeatCountForTesting
        try await sleep(milliseconds: 350)
        #expect(engine.loopForTesting.idleHeartbeatCountForTesting == stopped)
        await engine.shutdown()
    }

    /// Requests running back to back keep the engine busy: no heartbeat while
    /// they run; the first one comes an interval after the last step.
    @Test func noHeartbeatWhileWorking() async throws {
        let engine = try engine(seed: 0x4EA2)
        engine.setIdleResidencyHeartbeat(interval: .milliseconds(150))
        try await sleep(milliseconds: 20)
        let before = engine.loopForTesting.idleHeartbeatCountForTesting
        for id in 0 ..< 3 {
            _ = await cbv2SchedCollect(try engine.submit(request(UInt64(10 + id), tokens: 24)))
        }
        let afterWork = engine.loopForTesting.idleHeartbeatCountForTesting
        // At most one from the gaps between the three requests' collection.
        #expect(afterWork - before <= 1, "\(afterWork - before) heartbeats during work")
        try await sleep(milliseconds: 400)
        #expect(engine.loopForTesting.idleHeartbeatCountForTesting > afterWork)
        await engine.shutdown()
    }

    /// Below 100 ms is raised to 100 ms; shutdown stops it and completes.
    @Test func clampedAndStoppedByShutdown() async throws {
        let engine = try engine(seed: 0x4EA3)
        engine.setIdleResidencyHeartbeat(interval: .milliseconds(5))
        try await sleep(milliseconds: 330)
        let count = engine.loopForTesting.idleHeartbeatCountForTesting
        #expect(count >= 1 && count <= 4, "\(count) heartbeats in ~330 ms at a 100 ms floor")
        await engine.shutdown()
    }

    /// The same greedy tokens with the heartbeat on (ticking between requests)
    /// and off.
    @Test func tokensUnchanged() async throws {
        var results: [[[Int]]] = []
        for on in [true, false] {
            let engine = try engine(seed: 0x4EA4)
            if on { engine.setIdleResidencyHeartbeat(interval: .milliseconds(100)) }
            var tokens: [[Int]] = []
            for id in 0 ..< 3 {
                try await sleep(milliseconds: 130)
                tokens.append(
                    await cbv2SchedCollect(try engine.submit(request(UInt64(40 + id), tokens: 12)))
                        .tokens)
            }
            if on { #expect(engine.loopForTesting.idleHeartbeatCountForTesting >= 2) }
            await engine.shutdown()
            results.append(tokens)
        }
        #expect(results[0] == results[1])
    }
}
