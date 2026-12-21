import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// ZDR / `memory_only` requests run with `prefixCacheEnabled == false` on a
/// slot without a private RAM-only tier. They must neither read any shared
/// prefix cache nor publish into one, on every cache tier.
final class T4MLXPrefixCacheZDRSnapshotTests: XCTestCase {
    private let blockSize = 8

    private func makeStack() -> (EngineV2, PrefixCacheV2, TinyTestModel) {
        let model = TinyTestModel.make(seed: 0x2D2, fullAttentionOnly: true)
        let cache = PrefixCacheV2(
            config: .init(blockSize: blockSize, promptContractID: "t4-zdr"))
        let engine = EngineV2(
            model: model,
            layerKinds: model.layerKinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 27)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: model.layerKinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 5),
            schedulerConfig: CBv2SchedulerConfig(
                maxBatchedTokensPerStep: 256, prefillChunkSize: 16, maxWaiting: 16,
                enablePrefixCache: true),
            prefixCache: cache)
        return (engine, cache, model)
    }

    private func request(
        _ id: UInt64, prompt: [Int], salt: String? = "tenant", enabled: Bool = true,
        memoryOnly: Bool = false
    ) -> CBv2Request {
        CBv2Request(
            id: .init(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 4,
            cacheSalt: salt, prefixCacheEnabled: enabled, memoryOnly: memoryOnly)
    }

    func testMemoryOnlyRequestSkipsSnapshotLookupAndDonation() async throws {
        let (engine, cache, model) = makeStack()
        let prompt = makePromptTokens(length: 24, seed: 4242)
        let zdrPrompt = makePromptTokens(length: 24, seed: 5151)

        let warm = await cbv2SchedCollect(try engine.submit(request(1, prompt: prompt)))
        XCTAssertEqual(warm.finishReason, .length)
        XCTAssertEqual(warm.usage?.prefixCacheHitTokens, 0)
        let donated = await cbv2SchedWait { cache.stats().entryCount >= 1 }
        XCTAssertTrue(donated)
        let before = cache.stats()

        // Same prompt and tenant scope as the warm entry, but cache-disabled:
        // must skip lookup (no hit, no miss, no pins) and produce cold output.
        let memoryOnlyHitAttempt = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: prompt, enabled: false)))
        XCTAssertEqual(memoryOnlyHitAttempt.finishReason, .length)
        XCTAssertEqual(memoryOnlyHitAttempt.usage?.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(memoryOnlyHitAttempt.usage?.prefixCacheHitTokens, 0)
        XCTAssertEqual(memoryOnlyHitAttempt.usage?.prefixCacheTier, nil)
        XCTAssertEqual(memoryOnlyHitAttempt.tokens, warm.tokens)
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(cache.stats(), before, "memory_only must not read or extend the entry")

        // Even with prefixCacheEnabled true, the explicit memoryOnly marker
        // must skip lookup and donation (conservative ZDR enforcement).
        let memoryOnlyFieldAttempt = await cbv2SchedCollect(
            try engine.submit(request(6, prompt: prompt, enabled: true, memoryOnly: true)))
        XCTAssertEqual(memoryOnlyFieldAttempt.finishReason, .length)
        XCTAssertEqual(memoryOnlyFieldAttempt.usage?.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(memoryOnlyFieldAttempt.usage?.prefixCacheHitTokens, 0)
        XCTAssertEqual(memoryOnlyFieldAttempt.tokens, warm.tokens)
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(cache.stats(), before, "memoryOnly field must not read or extend the entry")

        // A different prefix under a memory-only tenant must not be donated.
        let memoryOnlyDonor = await cbv2SchedCollect(
            try engine.submit(request(3, prompt: zdrPrompt, salt: "zdr-tenant", enabled: false)))
        XCTAssertEqual(memoryOnlyDonor.finishReason, .length)
        XCTAssertEqual(memoryOnlyDonor.usage?.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(memoryOnlyDonor.usage?.prefixCacheHitTokens, 0)
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(cache.stats().entryCount, before.entryCount)
        XCTAssertEqual(cache.bytesInUse, before.bytesInUse)
        XCTAssertNil(
            cache.lookup(
                tokens: zdrPrompt, layerKinds: model.layerKinds,
                cacheSalt: "zdr-tenant"))

        // Same prompt + scope with caching enabled is a clean miss (nothing was
        // written), matches the cache-off output, then donates normally.
        let firstCached = await cbv2SchedCollect(
            try engine.submit(request(4, prompt: zdrPrompt, salt: "zdr-tenant")))
        XCTAssertEqual(firstCached.usage?.prefixCacheOutcome, .miss)
        XCTAssertEqual(firstCached.usage?.prefixCacheHitTokens, 0)
        XCTAssertEqual(firstCached.tokens, memoryOnlyDonor.tokens)
        let secondDonated = await cbv2SchedWait {
            cache.stats().entryCount == before.entryCount + 1
        }
        XCTAssertTrue(secondDonated, "only the cache-enabled request donates")

        let secondCached = await cbv2SchedCollect(
            try engine.submit(request(5, prompt: zdrPrompt, salt: "zdr-tenant")))
        XCTAssertEqual(secondCached.usage?.prefixCacheOutcome, .hit)
        XCTAssertGreaterThan(secondCached.usage?.prefixCacheHitTokens ?? 0, 0)
        XCTAssertEqual(secondCached.tokens, memoryOnlyDonor.tokens)
        await engine.shutdown()
    }

    func testRequireTenantSaltOverrideDisablesNilSaltRequestInEngine() async throws {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let (engine, cache, _) = makeStack()
        let prompt = makePromptTokens(length: 24, seed: 6464)
        let warm = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: prompt, salt: nil)))
        XCTAssertEqual(warm.finishReason, .length)
        let donated = await cbv2SchedWait { cache.stats().entryCount >= 1 }
        XCTAssertTrue(donated)
        let before = cache.stats()

        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        let skipped = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: prompt, salt: nil)))
        XCTAssertEqual(skipped.usage?.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(skipped.usage?.prefixCacheHitTokens, 0)
        XCTAssertEqual(skipped.tokens, warm.tokens)
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(cache.stats(), before, "nil-salt request must not read or extend entries")
        await engine.shutdown()
    }
}

/// Recurrent L1 RAM bank, durable L2 complete-checkpoint store, and staged L2
/// tickets must all refuse a cache-disabled (`memory_only`) request.
final class T4MLXPrefixCacheZDRHybridCompleteTests: XCTestCase {
    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    private func makeHybridCompleteEngine(
        store: CompleteCheckpointFixtureStore
    ) -> (EngineV2, CBv2ContiguousKVBackend) {
        final class DualTierCompleteFixtureModel: CompleteCheckpointFixtureModel {
            override var cbv2Capabilities: CBv2ModelCapabilities {
                var result = super.cbv2Capabilities
                result.dualTierCheckpoints = true
                return result
            }
        }
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 64 << 20, kvDType: .float32))
        let scheduler = CBv2SchedulerConfig(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
            prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true)
        let engine = EngineV2(
            model: DualTierCompleteFixtureModel(), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: scheduler, admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 8 << 20, maximumEntries: 8, maximumCheckpointsPerRequest: 2,
                modelID: "tiny-qwen", promptContractID: "same-template", buildID: "same-build"),
            completePrefixCache: store)
        return (engine, backend)
    }

    private func makeCompleteEngine(
        store: CompleteCheckpointFixtureStore
    ) -> (EngineV2, CBv2ContiguousKVBackend) {
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 64 << 20, kvDType: .float32))
        let scheduler = CBv2SchedulerConfig(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
            prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true)
        let engine = EngineV2(
            model: CompleteCheckpointFixtureModel(), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: scheduler, admissionConfig: .init(watermarkFraction: 0),
            completePrefixCache: store)
        return (engine, backend)
    }

    func testMemoryOnlyRequestNeverReadsOrPublishesHybridOrDurableCaches() async throws {
        let store = CompleteCheckpointFixtureStore()
        let (engine, backend) = makeHybridCompleteEngine(store: store)
        let prompt = Array(repeating: 1, count: 3 * chunk + 1)
        let donor = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(501), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                    prefixCacheReceiptID: .init(1501))))
        XCTAssertEqual(donor.finishReason, .length)
        let ready = await cbv2SchedWait {
            store.saved.count >= 1 && (engine.hybridPrefixCache?.stats.entries ?? 0) >= 1
        }
        XCTAssertTrue(ready)
        let savedBefore = store.saved.count
        let hybridBefore = try XCTUnwrap(engine.hybridPrefixCache?.stats)

        let memoryOnly = CBv2Request(
            id: .init(502), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
            prefixCacheEnabled: true, memoryOnly: true, prefixCacheReceiptID: .init(1502))
        XCTAssertNil(engine.residentPrefixCandidate(for: memoryOnly))
        let cold = await cbv2SchedCollect(try engine.submit(memoryOnly))
        XCTAssertEqual(cold.finishReason, .length)
        XCTAssertEqual(cold.usage?.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(cold.usage?.prefixCacheHitTokens, 0)
        XCTAssertEqual(cold.usage?.prefixCachePrefillTokensSaved, 0)
        XCTAssertEqual(cold.usage?.prefixCacheTier, nil)
        XCTAssertEqual(cold.tokens, donor.tokens, "cache-off must not change greedy tokens")
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(store.saved.count, savedBefore, "memory_only must not publish durable")
        XCTAssertEqual(
            engine.hybridPrefixCache?.stats, hybridBefore, "must not read/publish hybrid")
        let normalCandidate = engine.residentPrefixCandidate(
            for: CBv2Request(
                id: .init(503), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                prefixCacheEnabled: true))
        XCTAssertGreaterThan(normalCandidate?.matchedTokens ?? 0, 0)
        store.finishPublicationCallbacks(engine: engine)
        let drained = await cbv2SchedWait { backend.bytesReserved == 0 }
        XCTAssertTrue(drained)
        await engine.shutdown()
    }

    func testMemoryOnlyRequestLeavesStagedDurableTicketUnconsumed() async throws {
        let store = CompleteCheckpointFixtureStore()
        let (donorEngine, _) = makeCompleteEngine(store: store)
        let prompt = Array(repeating: 1, count: 3 * chunk + 1)
        let donor = await cbv2SchedCollect(
            try donorEngine.submit(
                CBv2Request(
                    id: .init(601), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                    prefixCacheReceiptID: .init(2601))))
        XCTAssertEqual(donor.finishReason, .length)
        let saved = await cbv2SchedWait { !store.saved.isEmpty }
        XCTAssertTrue(saved)
        store.finishPublicationCallbacks(engine: donorEngine)
        XCTAssertFalse(store.saved.isEmpty)
        await donorEngine.shutdown()

        let (warmEngine, _) = makeCompleteEngine(store: store)
        let memoryOnly = CBv2Request(
            id: .init(602), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
            prefixCacheEnabled: true, memoryOnly: true, prefixCacheReceiptID: .init(2602))
        let stagingRequest = CBv2Request(
            id: .init(604), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
            prefixCacheEnabled: true, prefixCacheReceiptID: .init(2602))
        // The provider staging/plan path itself refuses a memory-only request.
        XCTAssertThrowsError(try store.stage(engine: warmEngine, request: memoryOnly))
        // Simulate a staged L2 ticket already present under this receipt.
        XCTAssertTrue(try store.stage(engine: warmEngine, request: stagingRequest))
        let cold = await cbv2SchedCollect(try warmEngine.submit(memoryOnly))
        XCTAssertEqual(cold.finishReason, .length)
        XCTAssertEqual(cold.usage?.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(cold.usage?.prefixCacheHitTokens, 0)
        XCTAssertEqual(cold.usage?.prefixCachePrefillTokensSaved, 0)
        XCTAssertEqual(cold.tokens, donor.tokens)

        // The cache-enabled request with the same receipt can still consume the
        // staged ticket: the memory-only request never read it.
        let warm = await cbv2SchedCollect(
            try warmEngine.submit(
                CBv2Request(
                    id: .init(603), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                    prefixCacheEnabled: true, prefixCacheReceiptID: .init(2602))))
        XCTAssertEqual(warm.finishReason, .length)
        XCTAssertEqual(warm.usage?.prefixCacheOutcome, .hit)
        XCTAssertEqual(warm.usage?.prefixCacheTier, .snapshot)
        XCTAssertGreaterThan(warm.usage?.prefixCachePrefillTokensSaved ?? 0, 0)
        XCTAssertEqual(warm.tokens, donor.tokens)
        store.finishPublicationCallbacks(engine: warmEngine)
        await warmEngine.shutdown()
    }
}
