import Foundation
import MLX
import Testing

@testable import MLXLMCommon

private final class T4MLXV2ContinuityChunkGridModel: CompleteCheckpointFixtureModel {
    override var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = super.cbv2Capabilities
        capabilities.alignsRecurrentCheckpointsToPrefillChunks = true
        return capabilities
    }
}

private final class T4MLXV2ContinuityFixedGridModel: CompleteCheckpointFixtureModel {
    override var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = super.cbv2Capabilities
        capabilities.requiresFixedPrefillChunkGrid = true
        return capabilities
    }
}

extension T4MLXPrefixCacheV2Tests {
    private func makeHybridEngine(
        _ model: CompleteCheckpointFixtureModel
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
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: scheduler, admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 8 << 20, maximumEntries: 8, maximumCheckpointsPerRequest: 2,
                modelID: "tiny-qwen", promptContractID: "same-template", buildID: "same-build"))
        return (engine, backend)
    }

    private func request(
        _ id: UInt64, prompt: [Int], maxTokens: Int, salt: String? = "tenant"
    ) -> CBv2Request {
        CBv2Request(
            id: .init(id), promptTokens: prompt, maxTokens: maxTokens, cacheSalt: salt)
    }

    private func coldRun(
        _ model: CompleteCheckpointFixtureModel, prompt: [Int], maxTokens: Int
    ) async throws -> [Int] {
        let (engine, _) = makeHybridEngine(model)
        let result = await cbv2SchedCollect(
            try engine.submit(request(900, prompt: prompt, maxTokens: maxTokens)))
        await engine.shutdown()
        try #require(result.finishReason == .length)
        return result.tokens
    }

    private func basePrompt() -> [Int] {
        (0 ..< (chunk + 5)).map { ($0 * 5) % 7 + 1 }
    }

    // MARK: Single growing turn

    @Test func testPromptEndFlagOnReusesPastChunkWithTokenParity() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let cold = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: growing, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, true)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            Issue.record("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        #expect(donor.finishReason == .length)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        #expect(published, "donor must publish to the hybrid bank")

        let warm = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        #expect(warm.finishReason == .length)
        #expect(warm.tokens == cold, "prompt-end reuse must preserve greedy tokens")
        let usage = try #require(warm.usage)
        #expect(usage.prefixCacheOutcome == .hit)
        #expect(usage.prefixCacheTier == .resident)
        #expect(
            usage.prefixCacheMatchedTokens > chunk,
            "enabled prompt-end capture must reuse the unaligned donor prompt end")
        #expect(usage.prefixCacheMatchedTokens == chunk + 5)
        #expect(usage.prefixCachePrefillTokensSaved > chunk)
        #expect(usage.prefixCachePrefillTokensSaved == usage.prefixCacheMatchedTokens)
        #expect(usage.prefixCacheHitTokens == usage.prefixCachePrefillTokensSaved)
        await engine.shutdown()
    }

    @Test func testPromptEndFlagOffStaysChunkBoundWithTokenParity() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let cold = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: growing, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, false)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            Issue.record("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        #expect(donor.finishReason == .length)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        #expect(published)

        let warm = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        #expect(warm.finishReason == .length)
        #expect(warm.tokens == cold)
        let usage = try #require(warm.usage)
        #expect(usage.prefixCacheOutcome == .hit)
        #expect(usage.prefixCacheTier == .resident)
        #expect(usage.prefixCacheMatchedTokens > 0)
        #expect(usage.prefixCacheMatchedTokens <= chunk)
        #expect(usage.prefixCachePrefillTokensSaved <= chunk)
        await engine.shutdown()
    }

    @Test func testPromptEndFlagOnChunkGridModelStaysChunkBoundWithTokenParity() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let cold = try await coldRun(
            T4MLXV2ContinuityChunkGridModel(), prompt: growing, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, true)
        let (engine, _) = makeHybridEngine(T4MLXV2ContinuityChunkGridModel())
        guard let bank = engine.hybridPrefixCache else {
            Issue.record("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        #expect(donor.finishReason == .length)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        #expect(published)

        let warm = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        #expect(warm.finishReason == .length)
        #expect(warm.tokens == cold)
        let usage = try #require(warm.usage)
        #expect(usage.prefixCacheOutcome == .hit)
        #expect(usage.prefixCacheTier == .resident)
        #expect(
            usage.prefixCacheMatchedTokens == chunk,
            "chunk-grid models never restore a prompt-end sub-block even with the flag on")
        #expect(usage.prefixCachePrefillTokensSaved == chunk)
        await engine.shutdown()
    }

    @Test func testPromptEndFlagOnFixedGridModelStaysChunkBoundWithTokenParity() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let cold = try await coldRun(
            T4MLXV2ContinuityFixedGridModel(), prompt: growing, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, true)
        let (engine, _) = makeHybridEngine(T4MLXV2ContinuityFixedGridModel())
        guard let bank = engine.hybridPrefixCache else {
            Issue.record("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        #expect(donor.finishReason == .length)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        #expect(published)

        let warm = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        #expect(warm.finishReason == .length)
        #expect(warm.tokens == cold)
        let usage = try #require(warm.usage)
        #expect(usage.prefixCacheOutcome == .hit)
        #expect(usage.prefixCacheTier == .resident)
        #expect(
            usage.prefixCacheMatchedTokens == chunk,
            "requiresFixedPrefillChunkGrid models refuse prompt-end sub-blocks like chunkGrid")
        #expect(usage.prefixCachePrefillTokensSaved == chunk)
        await engine.shutdown()
    }

    // MARK: Multi-turn / second growth

    @Test func testSecondGrowthTurnFlagOnReusesPriorPromptWithTokenParity() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let further = growing + [6, 7, 8]
        let coldGrowing = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: growing, maxTokens: 2)
        let coldFurther = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: further, maxTokens: 2)

        let hasher = CBv2BlockHasher(
            blockSize: 4, promptContractID: "same-template", scopeID: "tenant")
        let baseHashes = hasher.chainHashes(tokens: base)
        let growingHashes = hasher.chainHashes(tokens: growing)
        let furtherHashes = hasher.chainHashes(tokens: further)
        #expect(Array(growingHashes.prefix(baseHashes.count)) == baseHashes)
        #expect(Array(furtherHashes.prefix(growingHashes.count)) == growingHashes)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, true)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            Issue.record("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        #expect(donor.finishReason == .length)
        let donorPublished = await cbv2SchedWait { bank.stats.entries >= 1 }
        #expect(donorPublished)

        let firstGrowth = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        #expect(firstGrowth.finishReason == .length)
        #expect(firstGrowth.tokens == coldGrowing)
        let firstUsage = try #require(firstGrowth.usage)
        #expect(firstUsage.prefixCacheOutcome == .hit)
        #expect(firstUsage.prefixCacheMatchedTokens == chunk + 5)
        #expect(firstUsage.prefixCachePrefillTokensSaved > chunk)

        let chunkLimit = chunk
        let growthPublished = await cbv2SchedWait {
            bank.candidate(
                tokens: further, cacheSalt: "tenant", maximumChunkSize: chunkLimit)?
                .matchedTokens == growing.count
        }
        #expect(
            growthPublished,
            "the growing turn must publish its prompt-end checkpoint for the next turn")

        let secondGrowth = await cbv2SchedCollect(
            try engine.submit(request(3, prompt: further, maxTokens: 2)))
        #expect(secondGrowth.finishReason == .length)
        #expect(secondGrowth.tokens == coldFurther)
        let secondUsage = try #require(secondGrowth.usage)
        #expect(secondUsage.prefixCacheOutcome == .hit)
        #expect(secondUsage.prefixCacheTier == .resident)
        #expect(
            secondUsage.prefixCacheMatchedTokens == growing.count,
            "second growth must serve the full previous prompt")
        #expect(secondUsage.prefixCachePrefillTokensSaved == growing.count)
        #expect(secondUsage.prefixCacheHitTokens == secondUsage.prefixCachePrefillTokensSaved)
        await engine.shutdown()
    }

    @Test func testSecondGrowthTurnFlagOffParentPathUnchanged() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let further = growing + [6, 7, 8]
        let coldGrowing = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: growing, maxTokens: 2)
        let coldFurther = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: further, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, false)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            Issue.record("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        #expect(donor.finishReason == .length)
        let donorPublished = await cbv2SchedWait { bank.stats.entries >= 1 }
        #expect(donorPublished)

        let firstGrowth = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        #expect(firstGrowth.finishReason == .length)
        #expect(firstGrowth.tokens == coldGrowing)
        let firstUsage = try #require(firstGrowth.usage)
        #expect(firstUsage.prefixCacheOutcome == .hit)
        #expect(firstUsage.prefixCacheMatchedTokens <= chunk)
        #expect(firstUsage.prefixCachePrefillTokensSaved <= chunk)

        let secondGrowth = await cbv2SchedCollect(
            try engine.submit(request(3, prompt: further, maxTokens: 2)))
        #expect(secondGrowth.finishReason == .length)
        #expect(secondGrowth.tokens == coldFurther)
        let secondUsage = try #require(secondGrowth.usage)
        #expect(secondUsage.prefixCacheOutcome == .hit)
        #expect(secondUsage.prefixCacheMatchedTokens <= chunk)
        #expect(secondUsage.prefixCachePrefillTokensSaved <= chunk)
        await engine.shutdown()
    }
}
