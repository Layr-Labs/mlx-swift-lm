import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

private final class T4MLXV2ContinuityChunkGridModel: CompleteCheckpointFixtureModel {
    override var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = super.cbv2Capabilities
        capabilities.alignsRecurrentCheckpointsToPrefillChunks = true
        return capabilities
    }
}

final class T4MLXPrefixCacheV2ContinuityTests: XCTestCase {
    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    override func setUp() {
        super.setUp()
        CBv2PrefixFeatureFlags.resetTestingOverrides()
    }

    override func tearDown() {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        super.tearDown()
    }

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
        XCTAssertEqual(result.finishReason, .length)
        await engine.shutdown()
        return result.tokens
    }

    private func basePrompt() -> [Int] {
        (0 ..< (chunk + 5)).map { ($0 * 5) % 7 + 1 }
    }

    // MARK: Single growing turn

    func testPromptEndFlagOnReusesPastChunkWithTokenParity() async throws {
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let cold = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: growing, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, true)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            XCTFail("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        XCTAssertEqual(donor.finishReason, .length)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        XCTAssertTrue(published, "donor must publish to the hybrid bank")

        let warm = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        XCTAssertEqual(warm.finishReason, .length)
        XCTAssertEqual(warm.tokens, cold, "prompt-end reuse must preserve greedy tokens")
        let usage = try XCTUnwrap(warm.usage)
        XCTAssertEqual(usage.prefixCacheOutcome, .hit)
        XCTAssertEqual(usage.prefixCacheTier, .resident)
        XCTAssertGreaterThan(
            usage.prefixCacheMatchedTokens, chunk,
            "enabled prompt-end capture must reuse the unaligned donor prompt end")
        XCTAssertEqual(usage.prefixCacheMatchedTokens, chunk + 5)
        XCTAssertGreaterThan(usage.prefixCachePrefillTokensSaved, chunk)
        XCTAssertEqual(usage.prefixCachePrefillTokensSaved, usage.prefixCacheMatchedTokens)
        XCTAssertEqual(usage.prefixCacheHitTokens, usage.prefixCachePrefillTokensSaved)
        await engine.shutdown()
    }

    func testPromptEndFlagOffStaysChunkBoundWithTokenParity() async throws {
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let cold = try await coldRun(
            CompleteCheckpointFixtureModel(), prompt: growing, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, false)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            XCTFail("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        XCTAssertEqual(donor.finishReason, .length)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        XCTAssertTrue(published)

        let warm = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        XCTAssertEqual(warm.finishReason, .length)
        XCTAssertEqual(warm.tokens, cold)
        let usage = try XCTUnwrap(warm.usage)
        XCTAssertEqual(usage.prefixCacheOutcome, .hit)
        XCTAssertEqual(usage.prefixCacheTier, .resident)
        XCTAssertGreaterThan(usage.prefixCacheMatchedTokens, 0)
        XCTAssertLessThanOrEqual(usage.prefixCacheMatchedTokens, chunk)
        XCTAssertLessThanOrEqual(usage.prefixCachePrefillTokensSaved, chunk)
        await engine.shutdown()
    }

    func testPromptEndFlagOnChunkGridModelStaysChunkBoundWithTokenParity() async throws {
        let base = basePrompt()
        let growing = base + [3, 4, 5]
        let cold = try await coldRun(
            T4MLXV2ContinuityChunkGridModel(), prompt: growing, maxTokens: 2)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, true)
        let (engine, _) = makeHybridEngine(T4MLXV2ContinuityChunkGridModel())
        guard let bank = engine.hybridPrefixCache else {
            XCTFail("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        XCTAssertEqual(donor.finishReason, .length)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        XCTAssertTrue(published)

        let warm = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        XCTAssertEqual(warm.finishReason, .length)
        XCTAssertEqual(warm.tokens, cold)
        let usage = try XCTUnwrap(warm.usage)
        XCTAssertEqual(usage.prefixCacheOutcome, .hit)
        XCTAssertEqual(usage.prefixCacheTier, .resident)
        XCTAssertEqual(
            usage.prefixCacheMatchedTokens, chunk,
            "chunk-grid models never restore a prompt-end sub-block even with the flag on")
        XCTAssertEqual(usage.prefixCachePrefillTokensSaved, chunk)
        await engine.shutdown()
    }

    // MARK: Multi-turn / second growth

    func testSecondGrowthTurnFlagOnReusesPriorPromptWithTokenParity() async throws {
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
        XCTAssertEqual(Array(growingHashes.prefix(baseHashes.count)), baseHashes)
        XCTAssertEqual(Array(furtherHashes.prefix(growingHashes.count)), growingHashes)

        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, true)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            XCTFail("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        XCTAssertEqual(donor.finishReason, .length)
        let donorPublished = await cbv2SchedWait { bank.stats.entries >= 1 }
        XCTAssertTrue(donorPublished)

        let firstGrowth = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        XCTAssertEqual(firstGrowth.finishReason, .length)
        XCTAssertEqual(firstGrowth.tokens, coldGrowing)
        let firstUsage = try XCTUnwrap(firstGrowth.usage)
        XCTAssertEqual(firstUsage.prefixCacheOutcome, .hit)
        XCTAssertEqual(firstUsage.prefixCacheMatchedTokens, chunk + 5)
        XCTAssertGreaterThan(firstUsage.prefixCachePrefillTokensSaved, chunk)

        let chunkLimit = chunk
        let growthPublished = await cbv2SchedWait {
            bank.candidate(
                tokens: further, cacheSalt: "tenant", maximumChunkSize: chunkLimit)?
                .matchedTokens == growing.count
        }
        XCTAssertTrue(
            growthPublished,
            "the growing turn must publish its prompt-end checkpoint for the next turn")

        let secondGrowth = await cbv2SchedCollect(
            try engine.submit(request(3, prompt: further, maxTokens: 2)))
        XCTAssertEqual(secondGrowth.finishReason, .length)
        XCTAssertEqual(secondGrowth.tokens, coldFurther)
        let secondUsage = try XCTUnwrap(secondGrowth.usage)
        XCTAssertEqual(secondUsage.prefixCacheOutcome, .hit)
        XCTAssertEqual(secondUsage.prefixCacheTier, .resident)
        XCTAssertEqual(
            secondUsage.prefixCacheMatchedTokens, growing.count,
            "second growth must serve the full previous prompt")
        XCTAssertEqual(
            secondUsage.prefixCachePrefillTokensSaved, growing.count)
        XCTAssertEqual(secondUsage.prefixCacheHitTokens, secondUsage.prefixCachePrefillTokensSaved)
        await engine.shutdown()
    }

    func testSecondGrowthTurnFlagOffParentPathUnchanged() async throws {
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
            XCTFail("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let donor = await cbv2SchedCollect(
            try engine.submit(request(1, prompt: base, maxTokens: 1)))
        XCTAssertEqual(donor.finishReason, .length)
        let donorPublished = await cbv2SchedWait { bank.stats.entries >= 1 }
        XCTAssertTrue(donorPublished)

        let firstGrowth = await cbv2SchedCollect(
            try engine.submit(request(2, prompt: growing, maxTokens: 2)))
        XCTAssertEqual(firstGrowth.finishReason, .length)
        XCTAssertEqual(firstGrowth.tokens, coldGrowing)
        let firstUsage = try XCTUnwrap(firstGrowth.usage)
        XCTAssertEqual(firstUsage.prefixCacheOutcome, .hit)
        XCTAssertLessThanOrEqual(firstUsage.prefixCacheMatchedTokens, chunk)
        XCTAssertLessThanOrEqual(firstUsage.prefixCachePrefillTokensSaved, chunk)

        let secondGrowth = await cbv2SchedCollect(
            try engine.submit(request(3, prompt: further, maxTokens: 2)))
        XCTAssertEqual(secondGrowth.finishReason, .length)
        XCTAssertEqual(secondGrowth.tokens, coldFurther)
        let secondUsage = try XCTUnwrap(secondGrowth.usage)
        XCTAssertEqual(secondUsage.prefixCacheOutcome, .hit)
        XCTAssertLessThanOrEqual(secondUsage.prefixCacheMatchedTokens, chunk)
        XCTAssertLessThanOrEqual(secondUsage.prefixCachePrefillTokensSaved, chunk)
        await engine.shutdown()
    }
}
