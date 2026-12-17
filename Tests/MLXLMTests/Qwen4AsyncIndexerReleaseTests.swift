import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// `PagedLayerCache.clearQwen4IndexerState` with and without
/// `qwen4AsyncIndexerRelease` (`DARKBLOOM_QWEN4_ASYNC_INDEXER_RELEASE`): off, a
/// non-Qwen4 cache ends in exactly the protocol default's state and nothing is
/// handed off; on, the call clears the same fields at once and the arrays are
/// released on `CBv2Qwen4IndexerRelease`'s queue, which `drained()` waits for.
/// `CBv2RequestTiming.enqueueBacklogNanos` reports a held enqueue block.
@Suite("Qwen4 async indexer release", .serialized)
struct Qwen4AsyncIndexerReleaseTests {
    private func cache(qwen4: Bool) throws -> (PagedKVBackend, PagedLayerCache) {
        let kind =
            qwen4
            ? CBv2LayerKind(
                attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16,
                qwen4IndexerCompressRatio: 4)
            : CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: PagedKVPoolConfig(
                capacityBytes: 32 << 20, dtype: .bfloat16, segmentSizeBytes: 256 << 10))
        return (backend, try #require(backend.makeLayerCaches().first))
    }

    /// A side-state whose keys are a long lazy chain of slice updates.
    private func fill(_ cache: PagedLayerCache, steps: Int) {
        var keys = MLXArray.zeros([1, steps + 8, 128], dtype: .bfloat16)
        let one = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        for step in 0 ..< steps { keys[0..., step ..< step + 1, 0...] = one }
        cache.qwen4IndexKeys = keys
        cache.qwen4IndexPositionIds = MLXArray((0 ..< steps + 8).map { Int32($0) })
            .reshaped(1, steps + 8)
        cache.qwen4IndexTokenCount = steps
        cache.qwen4PooledIndexKeys = MLXArray.zeros([1, 4, 128], dtype: .bfloat16)
        cache.qwen4PooledIndexBlocks = 4
    }

    private func isCleared(_ cache: PagedLayerCache) -> Bool {
        cache.qwen4IndexKeys == nil && cache.qwen4IndexTokenCount == nil
            && cache.qwen4IndexPositionIds == nil && cache.qwen4PooledIndexKeys == nil
            && cache.qwen4PooledIndexBlocks == 0
    }

    /// Flag off (every non-Qwen4 cache): the protocol default's assignments,
    /// nothing handed to the release queue.
    @Test func flagOffIsTheProtocolDefault() throws {
        let (_, plain) = try cache(qwen4: false)
        #expect(!plain.qwen4AsyncIndexerRelease)
        fill(plain, steps: 64)
        let before = CBv2Qwen4IndexerRelease.snapshot().handed
        plain.clearQwen4IndexerState()
        #expect(isCleared(plain))
        // Through the protocol, as the batch scope's release closure calls it.
        fill(plain, steps: 64)
        (plain as any CBv2Qwen4GatheredCache).clearQwen4IndexerState()
        #expect(isCleared(plain))
        #expect(CBv2Qwen4IndexerRelease.snapshot().handed == before)
    }

    /// Flag on: the same cleared state, returned without freeing the chain on
    /// the caller's thread; the queue releases it, and `drained()` waits for it.
    @Test func flagOnHandsTheArraysOffAndDrains() async throws {
        let (_, qwen4) = try cache(qwen4: true)
        qwen4.qwen4AsyncIndexerRelease = true
        fill(qwen4, steps: 1_500)
        let before = CBv2Qwen4IndexerRelease.snapshot()
        let start = DispatchTime.now().uptimeNanoseconds
        qwen4.clearQwen4IndexerState()
        let elapsed = DispatchTime.now().uptimeNanoseconds - start
        #expect(isCleared(qwen4))
        #expect(elapsed < 5_000_000, "\(elapsed) ns on the caller's thread")
        #expect(CBv2Qwen4IndexerRelease.snapshot().handed == before.handed + 1)
        await CBv2Qwen4IndexerRelease.drained()
        #expect(CBv2Qwen4IndexerRelease.snapshot().released >= before.released + 1)
        // A cleared cache hands nothing more.
        qwen4.clearQwen4IndexerState()
        #expect(CBv2Qwen4IndexerRelease.snapshot().handed == before.handed + 1)
    }

    /// The enqueue backlog stamp: an enqueue block held 50 ms reports >= 40 ms.
    @Test func enqueueBacklogIsReported() async throws {
        let model = TinyTestModel.make(seed: 0xB4C, headDim: 64, fullAttentionOnly: true)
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
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: 0xB4C),
            schedulerConfig: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 8, maxWaiting: 4, enablePrefixCache: false))
        engine.loopForTesting.enqueueStartDelayForTesting = 0.05
        let request = CBv2Request(
            id: CBv2RequestID(1), promptTokens: [3, 1, 4, 1],
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 3,
            prefixCacheEnabled: false)
        let collected = await cbv2SchedCollect(try engine.submit(request))
        let timing = try #require(collected.usage?.timing)
        #expect(timing.enqueueBacklogNanos >= 40_000_000, "\(timing.enqueueBacklogNanos) ns")
        await engine.shutdown()
    }
}
