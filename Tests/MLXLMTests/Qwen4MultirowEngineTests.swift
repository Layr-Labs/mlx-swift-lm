import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Exact multirow serving of a native miniature `qwen4_moe` target through
/// EngineV2 on a segmented paged backend: concurrent greedy requests (plain
/// decode and MTP cohorts) emit exactly the tokens each request emits alone.
final class Qwen4MultirowEngineTests: XCTestCase {
    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    override func setUpWithError() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
    }

    private func model(budget: Int = 16) -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe_text"
        c.hiddenSize = 64
        c.hiddenLayers = 2
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 64
        c.linearNumValueHeads = 2
        c.linearNumKeyHeads = 1
        c.linearKeyHeadDim = 64
        c.linearValueHeadDim = 64
        c.vocabularySize = 64
        c.maxPositionEmbeddings = 512
        c.fullAttentionInterval = 2
        c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 64
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 32
        c.indexerBudget = budget
        c.indexerCompressRatio = 4
        c.numExperts = 4
        c.numExpertsPerTok = 2
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        MLXRandom.seed(8317)
        let model = Qwen4ExpTextModel(c)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    private func engine(target: Qwen4ExpTextModel, rows: Int, mtp: Bool) throws -> EngineV2 {
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 256 << 20, maxPrefillChunk: chunk, nominalMaxSequenceLength: 512,
                segmentSizeBytes: 64 << 10, layerDTypes: observed.layerDTypes))
        let assistant =
            try mtp
            ? Qwen4ExpInlineMTPAssistant(
                configuration: target.configuration, blockSize: 3, target: target,
                verificationMode: .rectangular) : nil
        if let assistant { eval(assistant) }
        return EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: rows, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 8, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: assistant,
            mtpConfig: .init(
                enabled: mtp, maxDraftTokens: 2, fixedDraftTokens: mtp ? 2 : nil,
                verificationMode: .rectangular))
    }

    private func requests() -> [CBv2Request] {
        [9, 23, 40, 70].enumerated().map { index, length in
            CBv2Request(
                id: .init(UInt64(900 + index)),
                promptTokens: (0 ..< length).map { 1 + ($0 * (7 + 2 * index) + index) % 61 },
                sampling: .init(temperature: 0), maxTokens: 14)
        }
    }

    /// `budget` 16 puts every prompt but the first past the QSA budget (per-row
    /// sparse attention); 256 keeps every row dense (shared rotary/index
    /// math, one paged bank call with shared K/V transfers).
    private func check(mtp: Bool, budget: Int = 16) async throws {
        XCTAssertTrue(Qwen4ExpMultirow.isEnabled(modelType: "qwen4_moe_text"))
        let target = model(budget: budget)
        XCTAssertEqual(target.cbv2Qwen4MaximumBatchRows, Qwen4ExpMultirow.maximumRows)
        XCTAssertTrue(target.cbv2Qwen4BatchesByDefault)
        let alone = try engine(target: target, rows: 1, mtp: mtp)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests() {
            let out = await cbv2SchedCollect(try alone.submit(request), timeoutSeconds: 60)
            XCTAssertEqual(out.finishReason, .length)
            expected[request.id] = out.tokens
        }
        await alone.shutdown()

        Qwen4ExpBatchedQSAInvocation.reset()
        let draftsBefore = Qwen4ExpMTPCohortDraftInvocation.snapshot().calls
        let sharedBefore = PagedSharedRowTransfersInvocation.snapshot().calls
        let together = try engine(target: target, rows: 4, mtp: mtp)
        let streams = try requests().map { (id: $0.id, stream: try together.submit($0)) }
        var actual: [CBv2RequestID: [Int]] = [:]
        await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
            for item in streams {
                group.addTask { (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60)) }
            }
            for await (id, out) in group {
                XCTAssertEqual(out.finishReason, .length, "\(id)")
                actual[id] = out.tokens
            }
        }
        for request in requests() {
            XCTAssertEqual(actual[request.id], expected[request.id], "mtp=\(mtp) \(request.id)")
        }
        XCTAssertGreaterThanOrEqual(Qwen4ExpBatchedQSAInvocation.snapshot().maximumBatch, 2)
        if budget > 128 {
            XCTAssertGreaterThan(PagedSharedRowTransfersInvocation.snapshot().calls, sharedBefore)
        }
        if mtp {
            let metrics = try XCTUnwrap(together.mtpMetricsSnapshot())
            XCTAssertGreaterThan(metrics.draftedTokens, 0)
            XCTAssertGreaterThan(Qwen4ExpMTPCohortDraftInvocation.snapshot().calls, draftsBefore)
        }
        await together.shutdown()
    }

    func testConcurrentPlainRowsMatchRowsAlone() async throws {
        try await check(mtp: false)
    }

    func testConcurrentMTPCohortRowsMatchRowsAlone() async throws {
        try await check(mtp: true)
    }

    func testConcurrentDensePlainRowsMatchRowsAlone() async throws {
        try await check(mtp: false, budget: 256)
    }

    func testConcurrentDenseMTPCohortRowsMatchRowsAlone() async throws {
        try await check(mtp: true, budget: 256)
    }
}
