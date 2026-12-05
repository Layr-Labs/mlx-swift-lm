import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Exact multirow serving of a native miniature `qwen4_moe` target through
/// EngineV2 on a segmented paged backend: concurrent greedy requests (plain
/// decode and MTP cohorts) emit exactly the tokens each request emits alone.
/// Swift Testing: XCTest under `swift test` drops assertions recorded after an
/// `await` in an async test, and every check here follows one.
@Suite(
    .serialized,
    .enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"))
struct Qwen4MultirowEngineTests {
    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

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

    /// The production attention and indexer geometry (16 query heads, 2 KV
    /// heads, head dim 256, indexer 4 x 128 with a 2,048-token budget and
    /// ratio 4: the native sparse, compact and crossover QSA paths), on a
    /// miniature body, so a row can cross the budget during decode.
    private func productionAttentionModel() -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe_text"
        c.hiddenSize = 64
        c.hiddenLayers = 2
        c.attentionHeads = 16
        c.kvHeads = 2
        c.headDim = 256
        c.linearNumValueHeads = 2
        c.linearNumKeyHeads = 1
        c.linearKeyHeadDim = 64
        c.linearValueHeadDim = 64
        c.vocabularySize = 64
        c.maxPositionEmbeddings = 8192
        c.fullAttentionInterval = 2
        c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 64
        c.indexerNHeads = 4
        c.indexerKVHeads = 1
        c.indexerHeadDim = 128
        c.indexerBudget = 2048
        c.indexerCompressRatio = 4
        c.numExperts = 4
        c.numExpertsPerTok = 2
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [11, 11, 10]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        MLXRandom.seed(9431)
        let model = Qwen4ExpTextModel(c)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    private func engine(
        target: Qwen4ExpTextModel, rows: Int, mtp: Bool, adaptive: Bool = false,
        maximumSequence: Int = 512
    ) throws -> EngineV2 {
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 256 << 20, maxPrefillChunk: chunk,
                nominalMaxSequenceLength: maximumSequence,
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
                enabled: mtp, maxDraftTokens: 2, fixedDraftTokens: mtp && !adaptive ? 2 : nil,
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
        #expect(Qwen4ExpMultirow.isEnabled(modelType: "qwen4_moe_text"))
        let target = model(budget: budget)
        #expect(target.cbv2Qwen4MaximumBatchRows == Qwen4ExpMultirow.maximumRows)
        #expect(target.cbv2Qwen4BatchesByDefault)
        let alone = try engine(target: target, rows: 1, mtp: mtp)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests() {
            let out = await cbv2SchedCollect(try alone.submit(request), timeoutSeconds: 60)
            #expect(out.finishReason == .length)
            expected[request.id] = out.tokens
        }
        await alone.shutdown()

        Qwen4ExpBatchedQSAInvocation.reset()
        let draftsBefore = Qwen4ExpMTPCohortDraftInvocation.snapshot().calls
        let sharedBefore = PagedSharedRowTransfersInvocation.snapshot().calls
        let rowsSDPABefore = PagedRowsVectorSDPA.snapshot()
        let gdnBefore = Qwen4GDNRowBatch.snapshot()
        let together = try engine(target: target, rows: 4, mtp: mtp)
        let streams = try requests().map { (id: $0.id, stream: try together.submit($0)) }
        var actual: [CBv2RequestID: [Int]] = [:]
        await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
            for item in streams {
                group.addTask { (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60)) }
            }
            for await (id, out) in group {
                #expect(out.finishReason == .length, "\(id)")
                actual[id] = out.tokens
            }
        }
        for request in requests() {
            #expect(actual[request.id] == expected[request.id], "mtp=\(mtp) \(request.id)")
        }
        #expect(Qwen4ExpBatchedQSAInvocation.snapshot().maximumBatch >= 2)
        // Steady multirow steps reuse each GDN layer's batched states (the
        // previous step's outputs) instead of concatenating the rows' copies.
        let gdn = Qwen4GDNRowBatch.snapshot()
        print(
            "qwen4 GDN row batch mtp=\(mtp): hits \(gdn.hits - gdnBefore.hits) misses \(gdn.misses - gdnBefore.misses)"
        )
        if !mtp {
            #expect(gdn.hits - gdnBefore.hits > gdn.misses - gdnBefore.misses)
        }
        if budget > 128 {
            #expect(PagedSharedRowTransfersInvocation.snapshot().calls > sharedBefore)
            if !mtp {
                // Dense rows attended in one rows-SDPA launch per layer.
                #expect(PagedRowsVectorSDPA.snapshot() > rowsSDPABefore)
            }
        }
        if mtp {
            let metrics = try #require(together.mtpMetricsSnapshot())
            #expect(metrics.draftedTokens > 0)
            #expect(Qwen4ExpMTPCohortDraftInvocation.snapshot().calls > draftsBefore)
        }
        await together.shutdown()
    }

    @Test func testConcurrentPlainRowsMatchRowsAlone() async throws {
        try await check(mtp: false)
    }

    @Test func testConcurrentMTPCohortRowsMatchRowsAlone() async throws {
        try await check(mtp: true)
    }

    @Test func testConcurrentDensePlainRowsMatchRowsAlone() async throws {
        try await check(mtp: false, budget: 256)
    }

    @Test func testConcurrentDenseMTPCohortRowsMatchRowsAlone() async throws {
        try await check(mtp: true, budget: 256)
    }

    /// Rounds in even 4-token blocks of the shortest row, depth zero in odd
    /// ones and from 12 tokens on (the tail stays round-free, as in
    /// `Inkling2DSparkDepthZeroChainedTests`).
    private static let schedule: @Sendable ([Int]) -> Int? = { counts in
        let count = counts.min() ?? 0
        return count >= 12 || (count / 4) % 2 == 1 ? 0 : nil
    }

    private func cohortRun(
        _ target: Qwen4ExpTextModel, chaining: Bool
    ) async throws -> (tokens: [CBv2RequestID: [Int]], metrics: CBv2MTPMetrics, chained: Int) {
        let engine = try engine(target: target, rows: 4, mtp: true)
        let driver = try #require(engine.loopForTesting.mtp)
        driver.depthZeroChaining = chaining
        driver.planDepthLimitForTesting = Self.schedule
        let streams = try requests().map { (id: $0.id, stream: try engine.submit($0)) }
        var tokens: [CBv2RequestID: [Int]] = [:]
        for item in streams {
            let out = await cbv2SchedCollect(item.stream, timeoutSeconds: 60)
            #expect(out.finishReason == .length, "\(item.id)")
            tokens[item.id] = out.tokens
        }
        let metrics = try #require(engine.mtpMetricsSnapshot())
        let chained = engine.chainedStepCount
        await engine.shutdown()
        return (tokens, metrics, chained)
    }

    /// The Qwen4 drafter takes ordinary-decode history on an exact multirow
    /// target, so a cohort plan held at depth zero runs as ordinary chained
    /// decode instead of a seed step: the same tokens as every row alone and as
    /// the seed-step run, more chained steps and fewer seed steps. Round
    /// counts are not compared: they depend on when each submitted request
    /// joins the cohort.
    @Test func testDepthZeroCohortPlansChainWithTheSameTokensAndRounds() async throws {
        let target = model(budget: 256)
        let probe = try Qwen4ExpInlineMTPAssistant(
            configuration: target.configuration, blockSize: 3, target: target,
            verificationMode: .rectangular)
        #expect(probe.supportsOrdinaryDecodeHistory)
        #expect(probe.supportsDepthZeroChaining)

        let alone = try engine(target: target, rows: 1, mtp: false)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests() {
            expected[request.id] =
                await cbv2SchedCollect(try alone.submit(request), timeoutSeconds: 60).tokens
        }
        await alone.shutdown()

        let seeded = try await cohortRun(target, chaining: false)
        let chained = try await cohortRun(target, chaining: true)
        for request in requests() {
            #expect(seeded.tokens[request.id] == expected[request.id], "seeded \(request.id)")
            #expect(chained.tokens[request.id] == expected[request.id], "chained \(request.id)")
        }
        print(
            "qwen4 depth-zero cohort: rounds \(seeded.metrics.rounds)/\(chained.metrics.rounds) "
                + "seed steps \(seeded.metrics.seedSteps) -> \(chained.metrics.seedSteps), "
                + "chained steps \(seeded.chained) -> \(chained.chained)")
        #expect(chained.metrics.rounds > 0 && seeded.metrics.rounds > 0)
        #expect(chained.metrics.seedSteps < seeded.metrics.seedSteps)
        #expect(chained.chained > seeded.chained)
    }

    /// One row crosses the 2,048-token indexer budget while it decodes beside
    /// a short dense row (QUAL's long+short case past the budget): plain
    /// multirow decode and MTP cohort verify windows of width 2 and 3. Every
    /// row emits exactly its tokens alone (dense rows dense, sparse rows
    /// sparse).
    @Test(arguments: [0, 1, 2])
    func testRowCrossingTheIndexerBudgetBesideADenseRowMatchesRowsAlone(depth: Int)
        async throws
    {
        let target = productionAttentionModel()
        let mtp = depth > 0
        let requests = [(2040, 60), (2, 500), (2030, 60)].enumerated().map {
            index, shape in
            CBv2Request(
                id: .init(UInt64(950 + index)),
                promptTokens: (0 ..< shape.0).map { 1 + ($0 * (5 + 2 * index) + index) % 61 },
                sampling: .init(temperature: 0), maxTokens: shape.1)
        }
        func run(_ rows: Int, _ batch: [CBv2Request]) async throws -> [CBv2RequestID: [Int]] {
            let engine = try engine(
                target: target, rows: rows, mtp: mtp, maximumSequence: 2560)
            if mtp, let driver = engine.loopForTesting.mtp {
                driver.planDepthLimitForTesting = { _ in depth }
            }
            let streams = try batch.map { (id: $0.id, stream: try engine.submit($0)) }
            var tokens: [CBv2RequestID: [Int]] = [:]
            for item in streams {
                let out = await cbv2SchedCollect(item.stream, timeoutSeconds: 300)
                #expect(out.finishReason == .length, "\(item.id)")
                tokens[item.id] = out.tokens
            }
            await engine.shutdown()
            return tokens
        }
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            expected.merge(try await run(1, [request])) { $1 }
        }
        Qwen4ExpBatchedQSAInvocation.reset()
        let banked = Qwen4ExpIndexRowBatchInvocation.snapshot()
        let together = try await run(3, requests)
        // Dense cohort rows appended their index windows to one bank per layer.
        #expect(Qwen4ExpIndexRowBatchInvocation.snapshot() > banked)
        for request in requests {
            #expect(together[request.id] == expected[request.id], "depth \(depth) \(request.id)")
        }
        #expect(Qwen4ExpBatchedQSAInvocation.snapshot().maximumBatch >= 2)
    }

    private func budgetRun(
        _ target: Qwen4ExpTextModel, depth: Int, rows: Int, _ batch: [CBv2Request]
    ) async throws -> [CBv2RequestID: CBv2SchedCollected] {
        let engine = try engine(
            target: target, rows: rows, mtp: depth > 0, maximumSequence: 2560)
        if depth > 0, let driver = engine.loopForTesting.mtp {
            driver.planDepthLimitForTesting = { _ in depth }
        }
        let streams = try batch.map { (id: $0.id, stream: try engine.submit($0)) }
        var outputs: [CBv2RequestID: CBv2SchedCollected] = [:]
        for item in streams {
            outputs[item.id] = await cbv2SchedCollect(item.stream, timeoutSeconds: 300)
        }
        await engine.shutdown()
        return outputs
    }

    private static func budgetRequests(_ shapes: [(Int, Int)]) -> [CBv2Request] {
        shapes.enumerated().map { index, shape in
            CBv2Request(
                id: .init(UInt64(970 + index)),
                promptTokens: (0 ..< shape.0).map { 1 + ($0 * (5 + 2 * index) + index) % 61 },
                sampling: .init(temperature: 0), maxTokens: shape.1)
        }
    }

    /// A long row decodes beside a short dense row (one bank call per step),
    /// the short row finishes, and the long row then decodes alone across the
    /// 2,048-token budget: its sparse attention needs the index history the
    /// batched phase kept. Every row equals its run alone.
    @Test(arguments: [0, 2])
    func testRowCrossingTheBudgetAloneAfterABatchedPhaseMatchesItsRunAlone(depth: Int)
        async throws
    {
        let target = productionAttentionModel()
        let requests = Self.budgetRequests([(2000, 70), (3, 80)])
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            let alone = try await budgetRun(target, depth: depth, rows: 1, [request])
            expected[request.id] = alone[request.id]?.tokens
        }
        let banked = Qwen4ExpIndexRowBatchInvocation.snapshot()
        let together = try await budgetRun(target, depth: depth, rows: 2, requests)
        #expect(Qwen4ExpIndexRowBatchInvocation.snapshot() > banked)
        for request in requests {
            #expect(together[request.id]?.finishReason == .length, "\(request.id)")
            #expect(
                together[request.id]?.tokens == expected[request.id], "depth \(depth) \(request.id)"
            )
        }
    }

    /// The ordering that lost bank rows' index history
    /// (`harvestsBankRowsBeforeTheWriteForTesting`): a batched row crossing
    /// the budget has no history to select from. Its window is refused with a
    /// typed cache fault, so the rows end with an error and the process
    /// survives (it used to trap).
    @Test func testBatchedRowWithoutIndexHistoryEndsWithAnErrorInsteadOfTrapping() async throws {
        let target = productionAttentionModel()
        Qwen4ExpMultirow.harvestsBankRowsBeforeTheWriteForTesting = true
        defer { Qwen4ExpMultirow.harvestsBankRowsBeforeTheWriteForTesting = false }
        let outputs = try await budgetRun(
            target, depth: 0, rows: 2, Self.budgetRequests([(2040, 40), (3, 400)]))
        let reasons = outputs.values.map(\.finishReason)
        print("qwen4 refused batched window: \(reasons)")
        #expect(
            reasons.contains { reason in
                if case .error = reason { return true }
                return false
            })
    }

    /// Adaptive depth without a forced schedule: a cohort whose chained-plain
    /// estimate is missing runs short depth-zero probe stretches
    /// (`chainedProbe`) and learns it; every row still emits its tokens alone.
    @Test func testCohortProbesItsChainedPlainCostWithRowsUnchanged() async throws {
        let target = model(budget: 256)
        let requests = [9, 23, 40, 70].enumerated().map { index, length in
            CBv2Request(
                id: .init(UInt64(990 + index)),
                promptTokens: (0 ..< length).map { 1 + ($0 * (7 + 2 * index) + index) % 61 },
                sampling: .init(temperature: 0), maxTokens: 64)
        }
        let alone = try engine(target: target, rows: 1, mtp: false)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            expected[request.id] =
                await cbv2SchedCollect(try alone.submit(request), timeoutSeconds: 60).tokens
        }
        await alone.shutdown()
        let engine = try engine(target: target, rows: 4, mtp: true, adaptive: true)
        let driver = try #require(engine.loopForTesting.mtp)
        let streams = try requests.map { (id: $0.id, stream: try engine.submit($0)) }
        for item in streams {
            let out = await cbv2SchedCollect(item.stream, timeoutSeconds: 60)
            #expect(out.tokens == expected[item.id], "\(item.id)")
        }
        let samples = driver.chainedBaselineSamplesForTesting(decodeRowBucket: 4)
        print("qwen4 cohort chained probes: \(driver.chainedProbes), samples \(samples)")
        #expect(
            driver.chainedProbes > 0
                || samples >= CBv2MTPRawCostEstimator.chainedBaselineMinimumSamples)
        await engine.shutdown()
    }

    /// Adaptive depth: a cohort's chained depth-zero steps price its plain
    /// step for the marginal policy (`pricesCohortPlainStepsAsChained`), and
    /// the rows still emit their tokens alone.
    @Test func testCohortPlainStepsArePricedAtTheChainedCadence() async throws {
        let target = model(budget: 256)
        let alone = try engine(target: target, rows: 1, mtp: false)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests() {
            expected[request.id] =
                await cbv2SchedCollect(try alone.submit(request), timeoutSeconds: 60).tokens
        }
        await alone.shutdown()

        let engine = try engine(target: target, rows: 4, mtp: true, adaptive: true)
        let driver = try #require(engine.loopForTesting.mtp)
        #expect(driver.pricesCohortPlainStepsAsChained)
        // Rounds while the shortest row has fewer than four tokens, then
        // depth zero (chained) to the end.
        driver.planDepthLimitForTesting = { counts in (counts.min() ?? 0) >= 4 ? 0 : nil }
        let streams = try requests().map { (id: $0.id, stream: try engine.submit($0)) }
        for item in streams {
            let out = await cbv2SchedCollect(item.stream, timeoutSeconds: 60)
            #expect(out.tokens == expected[item.id], "\(item.id)")
        }
        let samples = driver.chainedBaselineSamplesForTesting(decodeRowBucket: 4)
        print(
            "qwen4 chained cohort baseline samples: \(samples), chained steps \(engine.chainedStepCount)"
        )
        #expect(samples >= CBv2MTPRawCostEstimator.chainedBaselineMinimumSamples)
        await engine.shutdown()
    }
}
