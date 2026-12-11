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
        maximumSequence: Int = 512, prefold: Bool? = nil, grammar: Bool = false,
        grammarMTP: Bool? = nil, freeSpans: Bool = false, stepCompact: Bool? = nil,
        ordinaryHistory: Bool = true
    ) throws -> EngineV2 {
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        // 512 MiB: the budget tests' long rows (~2.1K tokens) must co-batch
        // under MTP too, where each request also declares the MTP head's
        // fixed index state (~35 MiB a request): three rows need ~391 MiB,
        // two ~269 MiB (256 MiB serialized them). No test here relies on the
        // pool being tight.
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 512 << 20, maxPrefillChunk: chunk,
                nominalMaxSequenceLength: maximumSequence,
                segmentSizeBytes: 64 << 10, layerDTypes: observed.layerDTypes))
        let assistant =
            try mtp
            ? Qwen4ExpInlineMTPAssistant(
                configuration: target.configuration, blockSize: 3, target: target,
                verificationMode: .rectangular) : nil
        if let assistant {
            eval(assistant)
            assistant.prefoldStorage.forTesting = prefold
            assistant.stepHistoryStorage.compactForTesting = stepCompact
        }
        return EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: grammar ? CBv2DefaultSampler() : CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: rows, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 8, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: assistant,
            mtpConfig: .init(
                enabled: mtp, maxDraftTokens: 2, fixedDraftTokens: mtp && !adaptive ? 2 : nil,
                verificationMode: .rectangular, ordinaryDecodeHistory: ordinaryHistory,
                constrainedSpeculation: grammarMTP ?? grammar, freeSpanSpeculation: freeSpans))
    }

    /// A free-span constraint whose whole output is one protected span: with
    /// free spans on the row keeps assistant history, but with grammar-aware
    /// MTP off it never drafts, so it seeds every plan (`mtpPlanAction`).
    private final class ProtectedPathGrammar: CBv2FreeSpanTokenConstraint, @unchecked Sendable {
        let mode: CBv2TokenConstraintMode = .required
        let initialState = 0
        let fallbackTokenID = 0
        let path: [Int]
        init(offset: Int) { path = (0 ..< 40).map { 1 + ($0 * 5 + offset) % 60 } }
        var maxTokens: Int { path.count }

        func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
            guard path.indices.contains(state), remainingTokens > 0 else { return [] }
            return [path[state]]
        }

        func nextState(state: Int, tokenID: Int) -> Int? {
            guard path.indices.contains(state), tokenID == path[state] else { return nil }
            return state + 1
        }

        func isFreeSpan(state: Int) -> Bool { false }
        func isFreeSpanContinuation(state: Int, tokenID: Int) -> Bool { false }
    }

    /// Seed steps: two rows inside protected spans with grammar-aware MTP off
    /// hold the cohort (them and a free row) at depth zero, since a Qwen4
    /// target decodes no ineligible row beside speculation. With
    /// ordinary-decode history on that cohort runs as ordinary decode, which
    /// compacts its history; with it off (`DARKBLOOM_TTFT_QWEN_MTP_CHAINED=0`
    /// or `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0`) every step is a seed step,
    /// and each row queues a one-row view of the step's shared three-row
    /// buffer per token until the protected rows finish. With step compaction
    /// (`DARKBLOOM_QWEN4_MTP_STEP_COMPACT`) the engine compacts them at every
    /// finalize: no call finds more than eight trailing views, nine when a
    /// step also hands over a pending carry row (at most seven stay queued,
    /// the ordinary-decode bound), and the rows' tokens are unchanged;
    /// without it nothing compacts them. The free row then drafts alone.
    @Test(arguments: [true, false])
    func testStepObservedHistoryCompacts(_ compact: Bool) async throws {
        let target = model(budget: 16)
        // The free row outlives the protected ones and drafts once alone.
        let drafting = CBv2Request(
            id: .init(950), promptTokens: requests()[1].promptTokens,
            sampling: .init(temperature: 0), maxTokens: 160)
        let protected = [0, 1].map { index in
            let grammar = ProtectedPathGrammar(offset: 7 * index)
            return CBv2Request(
                id: .init(UInt64(951 + index)), promptTokens: requests()[2 + index].promptTokens,
                sampling: .init(temperature: 0), maxTokens: grammar.maxTokens,
                tokenConstraint: grammar)
        }
        let rowsToServe = [drafting] + protected
        let expected = try await tokensAlone(rowsToServe, target: target)
        let together = try engine(
            target: target, rows: 3, mtp: true, grammar: true, grammarMTP: false, freeSpans: true,
            stepCompact: compact, ordinaryHistory: false)
        together.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = .some(nil)
        let assistant = try #require(
            together.loopForTesting.mtp?.drafter as? Qwen4ExpInlineMTPAssistant)
        #expect(assistant.compactsStepObservedHistory == compact)
        let streams = try together.loopForTesting.onEngineQueueSync {
            try rowsToServe.map { (id: $0.id, stream: try together.submit($0)) }
        }
        var actual: [CBv2RequestID: [Int]] = [:]
        await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
            for item in streams {
                group.addTask { (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60)) }
            }
            for await (id, out) in group { actual[id] = out.tokens }
        }
        for request in rowsToServe {
            #expect(actual[request.id] == expected[request.id], "\(request.id)")
        }
        let metrics = try #require(together.mtpMetricsSnapshot())
        #expect(metrics.draftedTokens > 0)
        #expect(metrics.seedSteps >= 30, "seed steps \(metrics.seedSteps)")
        let witness = assistant.historyMaintenanceWitness.snapshot
        if compact {
            #expect(witness.compactions >= 4, "\(witness)")
            #expect(
                witness.maxTrailingViews <= Qwen4ExpInlineMTPAssistant.historyCompactViews + 1,
                "\(witness)")
        } else {
            #expect(witness.compactions == 0, "\(witness)")
        }
        await together.shutdown()
    }

    /// One allowed token per state: the constrained row's only output is `path`.
    private final class PathGrammar: CBv2TokenConstraint, Sendable {
        let mode: CBv2TokenConstraintMode = .required
        let initialState = 0
        let fallbackTokenID = 0
        let path = [31, 32, 41, 42, 51, 52, 21, 22, 11, 12, 61, 62]
        var maxTokens: Int { path.count }

        func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
            guard path.indices.contains(state), remainingTokens > 0 else { return [] }
            return [path[state]]
        }

        func nextState(state: Int, tokenID: Int) -> Int? {
            guard path.indices.contains(state), tokenID == path[state] else { return nil }
            return state + 1
        }
    }

    /// Two plain rows and one grammar-constrained row (`PathGrammar`).
    private func grammarCohortRows() -> (rows: [CBv2Request], constrainedID: CBv2RequestID) {
        let grammar = PathGrammar()
        let constrainedID = CBv2RequestID(990)
        let rows =
            Array(requests().prefix(2))
            + [
                CBv2Request(
                    id: constrainedID, promptTokens: [1, 3, 6, 10, 16],
                    sampling: .init(temperature: 0), maxTokens: grammar.maxTokens, stopTokens: [0],
                    tokenConstraint: grammar)
            ]
        return (rows, constrainedID)
    }

    /// Every row of `rows` served alone in plain decode.
    private func tokensAlone(
        _ rows: [CBv2Request], target: Qwen4ExpTextModel
    ) async throws -> [CBv2RequestID: [Int]] {
        let alone = try engine(target: target, rows: 1, mtp: false, grammar: true)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in rows {
            expected[request.id] =
                await cbv2SchedCollect(try alone.submit(request), timeoutSeconds: 60).tokens
        }
        await alone.shutdown()
        return expected
    }

    /// Grammar-aware MTP (`constrainedSpeculation`) on the exact multirow
    /// target, with grammar rows allowed to draft in cohorts
    /// (`DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE=0`): a grammar-constrained row
    /// speculates inside the cohort (its verified columns re-sampled under its
    /// grammar, committed per row), so the cohort keeps drafting with all
    /// three rows, and every row emits exactly the tokens it emits alone in
    /// plain decode.
    @Test func testGrammarRowInsideAnMTPCohortMatchesRowsAlone() async throws {
        let target = model(budget: 16)
        let (rowsToServe, constrainedID) = grammarCohortRows()
        let expected = try await tokensAlone(rowsToServe, target: target)
        #expect(expected[constrainedID] == PathGrammar().path)

        let draftsBefore = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        let together = try engine(target: target, rows: 3, mtp: true, grammar: true)
        together.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = .some(nil)
        together.loopForTesting.mtp?.constrainedRowsDraftOnlyAloneForTesting = false
        let streams = try rowsToServe.map { (id: $0.id, stream: try together.submit($0)) }
        var actual: [CBv2RequestID: [Int]] = [:]
        await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
            for item in streams {
                group.addTask { (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60)) }
            }
            for await (id, out) in group { actual[id] = out.tokens }
        }
        for request in rowsToServe {
            #expect(actual[request.id] == expected[request.id], "\(request.id)")
        }
        let metrics = try #require(together.mtpMetricsSnapshot())
        #expect(metrics.draftedTokens > 0)
        let drafts = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        let calls = drafts.calls - draftsBefore.calls
        let rows = drafts.rows - draftsBefore.rows
        // Three-row cohort drafts: the constrained row drafted beside its
        // neighbours instead of holding the cohort plain.
        #expect(calls > 0 && rows > 2 * calls, "cohort drafts \(calls) rows \(rows)")
        await together.shutdown()
    }

    /// The `qwen4_moe` default (`constrainedRowsDraftOnlyAlone`): a grammar row
    /// drafts alone, and a cohort of three holding one runs plain (controller
    /// fallback `grammar_cohort`) with every row's tokens unchanged; no cohort
    /// draft ever holds the grammar row beside its two neighbours.
    @Test func testGrammarRowDraftsOnlyAloneByDefault() async throws {
        #expect(
            Qwen4ExpInlineMTPAssistant.grammarAloneApplies(modelType: "qwen4_moe", enabled: true))
        #expect(
            Qwen4ExpInlineMTPAssistant.grammarAloneApplies(
                modelType: "qwen4_moe_text", enabled: true))
        #expect(
            !Qwen4ExpInlineMTPAssistant.grammarAloneApplies(modelType: "qwen4_moe", enabled: false))
        #expect(
            !Qwen4ExpInlineMTPAssistant.grammarAloneApplies(modelType: "qwen4_exp", enabled: true))
        for off in ["0", "false", "no", "off"] {
            #expect(
                !Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
                    "DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE",
                    environment: ["DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE": off]))
        }
        let target = model(budget: 16)
        let (rowsToServe, constrainedID) = grammarCohortRows()
        let expected = try await tokensAlone(rowsToServe, target: target)
        let path = PathGrammar().path
        #expect(expected[constrainedID] == path)

        // Alone, the grammar row drafts.
        let solo = try engine(target: target, rows: 1, mtp: true, grammar: true)
        let rule = try #require(solo.loopForTesting.mtp?.constrainedRowsDraftOnlyAlone)
        #expect(rule == Qwen4ExpInlineMTPAssistant.grammarAlone)
        guard rule else {
            await solo.shutdown()
            return
        }
        let constrained = try #require(rowsToServe.last)
        let soloOut = await cbv2SchedCollect(try solo.submit(constrained), timeoutSeconds: 60)
        #expect(soloOut.tokens == path)
        let soloMetrics = try #require(solo.mtpMetricsSnapshot())
        #expect(soloMetrics.draftedTokens > 0, "the grammar row drafts alone")
        #expect(soloMetrics.controllerFallbacks["grammar_cohort"] == nil)
        await solo.shutdown()

        // Beside two decoding neighbours, the cohort runs plain.
        let draftsBefore = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        let together = try engine(target: target, rows: 3, mtp: true, grammar: true)
        together.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = .some(nil)
        let streams = try rowsToServe.map { (id: $0.id, stream: try together.submit($0)) }
        var actual: [CBv2RequestID: [Int]] = [:]
        await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
            for item in streams {
                group.addTask { (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60)) }
            }
            for await (id, out) in group { actual[id] = out.tokens }
        }
        for request in rowsToServe {
            #expect(actual[request.id] == expected[request.id], "\(request.id)")
        }
        let metrics = try #require(together.mtpMetricsSnapshot())
        #expect(
            (metrics.controllerFallbacks["grammar_cohort"] ?? 0) > 0,
            "\(metrics.controllerFallbacks)")
        let drafts = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        let calls = drafts.calls - draftsBefore.calls
        let rows = drafts.rows - draftsBefore.rows
        #expect(rows <= 2 * calls, "cohort drafts \(calls) rows \(rows)")
        await together.shutdown()
    }

    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR` (the `qwen4_moe` default): a grammar
    /// row also drafts beside one decoding neighbour. The two-row cohort
    /// drafts with both rows, never falls back to `grammar_cohort`, and both
    /// rows emit exactly their tokens alone.
    @Test func testGrammarRowDraftsBesideOneNeighbour() async throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(A.grammarPairApplies(modelType: "qwen4_moe_text", enabled: true))
        #expect(!A.grammarPairApplies(modelType: "qwen4_moe", enabled: false))
        #expect(!A.grammarPairApplies(modelType: "qwen4_exp", enabled: true))
        for off in ["0", "false", "no", "off"] {
            #expect(
                !A.enabledUnlessOff(
                    "DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR",
                    environment: ["DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR": off]))
        }
        let target = model(budget: 16)
        let (cohort, constrainedID) = grammarCohortRows()
        let rowsToServe = [cohort[0], try #require(cohort.last)]
        let expected = try await tokensAlone(rowsToServe, target: target)
        #expect(expected[constrainedID] == PathGrammar().path)

        let draftsBefore = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        let pair = try engine(target: target, rows: 2, mtp: true, grammar: true)
        let mtp = try #require(pair.loopForTesting.mtp)
        #expect(mtp.constrainedRowsDraftOnlyAlone == A.grammarAlone)
        #expect(mtp.constrainedRowsMaximumDraftRows == (A.grammarAlone && A.grammarPair ? 2 : 1))
        guard A.grammarAlone, A.grammarPair else {
            await pair.shutdown()
            return
        }
        mtp.cohortMaximumDraftRowsForTesting = .some(nil)
        let streams = try rowsToServe.map { (id: $0.id, stream: try pair.submit($0)) }
        var actual: [CBv2RequestID: [Int]] = [:]
        await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
            for item in streams {
                group.addTask { (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60)) }
            }
            for await (id, out) in group { actual[id] = out.tokens }
        }
        for request in rowsToServe {
            #expect(actual[request.id] == expected[request.id], "\(request.id)")
        }
        let metrics = try #require(pair.mtpMetricsSnapshot())
        #expect(
            metrics.controllerFallbacks["grammar_cohort"] == nil, "\(metrics.controllerFallbacks)")
        let drafts = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        let calls = drafts.calls - draftsBefore.calls
        let rows = drafts.rows - draftsBefore.rows
        // Two-row cohort drafts: the grammar row drafted beside its neighbour.
        #expect(calls > 0 && rows > calls, "cohort drafts \(calls) rows \(rows)")
        await pair.shutdown()
    }

    /// The rule's plain cohort leaves the adaptive depth controller as a
    /// cohort with grammar-aware MTP off does: the grammar row decodes beside
    /// two longer neighbours for its whole life, and both runs record the
    /// same controller decisions, depth selections and per-bucket cost
    /// samples (`grammar_cohort` aside), with every row's own tokens. Before
    /// the plain cohort was an ineligible plan, each of its steps was offered
    /// an exploration depth and fed the bucket a depth-zero sample.
    @Test func testGrammarCohortLeavesTheControllerAsATargetOnlyCohort() async throws {
        let target = model(budget: 16)
        let grammar = PathGrammar()
        let constrainedID = CBv2RequestID(982)
        // The grammar row first and shortest, so it never decodes alone.
        let rowsToServe = [
            CBv2Request(
                id: constrainedID, promptTokens: [1, 3, 6, 10, 16],
                sampling: .init(temperature: 0), maxTokens: grammar.maxTokens, stopTokens: [0],
                tokenConstraint: grammar),
            CBv2Request(
                id: .init(980), promptTokens: (0 ..< 8).map { 1 + ($0 * 7) % 61 },
                sampling: .init(temperature: 0), maxTokens: grammar.maxTokens + 2),
            CBv2Request(
                id: .init(981), promptTokens: (0 ..< 8).map { 2 + ($0 * 11) % 59 },
                sampling: .init(temperature: 0), maxTokens: grammar.maxTokens + 2),
        ]
        let expected = try await tokensAlone(rowsToServe, target: target)
        #expect(expected[constrainedID] == grammar.path)

        func run(grammarMTP: Bool) async throws -> CBv2MTPMetrics {
            let engine = try self.engine(
                target: target, rows: 3, mtp: true, adaptive: true, grammar: true,
                grammarMTP: grammarMTP)
            engine.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = .some(nil)
            engine.loopForTesting.mtp?.constrainedRowsDraftOnlyAloneForTesting = true
            // Both arms must form the same cohorts: the controller's decisions
            // follow the decode-row buckets the steps visit. Let the fresh
            // engine idle (its recheck pending), then hold the enqueue kick's
            // coalescing window open long enough that the three tight-loop
            // submits always land in one admission wave (the default 0.4 ms
            // window splits them when a submit's host work runs long).
            try await Task.sleep(nanoseconds: 50_000_000)
            engine.loopForTesting.setIdleKickWindowForTesting(
                quietNanos: 50_000_000, capNanos: 500_000_000)
            let streams = try rowsToServe.map { (id: $0.id, stream: try engine.submit($0)) }
            var actual: [CBv2RequestID: [Int]] = [:]
            await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
                for item in streams {
                    group.addTask {
                        (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60))
                    }
                }
                for await (id, out) in group { actual[id] = out.tokens }
            }
            for request in rowsToServe {
                #expect(actual[request.id] == expected[request.id], "\(request.id) \(grammarMTP)")
            }
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            return metrics
        }
        let rule = try await run(grammarMTP: true)
        let off = try await run(grammarMTP: false)
        #expect((rule.controllerFallbacks["grammar_cohort"] ?? 0) > 0)
        #expect(off.controllerFallbacks["grammar_cohort"] == nil)
        // Controller decisions; skip reasons and the timing-only outlier flag aside.
        func decisions(_ metrics: CBv2MTPMetrics) -> [String: Int] {
            metrics.controllerFallbacks.filter {
                $0.key != "grammar_cohort" && $0.key != "cold_refresh"
                    && metrics.skippedRows[$0.key] == nil
            }
        }
        #expect(
            decisions(rule) == decisions(off),
            "rule \(rule.controllerFallbacks) off \(off.controllerFallbacks)")
        #expect(rule.depthSelections == off.depthSelections)
        func samples(_ metrics: CBv2MTPMetrics) -> [String] {
            metrics.costInputs.map {
                "bucket \($0.decodeRowBucket) depth \($0.depth) x\($0.samples)"
            }
        }
        #expect(samples(rule) == samples(off))
        #expect(rule.controllerFallbacks["explore_cost"] == off.controllerFallbacks["explore_cost"])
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
    private func check(
        mtp: Bool, budget: Int = 16, cohortCap: Int?? = .some(nil), depthCaps: [Int]? = nil
    ) async throws {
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
        // These checks draft at every cohort size unless a cap is given.
        together.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = cohortCap
        if let depthCaps {
            together.loopForTesting.mtp?.maximumDepthByDecodeRowsForTesting = depthCaps
        }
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
        if mtp, case .some(.some(let cap)) = cohortCap, cap <= 2 {
            // Every plan of two or more decode rows ran plain: no cohort drafts.
            #expect(Qwen4ExpMTPCohortDraftInvocation.snapshot().calls == draftsBefore)
        } else if mtp {
            let metrics = try #require(together.mtpMetricsSnapshot())
            #expect(metrics.draftedTokens > 0)
            // The batched cohort draft step (`Qwen4ExpMTPCohortDraftInvocation`)
            // is a round's second or later draft step: none at depth 1.
            if (depthCaps?.max() ?? 2) >= 2 {
                #expect(Qwen4ExpMTPCohortDraftInvocation.snapshot().calls > draftsBefore)
            }
            if let cap = depthCaps?.max() {
                #expect(
                    metrics.depthSelections.keys.allSatisfy { $0 <= cap },
                    "\(metrics.depthSelections)")
                #expect((metrics.depthSelections[cap] ?? 0) > 0)
            }
        }
        await together.shutdown()
    }

    /// The static cohort cap (`DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS`): unset 4
    /// on `qwen4_moe` and 5 otherwise, `0` or negative no cap, a positive
    /// count that count, anything else the default.
    @Test func testCohortMaximumRowsSetting() {
        let key = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe_text", environment: [:]) == 4)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [:]) == 4)
        #expect(A.cohortMaximumRows(modelType: "qwen4_exp_text", environment: [:]) == 5)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [key: "5"]) == 5)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [key: "0"]) == nil)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [key: "x"]) == 4)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [:]) == 5)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: "0"]) == nil)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: "-1"]) == nil)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: " 4 "]) == 4)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: "x"]) == 5)
    }

    /// The cohort depth cap (`DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH`): off
    /// unless set to a positive integer, then plans of three or more decode
    /// rows only; the drafter's caps reach the round driver only when set.
    @Test func testCohortMaximumDepthSetting() throws {
        let key = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"
        typealias A = Qwen4ExpInlineMTPAssistant
        for rows in 1 ... 8 {
            #expect(A.cohortMaximumDepth(decodeRows: rows, environment: [:]) == nil)
            #expect(A.cohortMaximumDepth(decodeRows: rows, environment: [key: "0"]) == nil)
            #expect(A.cohortMaximumDepth(decodeRows: rows, environment: [key: "-1"]) == nil)
            #expect(A.cohortMaximumDepth(decodeRows: rows, environment: [key: "x"]) == nil)
            #expect(
                A.cohortMaximumDepth(decodeRows: rows, environment: [key: " 1 "])
                    == (rows >= 3 ? 1 : nil))
            #expect(
                A.cohortMaximumDepth(decodeRows: rows, environment: [key: "2"])
                    == (rows >= 3 ? 2 : nil))
        }
        // Unset in this process: the real drafter caps no width, so the
        // driver keeps today's controller.
        let target = model()
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: target.configuration, blockSize: 3, target: target,
            verificationMode: .rectangular)
        if ProcessInfo.processInfo.environment[key] == nil {
            #expect(
                (1 ... 8).allSatisfy { assistant.cohortMaximumDraftDepth(decodeRows: $0) == nil })
            #expect(CBv2MTPRoundDriver.maximumDepthByDecodeRows(drafter: assistant, rows: 8) == nil)
        }
    }

    /// With every width capped at depth 1 (the fixed test depth is 2), the
    /// cohort's plans all run at depth 1 or below and every row still emits
    /// its tokens alone.
    @Test func testCohortDepthCapHoldsRoundsWithRowsAlone() async throws {
        try await check(mtp: true, depthCaps: [1])
    }

    /// A cohort at the cap runs plain (depth zero, no cohort drafts) and
    /// every row still emits its tokens alone.
    @Test func testCappedMTPCohortRunsPlainWithRowsAlone() async throws {
        try await check(mtp: true, cohortCap: .some(2))
    }

    /// One request at a time, fixed depth 2, with each verify window folded
    /// into the head behind its verification (`prefoldVerifyWindow`): the
    /// same tokens as plain decode, and later rounds start from the folded
    /// proposal.
    @Test func testPrefoldedRoundsMatchPlainDecode() async throws {
        let target = model(budget: 16)
        let plain = try engine(target: target, rows: 1, mtp: false)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests() {
            let out = await cbv2SchedCollect(try plain.submit(request), timeoutSeconds: 60)
            expected[request.id] = out.tokens
        }
        await plain.shutdown()

        let before = Qwen4ExpPrefoldInvocation.snapshot()
        let folded = try engine(target: target, rows: 1, mtp: true, prefold: true)
        for request in requests() {
            let out = await cbv2SchedCollect(try folded.submit(request), timeoutSeconds: 60)
            #expect(out.finishReason == .length)
            #expect(out.tokens == expected[request.id], "\(request.id)")
        }
        let metrics = try #require(folded.mtpMetricsSnapshot())
        #expect(metrics.draftedTokens > 0)
        // Folded windows count as such, never as a controller reason.
        #expect(metrics.prefoldWindows > 0)
        #expect(metrics.controllerFallbacks["prefold"] == nil)
        #expect(Qwen4ExpPrefoldInvocation.snapshot().consumed > before.consumed)
        // qwen4_moe submits every chained draft step as soon as it is built
        // (DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS), not only each round's first:
        // more early submissions than rounds, with the same tokens as above.
        if Qwen4ExpInlineMTPAssistant.earlyDraftsOverride != false {
            #expect(metrics.earlyDraftSubmissions > metrics.rounds)
        }
        await folded.shutdown()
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

    /// Decode rows past the 2,048-token budget attend in one batched launch
    /// pair (`Qwen4ExpBatchedSparseQSA`, `DARKBLOOM_QWEN4_SPARSE_ROWS_BATCH`):
    /// three sparse rows (every row defers: the whole-batch output), then the
    /// same beside two dense rows (the mixed split's sparse rows defer, the
    /// dense rows attend together), plain decode and MTP cohort verify
    /// windows of width 3 (verify windows keep per-row attention). Every
    /// row emits exactly its tokens alone with stages A and B on (the rows'
    /// selection batched too, `Qwen4ExpBatchedSparseSelect`), stage A alone,
    /// and both off; off, no step batches. The kinds are checked as at
    /// model load.
    @Test(arguments: [0, 2])
    func testSparseDecodeRowsAttendInOneBatchWithRowsAloneTokens(depth: Int) async throws {
        let on = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        let rowsOnly = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(true) {
            Qwen4ExpBatchedSparseSelect.$enabledOverride.withValue(false) {
                productionAttentionModel()
            }
        }
        let off = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(on.model.layers.contains { $0.selfAttn?.batchedSparseSelect == true })
        #expect(rowsOnly.model.layers.contains { $0.selfAttn?.batchedSparseRows == true })
        #expect(!rowsOnly.model.layers.contains { $0.selfAttn?.batchedSparseSelect == true })
        #expect(!off.model.layers.contains { $0.selfAttn?.batchedSparseRows == true })
        on.prepareSparseRowsSelfChecks()
        let requests = Self.budgetRequests([
            (2_100, 30), (2_300, 30), (2_060, 30), (300, 30), (40, 30),
        ])
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            let alone = try await budgetRun(off, depth: depth, rows: 1, [request])
            expected[request.id] = alone[request.id]?.tokens
        }
        for batch in [Array(requests[0 ..< 3]), requests] {
            let before = Qwen4ExpBatchedSparseQSAInvocation.snapshot()
            let together = try await budgetRun(on, depth: depth, rows: batch.count, batch)
            let after = Qwen4ExpBatchedSparseQSAInvocation.snapshot()
            print(
                "qwen4 batched sparse rows depth \(depth) rows \(batch.count): \(before) -> "
                    + "\(after)")
            // Some step batched two or more sparse rows together, selection
            // included.
            if depth == 0, Qwen4ExpBatchedSparseQSA.architectureVerified {
                #expect(after.batches > before.batches)
                #expect(after.rows - before.rows > after.batches - before.batches)
                #expect(after.selections > before.selections)
            }
            for request in batch {
                #expect(together[request.id]?.finishReason == .length, "\(request.id)")
                #expect(
                    together[request.id]?.tokens == expected[request.id],
                    "on depth \(depth) rows \(batch.count) \(request.id)")
            }
            let rowsBefore = Qwen4ExpBatchedSparseQSAInvocation.snapshot()
            let attendOnly = try await budgetRun(rowsOnly, depth: depth, rows: batch.count, batch)
            let rowsAfter = Qwen4ExpBatchedSparseQSAInvocation.snapshot()
            #expect(rowsAfter.selections == rowsBefore.selections)
            if depth == 0, Qwen4ExpBatchedSparseQSA.architectureVerified {
                #expect(rowsAfter.batches > rowsBefore.batches)
            }
            for request in batch {
                #expect(
                    attendOnly[request.id]?.tokens == expected[request.id],
                    "stage A only depth \(depth) rows \(batch.count) \(request.id)")
            }
            let unbatched = Qwen4ExpBatchedSparseQSAInvocation.snapshot()
            let plain = try await budgetRun(off, depth: depth, rows: batch.count, batch)
            #expect(Qwen4ExpBatchedSparseQSAInvocation.snapshot() == unbatched)
            for request in batch {
                #expect(
                    plain[request.id]?.tokens == expected[request.id],
                    "off depth \(depth) rows \(batch.count) \(request.id)")
            }
        }
    }

    /// The batched sparse rows' selection on the wide kernels
    /// (`Qwen4ExpWideSelect`, `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE`, opt-in):
    /// three sparse rows, then the same beside two dense rows (the mixed
    /// cohort: the dense rows attend together, the sparse rows' selection
    /// batched), plain decode. Every row emits exactly its tokens alone, and
    /// some step's selection took the wide kernels. The kinds are checked as
    /// at model load.
    @Test func testSparseDecodeRowsWideSelectionKeepRowsAloneTokens() async throws {
        let wide = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(true) {
            Qwen4ExpWideSelect.$enabledOverride.withValue(true) {
                productionAttentionModel()
            }
        }
        let off = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(wide.model.layers.contains { $0.selfAttn?.wideSparseSelect == true })
        #expect(!off.model.layers.contains { $0.selfAttn?.wideSparseSelect == true })
        wide.prepareSparseRowsSelfChecks()
        let requests = Self.budgetRequests([
            (2_100, 30), (2_300, 30), (2_060, 30), (300, 30), (40, 30),
        ])
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            let alone = try await budgetRun(off, depth: 0, rows: 1, [request])
            expected[request.id] = alone[request.id]?.tokens
        }
        for batch in [Array(requests[0 ..< 3]), requests] {
            let before = Qwen4ExpWideSelectInvocation.snapshot()
            let together = try await budgetRun(wide, depth: 0, rows: batch.count, batch)
            let after = Qwen4ExpWideSelectInvocation.snapshot()
            print("qwen4 wide sparse select rows \(batch.count): \(before) -> \(after)")
            if Qwen4ExpBatchedSparseQSA.architectureVerified {
                #expect(after > before)
            }
            for request in batch {
                #expect(together[request.id]?.finishReason == .length, "\(request.id)")
                #expect(
                    together[request.id]?.tokens == expected[request.id],
                    "wide rows \(batch.count) \(request.id)")
            }
        }
    }

    /// One-request dense windows read their K/V through the covering gather
    /// (`Qwen4ExpDenseDecodeRead`, `PagedLayerCache.qwen4AttendDense`):
    /// plain decode alone, MTP verify windows alone (depth 2) and a cohort
    /// (whose dense rows keep the bank path) emit the same tokens with it on
    /// and off; on, the decode and verify reads ran.
    @Test func testDenseDecodeReadKeepsTokens() async throws {
        let on = Qwen4ExpDenseDecodeRead.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        let off = Qwen4ExpDenseDecodeRead.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(on.model.layers.contains { $0.selfAttn?.denseDecodeRead == true })
        #expect(!off.model.layers.contains { $0.selfAttn?.denseDecodeRead == true })
        let requests = Self.budgetRequests([(40, 40), (300, 40), (2_100, 24)])
        let before = Qwen4DenseDecodeReadInvocation.snapshot()
        for depth in [0, 2] {
            for batch in [[requests[1]], requests] {
                let read = try await budgetRun(on, depth: depth, rows: batch.count, batch)
                let gathered = try await budgetRun(off, depth: depth, rows: batch.count, batch)
                for request in batch {
                    #expect(read[request.id]?.finishReason == .length, "\(request.id)")
                    #expect(
                        read[request.id]?.tokens == gathered[request.id]?.tokens,
                        "depth \(depth) rows \(batch.count) \(request.id)")
                }
            }
        }
        let after = Qwen4DenseDecodeReadInvocation.snapshot()
        print("qwen4 dense decode read: \(before) -> \(after)")
        #expect(after.decode > before.decode)
        #expect(after.verify > before.verify)
    }

    /// The CPU pre-ramp (`Qwen4ExpCPUPreramp`, `DARKBLOOM_QWEN4_CPU_PRERAMP`)
    /// only keeps a helper core busy around idle gaps: a request alone and a
    /// cohort, plain and MTP (depth 2), emit the same tokens with `first` and
    /// `linger:200` as with it off, and the helper spun.
    @Test func testCPUPrerampKeepsTokens() async throws {
        let off = productionAttentionModel()
        let first = Qwen4ExpCPUPreramp.$modeOverride.withValue(.first) {
            productionAttentionModel()
        }
        let linger = Qwen4ExpCPUPreramp.$modeOverride.withValue(.linger(milliseconds: 200)) {
            productionAttentionModel()
        }
        #expect(off.model.cpuPreramp == nil)
        #expect(first.model.cpuPreramp?.mode == .first)
        #expect(linger.model.cpuPreramp?.mode == .linger(milliseconds: 200))
        let requests = Self.budgetRequests([(40, 24), (300, 24)])
        for depth in [0, 2] {
            for batch in [[requests[0]], requests] {
                let plain = try await budgetRun(off, depth: depth, rows: batch.count, batch)
                for target in [first, linger] {
                    let ramped = try await budgetRun(target, depth: depth, rows: batch.count, batch)
                    for request in batch {
                        #expect(
                            ramped[request.id]?.tokens == plain[request.id]?.tokens,
                            "depth \(depth) rows \(batch.count) \(request.id)")
                    }
                }
            }
        }
        #expect((linger.model.cpuPreramp?.spinsSnapshotForTesting().spins ?? 0) > 0)
    }

    /// Exact multirow dense rows write and read their bank K/V through the
    /// bound transfers (`Qwen4ExpDenseRowsRead`,
    /// `PagedLayerCache.qwen4AttendRowsDense`): plain cohorts of 2, 5 and 8 rows
    /// below the budget, a mixed batch (dense rows beside a row past the budget,
    /// through the subset bank) and MTP cohorts (depth 2: their verify windows
    /// keep the shared path, their plain steps take the bound one) emit the
    /// same tokens with it on and off; on, the bound transfers ran.
    @Test func testDenseRowsReadKeepsTokens() async throws {
        let on = Qwen4ExpDenseRowsRead.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        let off = Qwen4ExpDenseRowsRead.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(on.model.layers.contains { $0.selfAttn?.denseRowsRead == true })
        #expect(!off.model.layers.contains { $0.selfAttn?.denseRowsRead == true })
        let dense = Self.budgetRequests([
            (40, 32), (300, 32), (90, 32), (170, 32), (61, 32), (250, 32), (33, 32), (128, 32),
        ])
        let mixed = Self.budgetRequests([(40, 24), (300, 24), (2_100, 24)])
        defer { Qwen4ExpMultirow.mixedDenseRowsForTesting = nil }
        Qwen4ExpMultirow.mixedDenseRowsForTesting = true
        let before = Qwen4DenseRowsReadInvocation.snapshot()
        for depth in [0, 2] {
            for batch in [Array(dense[0 ..< 2]), Array(dense[0 ..< 5]), dense, mixed] {
                let bound = try await budgetRun(on, depth: depth, rows: batch.count, batch)
                let shared = try await budgetRun(off, depth: depth, rows: batch.count, batch)
                for request in batch {
                    #expect(bound[request.id]?.finishReason == .length, "\(request.id)")
                    #expect(
                        bound[request.id]?.tokens == shared[request.id]?.tokens,
                        "depth \(depth) rows \(batch.count) \(request.id)")
                }
            }
        }
        let after = Qwen4DenseRowsReadInvocation.snapshot()
        print("qwen4 dense rows read: \(before) -> \(after)")
        #expect(after.calls > before.calls)
    }

    /// The idle wake's switch (`Qwen4ExpIdleWake`, `DARKBLOOM_QWEN4_IDLE_WAKE`):
    /// on for A3B unless an off word; an on word also extends it to Flash-Next;
    /// other families never opt in.
    @Test func testIdleWakeIsOnForA3BUnlessSwitchedOff() {
        let key = Qwen4ExpIdleWake.environmentKey
        for a3b in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(Qwen4ExpIdleWake.applies(modelType: a3b, environment: [:]), "\(a3b)")
            for off in ["0", "false", "no", " OFF "] {
                #expect(
                    !Qwen4ExpIdleWake.applies(modelType: a3b, environment: [key: off]), "\(off)")
            }
        }
        #expect(!Qwen4ExpIdleWake.applies(modelType: "qwen4_exp", environment: [:]))
        for on in ["1", "on", "true", "yes"] {
            #expect(
                Qwen4ExpIdleWake.applies(modelType: "qwen4_exp", environment: [key: on]), "\(on)")
        }
        #expect(!Qwen4ExpIdleWake.applies(modelType: "qwen3_5_moe", environment: [key: "1"]))
        #expect(!Qwen4ExpIdleWake.applies(modelType: nil, environment: [key: "1"]))
        if ProcessInfo.processInfo.environment[key] == nil {
            #expect(productionAttentionModel().wakesIdleEngine)
        }
    }

    /// Burst coalescing (`Qwen4ExpIdleWakeCoalesce`, `DARKBLOOM_QWEN4_IDLE_WAKE_COALESCE`):
    /// on for A3B unless an off word; an on word also extends it to Flash-Next;
    /// other families never.
    @Test func testIdleWakeCoalesceIsOnForA3BUnlessSwitchedOff() {
        let key = Qwen4ExpIdleWakeCoalesce.environmentKey
        for a3b in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(Qwen4ExpIdleWakeCoalesce.applies(modelType: a3b, environment: [:]), "\(a3b)")
            for off in ["0", "false", "no", " OFF "] {
                #expect(
                    !Qwen4ExpIdleWakeCoalesce.applies(modelType: a3b, environment: [key: off]),
                    "\(off)")
            }
        }
        #expect(!Qwen4ExpIdleWakeCoalesce.applies(modelType: "qwen4_exp", environment: [:]))
        #expect(Qwen4ExpIdleWakeCoalesce.applies(modelType: "qwen4_exp", environment: [key: "on"]))
        #expect(
            !Qwen4ExpIdleWakeCoalesce.applies(modelType: "qwen3_5_moe", environment: [key: "1"]))
        if ProcessInfo.processInfo.environment[key] == nil {
            let model = productionAttentionModel()
            #expect(model.idleWakeCoalesce)
            #expect(model.cbv2IdleWakeCoalesce)
        }
        let off = Qwen4ExpIdleWakeCoalesce.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(!off.cbv2IdleWakeCoalesce)
    }

    /// The idle wake's second stage (`Qwen4ExpIdleWakeLongBackoff`,
    /// `DARKBLOOM_QWEN4_IDLE_WAKE_LONG_BACKOFF`): on for A3B unless an off
    /// word; an on word also extends it to Flash-Next; other families never.
    @Test func testIdleWakeLongBackoffIsOnForA3BUnlessSwitchedOff() {
        let key = Qwen4ExpIdleWakeLongBackoff.environmentKey
        for a3b in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(Qwen4ExpIdleWakeLongBackoff.applies(modelType: a3b, environment: [:]), "\(a3b)")
            for off in ["0", "false", "no", " OFF "] {
                #expect(
                    !Qwen4ExpIdleWakeLongBackoff.applies(modelType: a3b, environment: [key: off]),
                    "\(off)")
            }
        }
        #expect(!Qwen4ExpIdleWakeLongBackoff.applies(modelType: "qwen4_exp", environment: [:]))
        #expect(
            Qwen4ExpIdleWakeLongBackoff.applies(modelType: "qwen4_exp", environment: [key: "on"]))
        #expect(
            !Qwen4ExpIdleWakeLongBackoff.applies(modelType: "qwen3_5_moe", environment: [key: "1"]))
        if ProcessInfo.processInfo.environment[key] == nil {
            let model = productionAttentionModel()
            #expect(model.idleWakeLongBackoff)
            #expect(model.cbv2IdleWakeLongBackoff == model.idleWakeLongBackoff)
        }
        let off = Qwen4ExpIdleWakeLongBackoff.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(!off.cbv2IdleWakeLongBackoff)
    }

    /// Prompt-step layer submission (`Qwen4ExpPrefillLayerSubmit`,
    /// `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT`): prompts of one and several
    /// prefill chunks, alone and as a cohort (prefill beside decode, a row past
    /// the budget), plain and MTP (depth 2), emit the same tokens with it on and
    /// off; on, prompt steps opened submission scopes, off none did (the shared
    /// default stays off).
    @Test func testPrefillLayerSubmitKeepsTokens() async throws {
        let on = Qwen4ExpPrefillLayerSubmit.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        let off = Qwen4ExpPrefillLayerSubmit.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(on.cbv2SubmitsPromptLayersEarly)
        #expect(!off.cbv2SubmitsPromptLayersEarly)
        let requests = Self.budgetRequests([(40, 16), (700, 16), (2_100, 12)])
        for depth in [0, 2] {
            for batch in [[requests[1]], requests] {
                let early = try await budgetRun(on, depth: depth, rows: batch.count, batch)
                let whole = try await budgetRun(off, depth: depth, rows: batch.count, batch)
                for request in batch {
                    #expect(early[request.id]?.finishReason == .length, "\(request.id)")
                    #expect(
                        early[request.id]?.tokens == whole[request.id]?.tokens,
                        "depth \(depth) rows \(batch.count) \(request.id)")
                }
            }
        }
        for (target, opens) in [(on, true), (off, false)] {
            let engine = try engine(target: target, rows: 1, mtp: false, maximumSequence: 2560)
            _ = await cbv2SchedCollect(try engine.submit(requests[1]), timeoutSeconds: 120)
            let scopes = engine.loopForTesting.layerSubmissionScopeSteps
            await engine.shutdown()
            #expect((scopes > 0) == opens, "scopes \(scopes)")
        }
    }

    /// The asynchronous indexer release (`Qwen4ExpAsyncIndexerRelease`,
    /// `DARKBLOOM_QWEN4_ASYNC_INDEXER_RELEASE`): a long row alone (the idle
    /// branch then unbinds its side-state), a short row alone and a cohort emit
    /// the same tokens with it on and off; on, side-states were handed off the
    /// engine queue (each engine's shutdown waits for them).
    @Test func testAsyncIndexerReleaseKeepsTokens() async throws {
        let on = Qwen4ExpAsyncIndexerRelease.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        let off = Qwen4ExpAsyncIndexerRelease.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(on.model.layers.contains { $0.selfAttn?.asyncIndexerRelease == true })
        #expect(!off.model.layers.contains { $0.selfAttn?.asyncIndexerRelease == true })
        let requests = Self.budgetRequests([(300, 120), (40, 16), (90, 24)])
        let before = CBv2Qwen4IndexerRelease.snapshot()
        for batch in [[requests[0]], [requests[1]], requests] {
            let released = try await budgetRun(on, depth: 0, rows: batch.count, batch)
            let inline = try await budgetRun(off, depth: 0, rows: batch.count, batch)
            for request in batch {
                #expect(released[request.id]?.finishReason == .length, "\(request.id)")
                #expect(
                    released[request.id]?.tokens == inline[request.id]?.tokens,
                    "rows \(batch.count) \(request.id)")
            }
        }
        #expect(CBv2Qwen4IndexerRelease.snapshot().handed > before.handed)
    }

    /// The GDN window step's float4 state rows (`Qwen4ExpGDNVecState`): the
    /// switch reaches the decoder layers, and plain decode and MTP verify
    /// windows (depth 2), alone and in a cohort, emit the same tokens with it
    /// on and off. (This model's 64-wide GDN heads keep the composed step;
    /// the fused step's bits are `testQwen4GDNVecStateKeepsTheWindowStepBits`
    /// at A3B's head geometry.)
    @Test func testGDNVecStateKeepsTokens() async throws {
        let on = Qwen4ExpGDNVecState.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        let off = Qwen4ExpGDNVecState.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        #expect(on.model.layers.contains { $0.vecGDNState })
        #expect(!off.model.layers.contains { $0.vecGDNState })
        let requests = Self.budgetRequests([(40, 40), (300, 40), (2_100, 24)])
        for depth in [0, 2] {
            for batch in [[requests[1]], requests] {
                let vec = try await budgetRun(on, depth: depth, rows: batch.count, batch)
                let strided = try await budgetRun(off, depth: depth, rows: batch.count, batch)
                for request in batch {
                    #expect(vec[request.id]?.finishReason == .length, "\(request.id)")
                    #expect(
                        vec[request.id]?.tokens == strided[request.id]?.tokens,
                        "depth \(depth) rows \(batch.count) \(request.id)")
                }
            }
        }
    }

    /// Mixed context lengths decoding through one engine
    /// (`Qwen4ExpMultirow.mixedDenseRows` on and off): rows below 1,024 keys
    /// and between 1,024 and 2,047 stay below the 2,048-token budget while
    /// others are past it; every row emits exactly its tokens alone, plain
    /// decode and MTP cohort verify windows of width 3. With the switch off
    /// no step takes the split. This schedule batches at most two of these
    /// rows at a time (the counters are printed), so the split itself is
    /// proven by `testShortMixedBatchFromTheFirstStepAttendsDenseRowsTogether`
    /// and the served mixed-length runs.
    @Test(arguments: [0, 2])
    func testMixedLengthBatchesAttendDenseRowsTogetherWithRowsAloneTokens(depth: Int)
        async throws
    {
        let target = productionAttentionModel()
        let requests = Self.budgetRequests([
            (300, 120), (2_100, 24), (1_200, 120), (40, 120), (2_300, 24),
        ])
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            let alone = try await budgetRun(target, depth: depth, rows: 1, [request])
            expected[request.id] = alone[request.id]?.tokens
        }
        defer { Qwen4ExpMultirow.mixedDenseRowsForTesting = nil }
        Qwen4ExpMultirow.mixedDenseRowsForTesting = true
        let before = Qwen4ExpMixedDenseRowsInvocation.snapshot()
        let together = try await budgetRun(target, depth: depth, rows: 5, requests)
        let after = Qwen4ExpMixedDenseRowsInvocation.snapshot()
        print(
            "qwen4 mixed dense rows depth \(depth): \(before) -> \(after); batched QSA "
                + "\(Qwen4ExpBatchedQSAInvocation.snapshot())")
        #expect(after.denseRows - before.denseRows >= 2 * (after.calls - before.calls))
        for request in requests {
            #expect(together[request.id]?.finishReason == .length, "\(request.id)")
            #expect(
                together[request.id]?.tokens == expected[request.id],
                "split depth \(depth) \(request.id)")
        }
        Qwen4ExpMultirow.mixedDenseRowsForTesting = false
        let off = try await budgetRun(target, depth: depth, rows: 5, requests)
        #expect(Qwen4ExpMixedDenseRowsInvocation.snapshot().calls == after.calls)
        for request in requests {
            #expect(
                off[request.id]?.tokens == expected[request.id], "off depth \(depth) \(request.id)")
        }
        #expect(Qwen4ExpMultirow.mixedDenseRowsKey == "DARKBLOOM_QWEN4_MIXED_DENSE_ROWS")
        #expect(Qwen4ExpMultirow.mixedDenseRowsEnabled(environment: [:]))
        for value in ["0", "false", "off", "no"] {
            #expect(
                !Qwen4ExpMultirow.mixedDenseRowsEnabled(
                    environment: [Qwen4ExpMultirow.mixedDenseRowsKey: value]))
        }
    }

    /// The split from the first decode step: short prompts on the miniature
    /// body with a 64-token budget, so rows 0-2 (9, 23 and 40 tokens) start
    /// dense and row 3 (70) sparse; row 2 crosses the budget after 24 tokens.
    /// Every row emits its tokens alone, with the split on and off.
    @Test func testShortMixedBatchFromTheFirstStepAttendsDenseRowsTogether() async throws {
        let target = model(budget: 64)
        let requests = [9, 23, 40, 70].enumerated().map { index, length in
            CBv2Request(
                id: .init(UInt64(1_010 + index)),
                promptTokens: (0 ..< length).map { 1 + ($0 * (7 + 2 * index) + index) % 61 },
                sampling: .init(temperature: 0), maxTokens: 40)
        }
        func run(_ rows: Int, _ batch: [CBv2Request]) async throws -> [CBv2RequestID: [Int]] {
            let engine = try engine(target: target, rows: rows, mtp: false)
            let streams = try batch.map { (id: $0.id, stream: try engine.submit($0)) }
            var outputs: [CBv2RequestID: [Int]] = [:]
            for item in streams {
                outputs[item.id] = await cbv2SchedCollect(item.stream, timeoutSeconds: 120).tokens
            }
            await engine.shutdown()
            return outputs
        }
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            expected[request.id] = try await run(1, [request])[request.id]
        }
        defer { Qwen4ExpMultirow.mixedDenseRowsForTesting = nil }
        Qwen4ExpMultirow.mixedDenseRowsForTesting = true
        let before = Qwen4ExpMixedDenseRowsInvocation.snapshot()
        let together = try await run(4, requests)
        let after = Qwen4ExpMixedDenseRowsInvocation.snapshot()
        print(
            "qwen4 short mixed batch: \(before) -> \(after); batched QSA "
                + "\(Qwen4ExpBatchedQSAInvocation.snapshot())")
        #expect(after.calls > before.calls)
        for request in requests {
            #expect(together[request.id] == expected[request.id])
        }
        Qwen4ExpMultirow.mixedDenseRowsForTesting = false
        let off = try await run(4, requests)
        #expect(Qwen4ExpMixedDenseRowsInvocation.snapshot().calls == after.calls)
        for request in requests {
            #expect(off[request.id] == expected[request.id])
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

    // MARK: - Positioned dense rows (`DARKBLOOM_QWEN4_POSITIONED_DENSE_ROWS`)
    // DEBUG only: these runs install the test-only negative controls.
    #if DEBUG

    /// A row whose request carries positions (media in its prompt), as the
    /// decode text positions suite builds one: an image span with a negative
    /// delta, or a text-ramp span with a positive one.
    private func positionedRequest(
        id: UInt64, target: Qwen4ExpTextModel, positive: Bool = false
    ) -> CBv2Request {
        let tokens = positive ? [5, 7, 11, 13, 17, 19, 23] : [1, 3, 6, 10, 15, 21, 28, 36, 45, 55]
        let span = positive ? 1 ..< 3 : 2 ..< 8
        let state =
            positive
            ? Qwen4DecodeTextPositionsTests.state(prompt: tokens.count, delta: 7)
            : Qwen4DecodeTextPositionsTests.state(prompt: tokens.count, delta: -5, image: 2 ..< 8)
        return CBv2Request(
            id: .init(id), promptTokens: tokens, sampling: .init(temperature: 0), maxTokens: 14,
            prefixCacheEnabled: false,
            multimodal: Qwen4DecodeTextPositionsTests.media(
                tokens, span: span, positions: state, target: target),
            positionState: state)
    }

    /// Decodes `batch` together (submitted in one engine-queue turn) with
    /// decode text positions on and the switch as given.
    private func positionedRun(
        _ target: Qwen4ExpTextModel, rows: Int, _ batch: [CBv2Request], on: Bool
    ) async throws -> [CBv2RequestID: [Int]] {
        Qwen4ExpMultirow.positionedDenseRowsForTesting = on
        Qwen4PositionedDenseRowsControl.install()
        defer { Qwen4PositionedDenseRowsControl.uninstall() }
        let engine = try engine(target: target, rows: rows, mtp: false)
        engine.loopForTesting.qwen4DecodeTextPositionsActive = true
        let streams = try engine.loopForTesting.onEngineQueueSync {
            try batch.map { (id: $0.id, stream: try engine.submit($0)) }
        }
        var outputs: [CBv2RequestID: [Int]] = [:]
        for item in streams {
            let out = await cbv2SchedCollect(item.stream, timeoutSeconds: 120)
            #expect(out.finishReason == .length, "\(item.id)")
            outputs[item.id] = out.tokens
        }
        await engine.shutdown()
        return outputs
    }

    /// The dense rows' contract (`testConcurrentDensePlainRowsMatchRowsAlone`)
    /// with a positioned row at each batch position and every row below the
    /// budget: with the switch on, the positioned row attends with the dense
    /// rows (the step profiler counts `dense.positioned`); on and off, every
    /// row emits exactly its tokens alone.
    @Test(arguments: [0, 1, 2, 3])
    func testPositionedRowAtEachPositionMatchesRowsAlone(position: Int) async throws {
        defer { Qwen4ExpMultirow.positionedDenseRowsForTesting = nil }
        let target = model(budget: 256)
        var batch = Array(requests().prefix(3))
        batch.insert(positionedRequest(id: 1_101, target: target), at: position)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in batch {
            expected.merge(try await positionedRun(target, rows: 1, [request], on: false)) { $1 }
        }
        let wasEnabled = CBv2StepProfiler.enabled
        defer { CBv2StepProfiler.enabled = wasEnabled }
        CBv2StepProfiler.reset()
        CBv2StepProfiler.enabled = true
        let on = try await positionedRun(target, rows: 4, batch, on: true)
        let onCounts = CBv2StepProfiler.snapshot().mapValues(\.count)
        CBv2StepProfiler.reset()
        let off = try await positionedRun(target, rows: 4, batch, on: false)
        let offCounts = CBv2StepProfiler.snapshot().mapValues(\.count)
        CBv2StepProfiler.reset()
        for request in batch {
            #expect(on[request.id] == expected[request.id], "on at \(position) \(request.id)")
            #expect(off[request.id] == expected[request.id], "off at \(position) \(request.id)")
        }
        #expect((onCounts["v2.qwen4.qsa.dense.positioned"] ?? 0) > 0, "\(onCounts)")
        #expect((offCounts["v2.qwen4.qsa.dense.positioned"] ?? 0) == 0, "\(offCounts)")
        #expect((offCounts["v2.qwen4.qsa.declined.positioned"] ?? 0) > 0, "\(offCounts)")
    }

    /// Two positioned rows (both signs of delta) beside two text rows: with
    /// the switch on every row attends with the dense rows, and every row
    /// emits its tokens alone.
    @Test func testTwoPositionedRowsBesideTextRowsMatchRowsAlone() async throws {
        defer { Qwen4ExpMultirow.positionedDenseRowsForTesting = nil }
        let target = model(budget: 256)
        let batch = [
            positionedRequest(id: 1_111, target: target),
            requests()[0],
            positionedRequest(id: 1_112, target: target, positive: true),
            requests()[1],
        ]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in batch {
            expected.merge(try await positionedRun(target, rows: 1, [request], on: false)) { $1 }
        }
        let on = try await positionedRun(target, rows: 4, batch, on: true)
        for request in batch {
            #expect(on[request.id] == expected[request.id], "\(request.id)")
        }
    }

    /// The control for text rows whose dense call grows: the same text rows
    /// in a dense call of three and of four rows emit the same tokens.
    @Test func testTextRowsInDenseCallsOfThreeAndFourMatch() async throws {
        defer { Qwen4ExpMultirow.positionedDenseRowsForTesting = nil }
        let target = model(budget: 256)
        let three = Array(requests().prefix(3))
        let small = try await positionedRun(target, rows: 3, three, on: false)
        let large = try await positionedRun(target, rows: 4, requests(), on: false)
        for request in three {
            #expect(small[request.id] == large[request.id], "\(request.id)")
        }
    }

    /// A positioned row beside a row past the budget: the dense rows decline
    /// (over the budget) whatever the switch, and every row emits its tokens
    /// alone.
    @Test func testPositionedRowBesideARowPastTheBudgetMatchesRowsAlone() async throws {
        defer { Qwen4ExpMultirow.positionedDenseRowsForTesting = nil }
        let target = model(budget: 16)
        let batch = [positionedRequest(id: 1_121, target: target), requests()[3]]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in batch {
            expected.merge(try await positionedRun(target, rows: 1, [request], on: false)) { $1 }
        }
        let on = try await positionedRun(target, rows: 2, batch, on: true)
        for request in batch {
            #expect(on[request.id] == expected[request.id], "\(request.id)")
        }
    }
    #endif
}
