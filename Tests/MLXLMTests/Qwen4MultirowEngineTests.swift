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

    private func model(budget: Int = 16, maximumSequence: Int = 512) -> Qwen4ExpTextModel {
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
        c.maxPositionEmbeddings = maximumSequence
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

    @Test(.enabled(if: ProcessInfo.processInfo.environment["QSA_MAX_VERIFY_PARITY"] == "1"))
    func maxSparseVerifyModelGateAndParity() throws {
        typealias Sparse = Qwen4ExpBatchedSparseQSA
        let env = ProcessInfo.processInfo.environment
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Max")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17s")
        try #require(Sparse.architectureOverride == nil)
        try #require(env["DARKBLOOM_QWEN4_MTP_DEPTH_POLICY"] == nil)
        try #require(env["DARKBLOOM_QWEN4_SPARSE_BATCH_OPT"] == nil)
        let raw = try #require(env[Sparse.verifyKey])
        try #require(raw == "1" || raw == "0")
        let target = productionAttentionModel()
        let attention = try #require(target.model.layers.compactMap(\.selfAttn).first)
        try #require(attention.batchedSparseRows && attention.batchedSparseSelect)
        #expect(!attention.wideSparseSelect)
        #expect(attention.sparseBatchOptimizations.isEmpty)
        #expect(attention.batchedSparseVerify == (raw == "1"))
        let checks = attention.preCheckSparseRows()
        try #require(checks.checked > 0 && checks.failed == 0)
        for width in 2 ... 6 {
            #expect(
                Sparse.batches(width: width, verify: attention.batchedSparseVerify) == (raw == "1"))
            if raw == "1" {
                #expect(Sparse.check(gqa: 8, dtype: .bfloat16, partitions: 32, width: width))
            }
        }
    }

    /// The pool's segments: small ones by default, so a request's pages lie in many. The
    /// app's hold 64 MB; the joint reads bind at most eight or 17 of them.
    @TaskLocal private static var segmentBytes = 64 << 10

    private func engine(
        target: Qwen4ExpTextModel, rows: Int, mtp: Bool, adaptive: Bool = false,
        maximumSequence: Int = 512, prefold: Bool? = nil, grammar: Bool = false,
        grammarMTP: Bool? = nil, freeSpans: Bool = false, stepCompact: Bool? = nil,
        batchedGrammarVerification: Bool = false, ordinaryHistory: Bool = true,
        defersRecurrentCommits: Bool? = nil, store: CompleteCheckpointFixtureStore? = nil,
        loop: CBv2EngineLoopConfig = .init()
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
                segmentSizeBytes: Self.segmentBytes, layerDTypes: observed.layerDTypes))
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
            // One base for every engine: requests without a seed draw alike.
            sampler: grammar ? CBv2DefaultSampler(fallbackSeed: 4_711) : CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: rows, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 8, enablePrefixCache: store != nil),
            loopConfig: loop,
            admissionConfig: .init(watermarkFraction: 0), completePrefixCache: store,
            mtpDrafter: assistant,
            mtpConfig: .init(
                enabled: mtp, maxDraftTokens: 2, fixedDraftTokens: mtp && !adaptive ? 2 : nil,
                verificationMode: .rectangular, ordinaryDecodeHistory: ordinaryHistory,
                constrainedSpeculation: grammarMTP ?? grammar,
                batchedGrammarVerification: batchedGrammarVerification,
                freeSpanSpeculation: freeSpans,
                defersRecurrentCommits: defersRecurrentCommits))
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
    private final class PathGrammar: CBv2TokenConstraint, @unchecked Sendable {
        let mode: CBv2TokenConstraintMode = .required
        let initialState = 0
        let fallbackTokenID = 0
        let path = [31, 32, 41, 42, 51, 52, 21, 22, 11, 12, 61, 62]
        var maxTokens: Int { path.count }
        private let lock = NSLock()
        private var previews = 0
        var previewCount: Int {
            lock.lock()
            defer { lock.unlock() }
            return previews
        }

        func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
            guard path.indices.contains(state), remainingTokens > 0 else { return [] }
            return [path[state]]
        }

        func nextState(state: Int, tokenID: Int) -> Int? {
            guard path.indices.contains(state), tokenID == path[state] else { return nil }
            return state + 1
        }

        var allowsSpeculativeGrammarPreview: Bool { true }

        func previewNextState(state: Int, tokenID: Int) -> Int? {
            lock.lock()
            previews += 1
            lock.unlock()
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

    /// Rounds of several requests that drafted.
    private func draftedCohortRounds() -> UInt64 {
        CBv2WayCounts.bySize(.drafts).values.reduce(0, +)
    }

    /// Whether a cohort holding a constrained row takes head steps of several
    /// rows. Drawn at finalize, that row's window isn't folded ahead: its first
    /// draft is a step of its own and has no probability in time, so a floor for
    /// the second draft (`DARKBLOOM_QWEN4_MTP_COHORT_SECOND_DRAFT`) ends the round
    /// there. Drawn in the step it is folded like any other row.
    private func draftsConstrainedRowsTogether(masksInStep: Bool) -> Bool {
        masksInStep || Qwen4ExpInlineMTPAssistant.processDraftSettings.secondDraftFloors == nil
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
    /// plain decode. `masksInStep`: drawn inside the step
    /// (`DARKBLOOM_QWEN4_MTP_GRAMMAR_STEP_MASKS`) or at finalize.
    @Test(arguments: [false, true])
    func testGrammarRowInsideAnMTPCohortMatchesRowsAlone(_ masksInStep: Bool) async throws {
        let target = model(budget: 16)
        let (rowsToServe, constrainedID) = grammarCohortRows()
        let expected = try await tokensAlone(rowsToServe, target: target)
        #expect(expected[constrainedID] == PathGrammar().path)

        let draftsBefore = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        let roundsBefore = draftedCohortRounds()
        let together = try engine(target: target, rows: 3, mtp: true, grammar: true)
        together.loopForTesting.mtp?.stepGrammarForTesting = masksInStep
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
        // The constrained row drafted beside its neighbours instead of holding
        // the cohort plain, in three-row head steps.
        #expect(draftedCohortRounds() > roundsBefore)
        if draftsConstrainedRowsTogether(masksInStep: masksInStep) {
            #expect(calls > 0 && rows > 2 * calls, "cohort drafts \(calls) rows \(rows)")
        }
        await together.shutdown()
    }

    @Test func testGrammarRowInsideAnMTPCohortWithBatchedGrammarMatchesSerial() async throws {
        let target = model(budget: 16)
        let (rowsToServe, constrainedID) = grammarCohortRows()
        let expected = try await tokensAlone(rowsToServe, target: target)
        #expect(expected[constrainedID] == PathGrammar().path)
        let grammar = try #require(rowsToServe.last?.tokenConstraint as? PathGrammar)
        for batched in [false, true] {
            let before = grammar.previewCount
            let together = try engine(
                target: target, rows: 3, mtp: true, grammar: true,
                batchedGrammarVerification: batched)
            together.loopForTesting.mtp?.stepGrammarForTesting = false  // it previews as well
            together.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = .some(nil)
            together.loopForTesting.mtp?.constrainedRowsDraftOnlyAloneForTesting = false
            let streams = try rowsToServe.map {
                (id: $0.id, stream: try together.submit($0))
            }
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
                #expect(actual[request.id] == expected[request.id], "\(request.id) \(batched)")
            }
            let metrics = try #require(together.mtpMetricsSnapshot())
            #expect(metrics.draftedTokens > 0)
            if batched {
                #expect(grammar.previewCount > before)
            } else {
                #expect(grammar.previewCount == before)
            }
            await together.shutdown()
        }
    }

    /// Refuses about a quarter of the vocabulary at every position, so the
    /// target's own choice is sometimes allowed and sometimes not. No token is
    /// allowed at `deadState`. `answers`: tells one token without the set and
    /// previews its states, except those behind `blindState`.
    private final class SieveGrammar: CBv2TokenConstraint, @unchecked Sendable {
        let mode: CBv2TokenConstraintMode = .required
        let initialState = 0
        let fallbackTokenID = 0
        let maxTokens = 24
        let deadState: Int?
        let blindState: Int?
        let answers: Bool
        /// Called on the engine's queue whenever a token moves the state.
        var moves: (@Sendable () -> Void)?

        init(answers: Bool, deadState: Int? = nil, blindState: Int? = nil) {
            self.answers = answers
            self.deadState = deadState
            self.blindState = blindState
        }

        private func admits(_ token: Int, _ state: Int) -> Bool {
            state != deadState && (1 ..< 64).contains(token) && (token * 5 + state) % 4 != 1
        }

        func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
            remainingTokens > 0 ? (0 ..< 64).filter { admits($0, state) } : []
        }

        func allows(state: Int, remainingTokens: Int, tokenID: Int) -> Bool? {
            answers ? remainingTokens > 0 && admits(tokenID, state) : nil
        }

        func nextState(state: Int, tokenID: Int) -> Int? {
            moves?()
            return admits(tokenID, state) ? state + 1 : nil
        }

        var allowsSpeculativeGrammarPreview: Bool { answers }

        func previewNextState(state: Int, tokenID: Int) -> Int? {
            state == blindState ? nil : nextState(state: state, tokenID: tokenID)
        }

        func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
            answers && remainingTokens > 0 && state != deadState ? state % 4 : nil
        }
    }

    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_STEP_MASKS`: constrained rows drawn inside
    /// the step, greedy and sampled (seeded and not), beside plain rows and
    /// each other, emit the tokens and the finish reason of plain decode, and
    /// the rounds behind them start from folded drafts. A round whose drafts
    /// cannot be previewed (`blind`) samples at finalize instead, although its
    /// layers are submitted already.
    @Test(arguments: [Float(0), 1], [1, 2, 3])
    func testStepMaskedGrammarRowsMatchRowsAlone(_ temperature: Float, _ rows: Int) async throws {
        let target = model(budget: 16)
        func request(
            _ id: UInt64, _ prompt: [Int], dead: Int? = nil, blind: Int? = nil,
            stop: Set<Int> = [0], seed: UInt64? = nil, constrained: Bool = true
        ) -> CBv2Request {
            .init(
                id: .init(id), promptTokens: prompt,
                sampling: .init(
                    temperature: temperature, topP: 0.95, topK: temperature > 0 ? 20 : 0,
                    seed: seed),
                maxTokens: 24, stopTokens: stop,
                tokenConstraint: constrained
                    ? SieveGrammar(answers: true, deadState: dead, blindState: blind) : nil)
        }
        let prompt = [1, 3, 6, 10, 16, 22, 29]
        let other = [5, 9, 14, 20, 27]
        let first = try await tokensAlone([request(991, prompt, seed: 7)], target: target)[
            .init(991)]
        let stop = try #require(first?.dropFirst(6).first)
        let cohorts: [[CBv2Request]] = [
            [
                request(991, prompt, seed: 7), request(992, other),
                request(993, [2, 4, 8], seed: 3, constrained: false),
            ],
            [request(991, prompt, stop: [0, stop], seed: 7)] + requests().prefix(2),
            [
                request(991, prompt, dead: 9, blind: 4, seed: 7),
                request(993, other, constrained: false), request(992, [2, 4, 8], blind: 11),
            ],
        ].map { Array($0.prefix(rows)) }
        for cohort in cohorts {
            var outputs: [[CBv2RequestID: CBv2SchedCollected]] = []
            for mtp in [false, true] {
                let engine = try engine(
                    target: target, rows: mtp ? rows : 1, mtp: mtp, prefold: true, grammar: true)
                let driver = engine.loopForTesting.mtp
                driver?.cohortMaximumDraftRowsForTesting = .some(nil)
                driver?.constrainedRowsDraftOnlyAloneForTesting = false
                driver?.stepGrammarForTesting = true
                let folds = Qwen4ExpPrefoldInvocation.snapshot()
                let streams = try cohort.map { (id: $0.id, stream: try engine.submit($0)) }
                var collected: [CBv2RequestID: CBv2SchedCollected] = [:]
                for item in streams {
                    collected[item.id] = await cbv2SchedCollect(item.stream, timeoutSeconds: 60)
                }
                outputs.append(collected)
                if let metrics = engine.mtpMetricsSnapshot() {
                    #expect(metrics.draftedTokens > 0)
                    #expect((metrics.controllerFallbacks["grammar_drawn_in_step"] ?? 0) > 0)
                    let after = Qwen4ExpPrefoldInvocation.snapshot()
                    #expect(after.consumed > folds.consumed, "folded rounds")
                }
                await engine.shutdown()
            }
            for request in cohort {
                let (alone, together) = (outputs[0][request.id], outputs[1][request.id])
                #expect(alone?.tokens.isEmpty == false)
                #expect(together?.tokens == alone?.tokens, "\(request.id)")
                #expect(together?.finishReason == alone?.finishReason, "\(request.id)")
            }
        }
    }

    private final class Switches: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func next() -> Int {
            lock.withLock {
                count += 1
                return count
            }
        }
    }

    /// `CBv2EngineLoopConfig.stepMasksMakeWay`: constrained answers are those of
    /// the request alone under masks in the step, without them while another
    /// engine has requests, and when that changes in the middle of them.
    @Test(arguments: [Float(0), 1], [1, 2, 3, 4])
    func testStepMasksMakeWayForAnotherEnginesRequests(_ temperature: Float, _ rows: Int)
        async throws
    {
        enum Neighbor: CaseIterable { case idle, busy, comesAndGoes, notAsked }
        let target = model(budget: 16)
        let prompts = [
            [1, 3, 6, 10, 16, 22, 29], [5, 9, 14, 20, 27], [2, 4, 8], [7, 7, 12, 30],
        ]
        func requests(moves: (@Sendable () -> Void)? = nil) -> [CBv2Request] {
            prompts.prefix(rows).enumerated().map { index, prompt in
                let grammar = SieveGrammar(answers: true)
                grammar.moves = moves
                return .init(
                    id: .init(UInt64(991 + index)), promptTokens: prompt,
                    sampling: .init(
                        temperature: temperature, topP: 0.95, topK: temperature > 0 ? 20 : 0,
                        seed: UInt64(7 + index)),
                    maxTokens: 24, stopTokens: [0], tokenConstraint: grammar)
            }
        }
        let room = CBv2PromptRoom.shared
        let neighbor = NSObject()
        let id = ObjectIdentifier(neighbor)
        room.setLingerForTesting(nanos: 0)
        defer {
            room.remove(id)
            room.setLingerForTesting(nanos: CBv2PromptRoom.defaultLingerNanos)
        }
        func counts() -> (inStep: UInt64, aside: UInt64) {
            func sum(_ way: CBv2WayCounts.Way) -> UInt64 {
                CBv2WayCounts.bySize(way).values.reduce(0, +)
            }
            return (sum(.stepMasks), sum(.stepMasksAside))
        }
        let alone = try await tokensAlone(requests(), target: target)
        #expect(alone.count == rows && alone.values.allSatisfy { !$0.isEmpty })
        for state in Neighbor.allCases {
            var loop = CBv2EngineLoopConfig()
            loop.stepMasksMakeWay = state != .notAsked
            room.publish(hasRequests: state != .idle, of: id)
            let engine = try engine(
                target: target, rows: rows, mtp: true, prefold: true, grammar: true, loop: loop)
            let driver = engine.loopForTesting.mtp
            driver?.cohortMaximumDraftRowsForTesting = .some(nil)
            driver?.constrainedRowsDraftOnlyAloneForTesting = false
            driver?.stepGrammarForTesting = true
            // The rules of the answers being written switch it on the engine's
            // queue, so it changes between the rounds of one answer.
            var changes: (@Sendable () -> Void)?
            if state == .comesAndGoes {
                let switches = Switches()
                changes = {
                    CBv2PromptRoom.shared.publish(hasRequests: switches.next() % 14 < 7, of: id)
                }
            }
            let before = counts()
            let streams = try requests(moves: changes).map {
                (id: $0.id, stream: try engine.submit($0))
            }
            var found: [CBv2RequestID: [Int]] = [:]
            await withTaskGroup(of: (CBv2RequestID, [Int]).self) { group in
                for item in streams {
                    group.addTask {
                        (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60).tokens)
                    }
                }
                for await (id, tokens) in group { found[id] = tokens }
            }
            await engine.shutdown()
            #expect(found == alone, "\(state)")
            let after = counts()
            let (inStep, aside) = (after.inStep - before.inStep, after.aside - before.aside)
            switch state {
            case .idle, .notAsked: #expect(inStep > 0 && aside == 0, "\(state)")
            case .busy: #expect(inStep == 0 && aside > 0, "\(state)")
            case .comesAndGoes:
                #expect(inStep > 0 && aside > 0, "in the step \(inStep), aside \(aside)")
            }
        }
    }

    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_NATURAL`: constrained rows verified by the
    /// target's own tokens, with their next drafts folded in, emit the tokens
    /// and the finish reason of plain decode, whether the grammar allows the
    /// target's choice, refuses it, stops on a stop token or runs dry.
    @Test(arguments: [false, true], [1, 2, 3])
    func testNaturalGrammarRowsMatchRowsAlone(_ answers: Bool, _ rows: Int) async throws {
        let target = model(budget: 16)
        func request(_ id: UInt64, _ prompt: [Int], dead: Int? = nil, stop: Set<Int> = [0])
            -> CBv2Request
        {
            .init(
                id: .init(id), promptTokens: prompt, sampling: .init(temperature: 0),
                maxTokens: 24, stopTokens: stop,
                tokenConstraint: SieveGrammar(answers: answers, deadState: dead))
        }
        let prompt = [1, 3, 6, 10, 16, 22, 29]
        let first = try await tokensAlone([request(991, prompt)], target: target)[.init(991)]
        let stop = try #require(first?.dropFirst(6).first)
        let cohorts: [[CBv2Request]] = [
            [request(991, prompt)] + [request(992, [5, 9, 14, 20, 27])] + requests().prefix(1),
            [request(991, prompt, stop: [0, stop])] + requests().prefix(2),
            [request(991, prompt, dead: 9)] + requests().prefix(2),
        ].map { Array($0.prefix(rows)) }
        for cohort in cohorts {
            var outputs: [[CBv2RequestID: CBv2SchedCollected]] = []
            for mtp in [false, true] {
                let engine = try engine(
                    target: target, rows: mtp ? rows : 1, mtp: mtp, prefold: true, grammar: true)
                let driver = engine.loopForTesting.mtp
                driver?.cohortMaximumDraftRowsForTesting = .some(nil)
                driver?.constrainedRowsDraftOnlyAloneForTesting = false
                driver?.naturalGrammarForTesting = true
                let folds = Qwen4ExpPrefoldInvocation.snapshot()
                let streams = try cohort.map { (id: $0.id, stream: try engine.submit($0)) }
                var collected: [CBv2RequestID: CBv2SchedCollected] = [:]
                for item in streams {
                    collected[item.id] = await cbv2SchedCollect(item.stream, timeoutSeconds: 60)
                }
                outputs.append(collected)
                if let metrics = engine.mtpMetricsSnapshot() {
                    let refused = metrics.controllerFallbacks["grammar_refused_target"] ?? 0
                    let drawn = collected.values.reduce(0) { $0 + $1.tokens.count }
                    #expect(metrics.draftedTokens > 0)
                    #expect(refused > 0 && refused < drawn, "\(refused) of \(drawn)")
                    let after = Qwen4ExpPrefoldInvocation.snapshot()
                    #expect(after.consumed > folds.consumed, "folded rounds")
                }
                await engine.shutdown()
            }
            for request in cohort {
                let (alone, together) = (outputs[0][request.id], outputs[1][request.id])
                #expect(alone?.tokens.isEmpty == false)
                #expect(together?.tokens == alone?.tokens, "\(request.id)")
                #expect(together?.finishReason == alone?.finishReason, "\(request.id)")
            }
        }
    }

    /// The switch is off by default, and sampled, biased or penalized
    /// constrained rows keep the constrained sampler with it on.
    @Test func testNaturalGrammarNeedsTheSwitchAndGreedyRows() async throws {
        let target = model(budget: 16)
        for (natural, sampling, expected) in [
            (nil, CBv2SamplingParams(temperature: 0), false),
            (true, CBv2SamplingParams(temperature: 0), true),
            (true, CBv2SamplingParams(temperature: 0.7, seed: 11), false),
            (true, CBv2SamplingParams(temperature: 0, logitBias: [5: 1]), false),
            (true, CBv2SamplingParams(temperature: 0, presencePenalty: 0.5), false),
        ] as [(Bool?, CBv2SamplingParams, Bool)] {
            let engine = try engine(target: target, rows: 1, mtp: true, grammar: true)
            engine.loopForTesting.mtp?.naturalGrammarForTesting = natural
            let request = CBv2Request(
                id: .init(993), promptTokens: [1, 3, 6, 10, 16, 22, 29], sampling: sampling,
                maxTokens: 24, stopTokens: [0], tokenConstraint: SieveGrammar(answers: true))
            let out = await cbv2SchedCollect(try engine.submit(request), timeoutSeconds: 60)
            #expect(out.tokens.count == 24)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            let refused = metrics.controllerFallbacks["grammar_refused_target"] ?? 0
            #expect((refused > 0) == expected, "\(sampling) \(refused)")
            await engine.shutdown()
        }
    }

    /// `maskWindow` gives every position of a window the mask that `mask`
    /// builds there once the drafts before it are confirmed, and the open one
    /// behind a refused draft or a failed mask; a span row keeps its first.
    @Test func testAWindowsMasksAreThoseOfItsConfirmedDrafts() throws {
        let (first, second) = (CBv2RequestID(995), CBv2RequestID(996))
        let logits = MLXRandom.normal([3, 4, 64], key: MLXRandom.key(5)).asType(.bfloat16)
        for (outputs, drafts) in [
            ([], [2, 3, 4]), ([2, 3], [4, 6, 7]), ([2], [1, 3, 4]), ([2, 3], [4, 4, 6]),
        ] as [([Int], [Int])] {
            let grammar = SieveGrammar(answers: true, deadState: 5)
            func row(_ id: CBv2RequestID, _ outputs: [Int]) -> CBv2SamplerRow {
                .init(
                    id: id, params: .init(temperature: 0), promptTokens: [1],
                    outputTokens: outputs, tokenConstraint: grammar, maxTokens: 24)
            }
            let sampler = CBv2TokenConstraintSampler()
            sampler.configure([row(first, outputs), row(second, outputs)])
            let window = try #require(
                sampler.maskWindow(
                    logits, requestIDs: [first, .init(997), second], spans: [second],
                    drafts: [drafts, [0, 0, 0], drafts]))
            let raised = try #require(window.failures[first])
            #expect(window.failures.count == 1)
            let twin = CBv2TokenConstraintSampler()
            var open = false
            for column in 0 ..< 4 {
                func bits(_ x: MLXArray) -> [Float] { x.asType(.float32).asArray(Float.self) }
                let got = window.logits[0..., column, 0...]
                #expect(bits(got[1]) == bits(logits[1, column]))
                twin.configure([row(second, outputs)])
                let span = twin.mask(logits[2 ..< 3, column, 0...], requestIDs: [second])
                #expect(bits(got[2]) == bits(span[0]))
                let raw = logits[0 ..< 1, column, 0...]
                if open {
                    #expect(bits(got[0]) == bits(raw[0]) && raised[column] == nil)
                    continue
                }
                twin.requestDidFinish(first)
                twin.configure([row(first, outputs + drafts.prefix(column))])
                #expect(bits(got[0]) == bits(twin.mask(raw, requestIDs: [first])[0]), "\(column)")
                #expect(raised[column] == twin.failure(for: first))
                if column < 3 {
                    let state = outputs.count + column
                    open = grammar.nextState(state: state, tokenID: drafts[column]) == nil
                }
            }
        }
    }

    /// `admits` is membership in the set that the mask is built from.
    @Test func testAdmitsIsTheMasksSet() {
        for answers in [false, true] {
            let id = CBv2RequestID(994)
            let grammar = SieveGrammar(answers: answers, deadState: 3)
            let sampler = CBv2TokenConstraintSampler()
            for outputs in [[], [2], [2, 3], [2, 3, 4], [2, 1]] {
                sampler.configure([
                    .init(
                        id: id, params: .init(temperature: 0), promptTokens: [1],
                        outputTokens: outputs, tokenConstraint: grammar, maxTokens: 24)
                ])
                let admitted = (-1 ... 64).filter { sampler.admits($0, id: id, vocab: 64) }
                let masked = sampler.mask(MLXArray.zeros([1, 64]), requestIDs: [id])
                    .asArray(Float.self)
                let open = (0 ..< 64).filter { masked[$0] == 0 }
                #expect(admitted == (sampler.failure(for: id) == nil ? open : []), "\(outputs)")
                sampler.requestDidFinish(id)
            }
        }
    }

    /// Without grammar-aware MTP the constrained row is ineligible, so no MTP
    /// round runs while it is in the decode cohort (batched masks on or off).
    /// Once it has finished, its unconstrained neighbours may speculate.
    @Test func testBatchedGrammarFlagKeepsGrammarCohortPlainWithoutGrammarOptIn() async throws {
        let target = model(budget: 16)
        let (rowsToServe, constrainedID) = grammarCohortRows()
        let expected = try await tokensAlone(rowsToServe, target: target)
        #expect(expected[constrainedID] == PathGrammar().path)
        let grammar = try #require(rowsToServe.last?.tokenConstraint as? PathGrammar)
        for batched in [false, true] {
            let before = grammar.previewCount
            let together = try engine(
                target: target, rows: 3, mtp: true, grammar: true, grammarMTP: false,
                batchedGrammarVerification: batched)
            let mtp = try #require(together.loopForTesting.mtp)
            mtp.cohortMaximumDraftRowsForTesting = .some(nil)
            // Called on the engine queue for every plan that would run a round.
            let rounds = PlannedRounds()
            let scheduler = together.loopForTesting.scheduler
            mtp.planDepthLimitForTesting = { _ in
                rounds.record(
                    withConstrainedRow: scheduler.running.contains {
                        !$0.isPaused && !$0.cancelRequested && $0.isDecodeReady
                            && $0.request.tokenConstraint != nil
                    })
                return nil
            }
            try await Task.sleep(nanoseconds: 50_000_000)
            together.loopForTesting.setIdleKickWindowForTesting(
                quietNanos: 50_000_000, capNanos: 500_000_000)
            let streams = try rowsToServe.map {
                (id: $0.id, stream: try together.submit($0))
            }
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
                #expect(actual[request.id] == expected[request.id], "\(request.id) \(batched)")
            }
            let metrics = try #require(together.mtpMetricsSnapshot())
            #expect(rounds.withConstrainedRow == 0, "\(batched)")
            #expect(metrics.serialVerificationRounds == 0)
            #expect(metrics.controllerFallbacks["grammar_cohort"] == nil)
            #expect(grammar.previewCount == before)
            await together.shutdown()
        }
    }

    /// Rounds planned by the MTP driver, split by whether a constrained row
    /// was among the plan's decode rows.
    private final class PlannedRounds: @unchecked Sendable {
        private let lock = NSLock()
        private var counts = (total: 0, withConstrainedRow: 0)
        var total: Int { lock.withLock { counts.total } }
        var withConstrainedRow: Int { lock.withLock { counts.withConstrainedRow } }

        func record(withConstrainedRow: Bool) {
            lock.withLock {
                counts.total += 1
                if withConstrainedRow { counts.withConstrainedRow += 1 }
            }
        }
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
        // `GROUPS` says the same with `0` as off; the older key wins where it is set.
        let groups = "DARKBLOOM_QWEN4_MTP_GRAMMAR_GROUPS"
        let older = "DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE"
        for (environment, alone) in [
            ([:], true), ([groups: "1"], false), ([groups: "0"], true), ([groups: "on"], true),
            ([older: "0"], false), ([groups: "0", older: "0"], false),
            ([groups: "1", older: "1"], true), ([groups: "1", older: ""], false),
        ] as [([String: String], Bool)] {
            #expect(Qwen4ExpInlineMTPAssistant.grammarAlone(environment) == alone, "\(environment)")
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
    /// rows emit exactly their tokens alone, drawn inside the step or at finalize.
    @Test(arguments: [false, true])
    func testGrammarRowDraftsBesideOneNeighbour(_ masksInStep: Bool) async throws {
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
        let roundsBefore = draftedCohortRounds()
        let pair = try engine(target: target, rows: 2, mtp: true, grammar: true)
        let mtp = try #require(pair.loopForTesting.mtp)
        #expect(mtp.constrainedRowsDraftOnlyAlone == A.grammarAlone)
        #expect(mtp.constrainedRowsMaximumDraftRows == (A.grammarPair ? 2 : 1))
        guard A.grammarAlone, A.grammarPair else {
            await pair.shutdown()
            return
        }
        mtp.stepGrammarForTesting = masksInStep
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
        // The grammar row drafted beside its neighbour, in two-row head steps.
        #expect(draftedCohortRounds() > roundsBefore)
        if draftsConstrainedRowsTogether(masksInStep: masksInStep) {
            #expect(calls > 0 && rows > calls, "cohort drafts \(calls) rows \(rows)")
        }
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

    /// A submitted draft step left out of the target's submission, and the head's history kept
    /// twice: the same tokens for one to three requests, and the way really taken.
    @Test(arguments: [1, 2, 3], [CBv2WayCounts.Way.draftsSubmittedOnce, .historyInTurn])
    func testDraftHistoryAppendsKeepTheTokens(rows: Int, way: CBv2WayCounts.Way) async throws {
        defer {
            CBv2MTPDraftsSubmittedOnce.override = nil
            Qwen4ExpInlineMTPAssistant.historyInTurnForTesting = nil
        }
        func tokens(
            _ on: Bool, _ target: Qwen4ExpTextModel
        ) async throws -> [CBv2RequestID: [Int]] {
            CBv2MTPDraftsSubmittedOnce.override = on && way == .draftsSubmittedOnce
            Qwen4ExpInlineMTPAssistant.historyInTurnForTesting = on && way == .historyInTurn
            let engine = try engine(target: target, rows: rows, mtp: true, prefold: true)
            engine.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = .some(nil)
            let streams = try requests().prefix(rows).map { request in
                var longer = request
                longer.maxTokens = 48
                return (id: request.id, stream: try engine.submit(longer))
            }
            var out: [CBv2RequestID: [Int]] = [:]
            await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
                for item in streams {
                    group.addTask {
                        (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 60))
                    }
                }
                for await (id, collected) in group {
                    #expect(collected.finishReason == .length, "\(id)")
                    out[id] = collected.tokens
                }
            }
            await engine.shutdown()
            return out
        }
        func taken() -> UInt64 {
            CBv2WayCounts.bySize(way).values.reduce(0, +)
        }
        for budget in [16, 256] {
            let target = model(budget: budget)
            let start = taken()
            let today = try await tokens(false, target)
            #expect(today.count == rows)
            #expect(taken() == start)
            #expect(try await tokens(true, target) == today, "budget \(budget)")
            #expect(taken() > start, "budget \(budget)")
        }
    }

    /// Dense windows of 1,024 stored tokens and more in one call: the same tokens for a request
    /// alone and in groups, across 1,024 and across the 2,048-token budget, and the way taken.
    @Test(
        .enabled(if: GPU.deviceInfo().architecture == "applegpu_g17d"),
        arguments: [
            [1_005], [1_400], [2_020], [1_400, 1_100], [1_005, 1_400, 2_020],
            [2_100, 2_200, 1_400],
            [2_100, 1_005, 1_990],
        ])
    func testDenseWindows1KKeepTheTokens(_ prompts: [Int]) async throws {
        let target = productionAttentionModel()
        defer { PagedCausalVectorVerify.twoPassOverride = nil }
        func tokens(_ on: Bool) async throws -> [CBv2RequestID: [Int]] {
            PagedCausalVectorVerify.twoPassOverride = on
            if on { #expect(try Qwen4DenseWindow1K.preCheck() == true) }
            let engine = try engine(
                target: target, rows: prompts.count, mtp: true, maximumSequence: 4_096,
                prefold: true)
            engine.loopForTesting.mtp?.cohortMaximumDraftRowsForTesting = .some(nil)
            let streams = try prompts.enumerated().map { index, length in
                let request = CBv2Request(
                    id: .init(UInt64(700 + index)),
                    promptTokens: (0 ..< length).map { 1 + ($0 * (7 + 2 * index) + index) % 61 },
                    sampling: .init(temperature: 0), maxTokens: 64)
                return (id: request.id, stream: try engine.submit(request))
            }
            var out: [CBv2RequestID: [Int]] = [:]
            await withTaskGroup(of: (CBv2RequestID, CBv2SchedCollected).self) { group in
                for item in streams {
                    group.addTask {
                        (item.id, await cbv2SchedCollect(item.stream, timeoutSeconds: 120))
                    }
                }
                for await (id, collected) in group {
                    #expect(collected.finishReason == .length, "\(id)")
                    out[id] = collected.tokens
                }
            }
            await engine.shutdown()
            return out
        }
        func taken() -> UInt64 { CBv2WayCounts.bySize(.denseWindow1K).values.reduce(0, +) }
        let start = taken()
        let today = try await tokens(false)
        #expect(today.count == prompts.count)
        #expect(taken() == start)
        #expect(try await tokens(true) == today)
        #expect(taken() > start)
        Memory.clearCache()
    }

    // MARK: - Requests with images

    /// A request as a served image request arrives: causal spans over
    /// embeddings that are not its own tokens', three-plane positions inside
    /// the spans, and text positions shifted by `delta` after them.
    private func imageRequest(
        _ id: UInt64, length: Int, spans: [Range<Int>], delta: Int32, maxTokens: Int,
        sampling: CBv2SamplingParams = .init(temperature: 0), target: Qwen4ExpTextModel
    ) -> CBv2Request {
        let tokens = (0 ..< length).map { 1 + ($0 * (5 + 2 * Int(id % 7)) + Int(id)) % 61 }
        var planes = (0 ..< 3).map { _ in (0 ..< length).map { Int32($0) } }
        for span in spans {
            let height = max(1, span.count / 4)
            for (offset, position) in span.enumerated() {
                planes[0][position] = Int32(span.lowerBound)
                planes[1][position] = Int32(span.lowerBound + offset / 4 % height)
                planes[2][position] = Int32(span.lowerBound + offset % 4)
            }
        }
        if let end = spans.last?.upperBound {
            for plane in 0 ..< 3 {
                for position in end ..< length { planes[plane][position] = Int32(position) + delta }
            }
        }
        let positions = CBv2PositionState(
            promptPositionIds: MLXArray(planes.flatMap { $0 }, [3, 1, length]),
            decodeDeltas: [delta])
        let hidden = target.configuration.hiddenSize
        let embeddings = spans.enumerated().map { index, span in
            (MLXRandom.normal([span.count, hidden], key: MLXRandom.key(id &* 31 &+ UInt64(index)))
                * 0.5).asType(.bfloat16)
        }
        eval(embeddings + [positions.promptPositionIds])
        return CBv2Request(
            id: .init(id), promptTokens: tokens, sampling: sampling, maxTokens: maxTokens,
            prefixCacheEnabled: false,
            multimodal: CBv2MultimodalInput(
                spans: spans.map { .init(tokenOffset: $0.lowerBound, length: $0.count) },
                attention: .causal, positionState: positions
            ) { embeddings },
            positionState: positions)
    }

    private func textRequest(
        _ id: UInt64, length: Int, maxTokens: Int,
        sampling: CBv2SamplingParams = .init(temperature: 0)
    ) -> CBv2Request {
        .init(
            id: .init(id),
            promptTokens: (0 ..< length).map { 1 + ($0 * (5 + 2 * Int(id % 7)) + Int(id)) % 61 },
            sampling: sampling, maxTokens: maxTokens, prefixCacheEnabled: false)
    }

    private final class CarriedRows: @unchecked Sendable {
        private let lock = NSLock()
        private var counts: [CBv2RequestID: Int] = [:]
        func record(_ id: CBv2RequestID) { lock.withLock { counts[id, default: 0] += 1 } }
        func count(_ id: CBv2RequestID) -> Int { lock.withLock { counts[id] ?? 0 } }
    }

    private struct ImageRun {
        var outputs: [CBv2RequestID: CBv2SchedCollected] = [:]
        var carried = CarriedRows()
        var drafted = 0
        var accepted = 0
    }

    private func imageEngine(
        _ target: Qwen4ExpTextModel, rows: Int, drafts: Bool, imageDrafts: Bool? = true,
        onlyAlone: Bool?, adaptive: Bool = false, maximumSequence: Int = 512,
        store: CompleteCheckpointFixtureStore? = nil
    ) throws -> EngineV2 {
        try Qwen4ExpInlineMTPAssistant.$imageRequestsOverride.withValue(imageDrafts) {
            try Qwen4ExpInlineMTPAssistant.$imageAloneOverride.withValue(onlyAlone) {
                try engine(
                    target: target, rows: rows, mtp: drafts, adaptive: adaptive,
                    maximumSequence: maximumSequence, grammar: true, grammarMTP: false,
                    store: store)
            }
        }
    }

    /// `groups` are submitted in turn: each after the previous group's first
    /// request finished, so rows join and leave a running batch.
    private func imageRun(
        _ target: Qwen4ExpTextModel, groups: [[CBv2Request]], rows: Int, drafts: Bool,
        imageDrafts: Bool? = true, onlyAlone: Bool? = false, textPositions: Bool = true,
        adaptive: Bool = false, maximumSequence: Int = 512
    ) async throws -> ImageRun {
        let engine = try imageEngine(
            target, rows: rows, drafts: drafts, imageDrafts: imageDrafts, onlyAlone: onlyAlone,
            adaptive: adaptive, maximumSequence: maximumSequence)
        let loop = engine.loopForTesting
        loop.qwen4DecodeTextPositionsActive = textPositions
        var run = ImageRun()
        let carried = run.carried
        loop.onEngineQueueSync {
            loop.mtp?.carryStoredObserverForTesting = { carried.record($0.id) }
        }
        var streams: [(id: CBv2RequestID, task: Task<CBv2SchedCollected, Never>)] = []
        for group in groups {
            let started = streams.count
            for request in group {
                let stream = try engine.submit(request)
                streams.append(
                    (request.id, Task { await cbv2SchedCollect(stream, timeoutSeconds: 300) }))
            }
            _ = await streams[started].task.value
        }
        for item in streams { run.outputs[item.id] = await item.task.value }
        if let metrics = engine.mtpMetricsSnapshot() {
            run.drafted = metrics.draftedTokens
            run.accepted = metrics.acceptedTokens
        }
        #expect(loop.mtp?.requestStateCountForTesting ?? 0 == 0, "assistant states released")
        await engine.shutdown()
        return run
    }

    private func expectTokens(
        _ run: ImageRun, _ expected: [CBv2RequestID: [Int]], _ label: String
    ) {
        for (id, tokens) in expected {
            #expect(run.outputs[id]?.finishReason == .length, "\(label) \(id)")
            #expect(run.outputs[id]?.tokens == tokens, "\(label) \(id)")
        }
    }

    /// One image, several images and text: every request emits the tokens of a
    /// run without a drafter, alone, beside each other, and as rows join and
    /// leave. Greedy and seeded. Sparse (`budget` 16) and dense attention, both
    /// position forms. Image requests really draft.
    @Test(arguments: [16, 256], [true, false])
    func testImageRequestsDraftAndEveryRowKeepsItsTokens(budget: Int, textPositions: Bool)
        async throws
    {
        let target = model(budget: budget)
        let seeded = CBv2SamplingParams(temperature: 0.8, topP: 0.95, topK: 20, seed: 4242)
        let images = [
            imageRequest(
                801, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 60, target: target),
            imageRequest(
                802, length: 70, spans: [2 ..< 14, 18 ..< 34, 40 ..< 60], delta: -23,
                maxTokens: 90, target: target),
            imageRequest(
                803, length: 33, spans: [1 ..< 32], delta: 6, maxTokens: 40, sampling: seeded,
                target: target),
        ]
        let texts = [
            textRequest(811, length: 23, maxTokens: 80),
            textRequest(812, length: 50, maxTokens: 30, sampling: seeded),
        ]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in images + texts {
            let plain = try await imageRun(
                target, groups: [[request]], rows: 1, drafts: false, textPositions: textPositions)
            expected[request.id] = plain.outputs[request.id]?.tokens
            #expect(plain.outputs[request.id]?.tokens.count == request.maxTokens)
        }
        for request in images {
            let alone = try await imageRun(
                target, groups: [[request]], rows: 1, drafts: true, textPositions: textPositions)
            expectTokens(alone, [request.id: expected[request.id]!], "alone")
            #expect(alone.drafted > 0 && alone.carried.count(request.id) > 0, "\(request.id)")
        }
        let batches: [(String, [[CBv2Request]])] = [
            ("beside text", [[images[0], texts[0]]]),
            ("beside an image request", [[images[0], images[1]]]),
            ("joining and leaving", [[texts[1], images[1]], [images[2], texts[0]], [images[0]]]),
            ("all", [[images[0], texts[0], images[1], texts[1]], [images[2]]]),
        ]
        for (label, groups) in batches {
            let run = try await imageRun(
                target, groups: groups, rows: 4, drafts: true, textPositions: textPositions)
            let ids = Set(groups.flatMap { $0 }.map(\.id))
            expectTokens(run, expected.filter { ids.contains($0.key) }, label)
            #expect(run.drafted > 0, "\(label)")
            for request in images where ids.contains(request.id) {
                #expect(run.carried.count(request.id) > 0, "\(label) \(request.id)")
            }
            print(
                "qwen4 images budget=\(budget) text positions=\(textPositions) \(label): "
                    + "drafted \(run.drafted) accepted \(run.accepted)")
        }
    }

    /// Two text rows, no pause: a drafted window of one reaches past the
    /// indexer budget, so both rows append one by one; the plain step after it
    /// is still within the budget and goes back to the bank. The longer row
    /// reads that index a few tokens later, the other when it crosses itself.
    @Test func testTextRowsKeepTheirIndexWhenADraftedWindowReachesTheBudget() async throws {
        let target = productionAttentionModel()
        for (longer, shorter) in [(2_020, 1_700), (2_031, 1_902), (1_987, 1_655)] {
            let pair = [
                textRequest(UInt64(longer), length: longer, maxTokens: 260),
                textRequest(UInt64(shorter), length: shorter, maxTokens: 480),
            ]
            var expected: [CBv2RequestID: [Int]] = [:]
            for request in pair {
                let engine = try engine(target: target, rows: 1, mtp: false, maximumSequence: 2560)
                expected[request.id] =
                    await cbv2SchedCollect(try engine.submit(request), timeoutSeconds: 120).tokens
                #expect(expected[request.id]?.count == request.maxTokens)
                await engine.shutdown()
            }
            let engine = try engine(target: target, rows: 2, mtp: true, maximumSequence: 2560)
            // Every other plan drafts: a window across the budget is followed by
            // a one-token step before the row is past it.
            final class Turns: @unchecked Sendable { var plans = 0 }
            let turns = Turns()
            try #require(engine.loopForTesting.mtp).planDepthLimitForTesting = { _ in
                turns.plans += 1
                return turns.plans % 2 == 0 ? 0 : nil
            }
            let streams = try pair.map { (id: $0.id, stream: try engine.submit($0)) }
            for item in streams {
                let tokens = await cbv2SchedCollect(item.stream, timeoutSeconds: 120).tokens
                let reference = try #require(expected[item.id])
                let part = zip(tokens, reference).enumerated().first { $1.0 != $1.1 }?.offset
                #expect(
                    tokens == reference,
                    "\(item.id): parts at \(part ?? -1) of \(reference.count)")
            }
            #expect((engine.mtpMetricsSnapshot()?.draftedTokens ?? 0) > 0)
            await engine.shutdown()
        }
    }

    /// Two text rows share an index bank. One is paused (a client that reads
    /// slowly) while the other goes on alone, whose appends go into the arrays
    /// the bank handed out; then both go on together and cross the 2,048-token
    /// indexer budget, where the index is first read. The bank they return to
    /// must hold the rows appended without it.
    @Test(arguments: [true, false])
    func testTextRowsKeepTheirIndexAcrossAPause(drafts: Bool) async throws {
        let target = productionAttentionModel()
        let steady = textRequest(895, length: 1_820, maxTokens: 420)
        let paused = textRequest(896, length: 1_760, maxTokens: 460)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in [steady, paused] {
            let engine = try engine(target: target, rows: 1, mtp: false, maximumSequence: 2560)
            expected[request.id] =
                await cbv2SchedCollect(try engine.submit(request), timeoutSeconds: 120).tokens
            await engine.shutdown()
        }
        let engine = try engine(target: target, rows: 2, mtp: drafts, maximumSequence: 2560)
        let loop = engine.loopForTesting
        let other = try engine.submit(paused)
        let rest = Task { await cbv2SchedCollect(other, timeoutSeconds: 120).tokens }
        var written: [Int] = []
        var pausedAt: Int?
        var aloneTokens = 0
        for await event in try engine.submit(steady) {
            if case .delta(_, let tokens, _) = event { written.append(contentsOf: tokens) }
            if pausedAt == nil, written.count >= 30 {
                loop.setPaused(paused.id, true)
                pausedAt = written.count
            } else if let at = pausedAt, aloneTokens == 0, written.count >= at + 60 {
                aloneTokens = written.count - at
                loop.setPaused(paused.id, false)
            }
            if case .finished = event { break }
        }
        let resumed = await rest.value
        await engine.shutdown()
        #expect(aloneTokens >= 60 && steady.promptTokens.count + 30 + aloneTokens < 2_048)
        for (tokens, id, count) in [
            (written, steady.id, steady.maxTokens), (resumed, paused.id, paused.maxTokens),
        ] {
            let reference = try #require(expected[id])
            #expect(reference.count == count)
            let part = zip(tokens, reference).enumerated().first { $1.0 != $1.1 }?.offset
            #expect(
                tokens == reference,
                "\(id) drafts=\(drafts): parts at \(part ?? -1) of \(reference.count)")
        }
    }

    /// Runs `job` beside `text` and takes the memory away while the job writes, or
    /// waits: the scheduler sends the job back to the queue, where it is read again
    /// with what it has written. Then there is room again.
    private func runOutOfMemory(
        _ target: Qwen4ExpTextModel, job: CBv2Request, text: CBv2Request, drafts: Bool,
        prepare: (SchedulerV2) -> Void = { _ in },
        isDue: @escaping (CBv2ScheduledRequest) -> Bool = { $0.generatedTokenCount >= 70 }
    ) async throws -> [CBv2RequestID: [Int]] {
        let engine = try imageEngine(target, rows: 4, drafts: drafts, onlyAlone: false)
        let loop = engine.loopForTesting
        let admission = try #require(loop.capacity as? AdmissionV2)
        let whole = admission.bytesCapacity
        loop.onEngineQueueSync {
            // This backend reserves a whole answer at once, which leaves nothing to
            // run out of later; token by token there is.
            loop.scheduler.reserveFullSequenceTokens = false
            prepare(loop.scheduler)
        }
        let first = try engine.submit(job)
        let task = Task { await cbv2SchedCollect(first, timeoutSeconds: 60).tokens }
        while loop.onEngineQueueSync({
            (loop.scheduler.record(for: job.id)?.generatedTokenCount ?? 0) < 66
        }) {
            try await Task.sleep(for: .milliseconds(1))
        }
        var written: [Int] = []
        var isShort = false
        var sentBack = false
        for await event in try engine.submit(text) {
            if case .delta(_, let tokens, _) = event { written.append(contentsOf: tokens) }
            if case .finished = event { break }
            loop.onEngineQueueSync {
                if !isShort, let row = loop.scheduler.record(for: job.id), isDue(row) {
                    // No byte more than is in use now.
                    isShort = true
                    admission.updateBytesCapacity(
                        admission.snapshot(activeRequests: 0, waitingRequests: 0, activeTokens: 0)
                            .kvBytesReserved)
                } else if isShort, !sentBack, engine.preemptionCount > 0 {
                    sentBack = true
                    #expect(loop.scheduler.record(for: job.id)?.isPaused == false)
                    admission.updateBytesCapacity(whole)
                }
            }
        }
        loop.onEngineQueueSync { admission.updateBytesCapacity(whole) }
        #expect(isShort && sentBack, "short \(isShort), sent back \(sentBack)")
        let tokens = [job.id: await task.value, text.id: written]
        await engine.shutdown()
        return tokens
    }

    /// An image request that loses its memory while it writes goes back to the
    /// queue and is read again with its answer so far, whose positions the prompt
    /// doesn't have. It keeps the tokens it has alone.
    @Test(arguments: [true, false])
    func testAnImageRequestThatLosesItsMemoryKeepsItsTokens(drafts: Bool) async throws {
        let target = model(budget: 256)
        let job = imageRequest(
            805, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 200, target: target)
        // The scheduler takes memory from the lowest priority first.
        var text = textRequest(815, length: 23, maxTokens: 220)
        text.priority = 1
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in [job, text] {
            let plain = try await imageRun(target, groups: [[request]], rows: 1, drafts: false)
            expected[request.id] = plain.outputs[request.id]?.tokens
        }
        let actual = try await runOutOfMemory(target, job: job, text: text, drafts: drafts)
        #expect(actual == expected)
    }

    /// Short answers write first: two image jobs that write together wait while a
    /// text that joins them writes its first tokens alone, then all three go on.
    /// Every request keeps the tokens it has alone, greedy and seeded, with
    /// drafts and without.
    @Test(arguments: [16, 256], [true, false])
    func testShortAnswersWriteFirstAndEveryRowKeepsItsTokens(budget: Int, drafts: Bool) async throws
    {
        let target = model(budget: budget)
        let seeded = CBv2SamplingParams(temperature: 0.8, topP: 0.95, topK: 20, seed: 4242)
        let jobs = [
            imageRequest(
                801, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 240, target: target),
            imageRequest(
                802, length: 70, spans: [2 ..< 14, 18 ..< 34], delta: -23, maxTokens: 260,
                sampling: seeded,
                target: target),
        ]
        let texts = [
            textRequest(811, length: 23, maxTokens: 90),
            textRequest(812, length: 50, maxTokens: 50, sampling: seeded),
        ]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in jobs + texts {
            let plain = try await imageRun(target, groups: [[request]], rows: 1, drafts: false)
            expected[request.id] = plain.outputs[request.id]?.tokens
            #expect(expected[request.id]?.count == request.maxTokens)
        }
        // Off; one long wait; waits broken by a common step every 5 ms.
        for (first, breath) in [(0, nil), (40, nil), (40, .milliseconds(5))] as [(Int, Duration?)] {
            let engine = try imageEngine(target, rows: 4, drafts: drafts, onlyAlone: false)
            let loop = engine.loopForTesting
            loop.onEngineQueueSync {
                loop.scheduler.config.shortAnswersFirstTokens = first
                loop.scheduler.config.shortAnswersFirstBreath = breath
                loop.scheduler.config.arrivalOrderShortPromptTokens = 16_384
                loop.scheduler.fixedPrefillChunkGrid = chunk
                loop.scheduler.disarmsSoloStripe = true
            }
            let beside = try engine.submit(jobs[1])
            let second = Task { await cbv2SchedCollect(beside, timeoutSeconds: 120).tokens }
            var written: [Int] = []
            var joined: [(id: CBv2RequestID, task: Task<[Int], Never>)] = []
            for await event in try engine.submit(jobs[0]) {
                if case .delta(_, let tokens, _) = event { written.append(contentsOf: tokens) }
                // One text joins, the other later, after the jobs have gone on.
                if joined.count < texts.count, written.count >= 80 + 70 * joined.count {
                    let text = texts[joined.count]
                    let stream = try engine.submit(text)
                    joined.append(
                        (
                            text.id,
                            Task { await cbv2SchedCollect(stream, timeoutSeconds: 120).tokens }
                        ))
                }
                if case .finished = event { break }
            }
            var actual = [jobs[0].id: written, jobs[1].id: await second.value]
            for item in joined { actual[item.id] = await item.task.value }
            let waits = loop.onEngineQueueSync { loop.scheduler.shortAnswersFirstWaits }
            #expect(first == 0 ? waits == 0 : waits >= 2, "\(waits) waits")
            await engine.shutdown()
            for (id, tokens) in expected {
                let part = zip(actual[id] ?? [], tokens).enumerated().first { $1.0 != $1.1 }?.offset
                #expect(
                    actual[id] == tokens,
                    "\(id) first=\(first) breath=\(breath.map { "\($0)" } ?? "none") drafts=\(drafts): parts at \(part ?? -1)"
                )
            }
        }
    }

    /// Memory runs out while an image job waits for a text: back in the queue it no
    /// longer waits. Once there is room again it goes on, and both keep the tokens
    /// they have alone.
    @Test(arguments: [true, false])
    func testAWaitingJobThatLosesItsMemoryGoesOn(drafts: Bool) async throws {
        let target = model(budget: 256)
        let job = imageRequest(
            805, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 200, target: target)
        var text = textRequest(815, length: 23, maxTokens: 220)
        text.priority = 1
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in [job, text] {
            let plain = try await imageRun(target, groups: [[request]], rows: 1, drafts: false)
            expected[request.id] = plain.outputs[request.id]?.tokens
        }
        let grid = chunk
        let actual = try await runOutOfMemory(
            target, job: job, text: text, drafts: drafts,
            prepare: {
                $0.config.shortAnswersFirstTokens = 200
                $0.config.arrivalOrderShortPromptTokens = 16_384
                $0.fixedPrefillChunkGrid = grid
                $0.disarmsSoloStripe = true
            }, isDue: \.isPaused)
        #expect(actual == expected)
    }

    /// The switch off: an image request never carries or drafts and holds the
    /// text request beside it plain while it decodes, as before; same tokens.
    @Test func testImageRequestsSwitchOffKeepsTheEarlierPlans() async throws {
        let target = model(budget: 256)
        let image = imageRequest(
            821, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 60, target: target)
        let text = textRequest(822, length: 23, maxTokens: 40)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in [image, text] {
            expected[request.id] =
                try await imageRun(target, groups: [[request]], rows: 1, drafts: false)
                .outputs[request.id]?.tokens
        }
        let off = try await imageRun(
            target, groups: [[image, text]], rows: 2, drafts: true, imageDrafts: false)
        expectTokens(off, expected, "off")
        #expect(off.carried.count(image.id) == 0)
        let alone = try await imageRun(
            target, groups: [[image]], rows: 1, drafts: true, imageDrafts: false)
        #expect(alone.drafted == 0)
        expectTokens(alone, [image.id: expected[image.id]!], "off, alone")
    }

    /// The same picture and prompt under every `id`, saved and restored.
    private func savedImageRequest(
        _ id: UInt64, maxTokens: Int, target: Qwen4ExpTextModel
    ) throws -> CBv2Request {
        var request = imageRequest(
            851, length: 3 * chunk + 5, spans: [4 ..< 28], delta: -11, maxTokens: maxTokens,
            target: target)
        request.id = .init(id)
        request.prefixCacheEnabled = true
        request.cacheSalt = "tenant"
        request.prefixCacheReceiptID = .init(1000 + id)
        request.hybridPrefixIdentity = try .init(digest: Data(repeating: 0x71, count: 32))
        return request
    }

    private struct GroupSteps {
        /// Per engine step from the one that finds `second` admitted to its
        /// last: tokens `first` gained in that step, tokens `second` has.
        var together: [[Int]] = []
        /// Tokens `first` gained in each step after `second` left.
        var after: [Int] = []
        /// Drafted tokens before `second` joined, from the step after that to
        /// its last, and in the steps after.
        var drafted: [Int] = []
        var outputs: [CBv2RequestID: [Int]] = [:]
        var reused = 0
        var saved: [[Int]] = []
    }

    /// `second` joins once `first` has ten tokens and leaves long before it
    /// ends. The engine runs one step at a time.
    private func groupSteps(
        _ target: Qwen4ExpTextModel, first: CBv2Request, second: CBv2Request, imageDrafts: Bool,
        archives: [CompleteCheckpointFixtureStore.Archive] = []
    ) async throws -> GroupSteps {
        let store = CompleteCheckpointFixtureStore(archives: archives, segmentBytes: 1 << 20)
        let engine = try imageEngine(
            target, rows: 2, drafts: true, imageDrafts: imageDrafts, onlyAlone: true, store: store)
        let loop = engine.loopForTesting
        func has(_ request: CBv2Request) -> Int? {
            loop.onEngineQueueSync { loop.scheduler.record(for: request.id)?.generatedTokenCount }
        }
        func wait(_ what: String, until done: () -> Bool) async throws {
            for _ in 0 ..< 20_000 {
                if done() { return }
                try await Task.sleep(nanoseconds: 1_000_000)
            }
            Issue.record("timed out: \(what)")
            throw CancellationError()
        }
        func step() async throws {
            let next = loop.onEngineQueueSync {
                let next = loop.stepCount + 1
                loop.suspendStepExecutionAtCountForTesting = next
                return next
            }
            try await wait("step \(next)") { loop.onEngineQueueSync { loop.stepCount >= next } }
        }
        func drafted() -> Int { engine.mtpMetricsSnapshot()?.draftedTokens ?? 0 }
        var steps = GroupSteps()
        loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = 0 }
        let firstStream = try engine.submit(first)
        let firstRun = Task { await cbv2SchedCollect(firstStream, timeoutSeconds: 300) }
        try await wait("first admitted") { has(first) != nil }
        while (has(first) ?? 0) < 10 { try await step() }
        if !archives.isEmpty { #expect(try store.stage(engine: engine, request: second)) }
        let secondStream = try engine.submit(second)
        let secondRun = Task { await cbv2SchedCollect(secondStream, timeoutSeconds: 300) }
        try await wait("second admitted") { has(second) != nil }
        var tokens = has(first) ?? 0
        let alone = drafted()
        var joined = alone
        var left = alone
        while true {
            try await step()
            let now = has(first) ?? 0
            guard let guest = has(second) else {
                tokens = now
                break
            }
            left = drafted()
            if steps.together.isEmpty { joined = left }
            steps.together.append([now - tokens, guest])
            tokens = now
        }
        for _ in 0 ..< 16 {
            try await step()
            guard let now = has(first) else { break }
            steps.after.append(now - tokens)
            tokens = now
        }
        steps.drafted = [alone, left - joined, drafted() - left]
        loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = nil }
        steps.outputs[first.id] = await firstRun.value.tokens
        let guest = await secondRun.value
        steps.outputs[second.id] = guest.tokens
        steps.reused = guest.usage?.prefixCachePrefillTokensSaved ?? 0
        await engine.shutdown()
        steps.saved = store.saved.map {
            [$0.manifest.position, $0.chunks.reduce(0) { $0 + $1.bytes.count }]
        }.sorted { $0.lexicographicallyPrecedes($1) }
        return steps
    }

    /// A request that joins or leaves costs the others no step: with drafts
    /// for requests with images on, a group takes the steps it takes with them
    /// off, whether the request that joins computes its prompt or restores it.
    @Test func testJoiningAndLeavingAnImageRequestCostsNoStep() async throws {
        let target = model(budget: 256)
        let image = imageRequest(
            861, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 130, target: target)
        let text = textRequest(862, length: 30, maxTokens: 130)
        let guest = try savedImageRequest(863, maxTokens: 24, target: target)
        let textGuest = textRequest(864, length: chunk + 23, maxTokens: 24)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in [image, text, guest, textGuest] {
            var cold = request
            cold.prefixCacheEnabled = false
            expected[request.id] =
                try await imageRun(target, groups: [[cold]], rows: 1, drafts: false)
                .outputs[request.id]?.tokens
        }
        let donorStore = CompleteCheckpointFixtureStore(segmentBytes: 1 << 20)
        let donor = try imageEngine(
            target, rows: 1, drafts: false, onlyAlone: true, store: donorStore)
        _ = await cbv2SchedCollect(
            try donor.submit(try savedImageRequest(865, maxTokens: 4, target: target)))
        await donor.shutdown()
        #expect(!donorStore.saved.isEmpty, "\(donorStore.donationErrors)")

        let cases: [(CBv2Request, CBv2Request, [CompleteCheckpointFixtureStore.Archive])] = [
            (image, textGuest, []), (image, guest, []), (image, guest, donorStore.saved),
            (text, guest, []), (text, guest, donorStore.saved),
        ]
        for (first, second, archives) in cases {
            let label = "\(first.id) \(second.id) saved=\(!archives.isEmpty)"
            let off = try await groupSteps(
                target, first: first, second: second, imageDrafts: false, archives: archives)
            let on = try await groupSteps(
                target, first: first, second: second, imageDrafts: true, archives: archives)
            for run in [off, on] {
                #expect(run.outputs[first.id] == expected[first.id], "\(label)")
                #expect(run.outputs[second.id] == expected[second.id], "\(label)")
                #expect((run.reused > 0) == !archives.isEmpty, "\(label) \(run.reused)")
                #expect(
                    run.together.dropFirst().allSatisfy { $0[0] == 1 }, "\(label) \(run.together)")
                #expect(run.after.allSatisfy { $0 >= 1 }, "\(label) \(run.after)")
            }
            #expect(on.together.map { $0[1] } == off.together.map { $0[1] }, "\(label)")
            #expect(on.reused == off.reused, "\(label)")
            #expect(on.saved == off.saved, "\(label)")
            #expect(on.drafted[0] > 0 && on.drafted[2] > 10, "\(label) \(on.drafted)")
            if first.id == image.id {
                #expect(on.drafted[1] == 0, "\(label) \(on.drafted)")
                #expect(off.drafted == [0, 0, 0], "\(label) \(off.drafted)")
            } else {
                #expect(on.drafted == off.drafted, "\(label) \(on.drafted) \(off.drafted)")
                #expect(on.together == off.together, "\(label)")
                #expect(on.after == off.after, "\(label)")
            }
        }
    }

    /// A saved image prompt holds no assistant history. The request that saves
    /// it and the one that restores it both draft, with the tokens of a cold
    /// run, and drafting changes neither what is saved nor how much is reused.
    @Test func testImageRequestsDraftFromASavedPrompt() async throws {
        let target = model(budget: 256)
        func request(_ id: UInt64) throws -> CBv2Request {
            try savedImageRequest(id, maxTokens: 60, target: target)
        }
        var cold = try request(851)
        cold.prefixCacheEnabled = false
        let expected =
            try await imageRun(target, groups: [[cold]], rows: 1, drafts: false)
            .outputs[cold.id]?.tokens
        var saved: [[Int]] = []
        for imageDrafts in [false, true] {
            let label = "drafts \(imageDrafts)"
            let donorStore = CompleteCheckpointFixtureStore(segmentBytes: 1 << 20)
            let donor = try imageEngine(
                target, rows: 1, drafts: true, imageDrafts: imageDrafts, onlyAlone: true,
                store: donorStore)
            let first = await cbv2SchedCollect(try donor.submit(try request(851)))
            #expect(first.tokens == expected, "\(label)")
            #expect(
                ((donor.mtpMetricsSnapshot()?.draftedTokens ?? 0) > 0) == imageDrafts, "\(label)")
            await donor.shutdown()
            let archives = donorStore.saved
            #expect(!archives.isEmpty, "\(label) \(donorStore.donationErrors)")
            #expect(archives.allSatisfy { $0.manifest.mediaTargetOnly }, "\(label)")
            #expect(archives.allSatisfy { $0.manifest.assistantCodecID == nil }, "\(label)")
            saved.append(
                archives.flatMap {
                    [$0.manifest.position, $0.chunks.reduce(0) { $0 + $1.bytes.count }]
                })

            let store = CompleteCheckpointFixtureStore(archives: archives, segmentBytes: 1 << 20)
            let engine = try imageEngine(
                target, rows: 1, drafts: true, imageDrafts: imageDrafts, onlyAlone: true,
                store: store)
            let next = try request(852)
            #expect(try store.stage(engine: engine, request: next), "\(label)")
            let second = await cbv2SchedCollect(try engine.submit(next))
            #expect(second.tokens == expected, "\(label)")
            #expect(
                second.usage?.prefixCachePrefillTokensSaved
                    == archives.map(\.manifest.position).max(),
                "\(label)")
            #expect(
                ((engine.mtpMetricsSnapshot()?.draftedTokens ?? 0) > 0) == imageDrafts, "\(label)")
            #expect(engine.loopForTesting.mtp?.requestStateCountForTesting ?? 0 == 0, "\(label)")
            await engine.shutdown()
        }
        #expect(saved[0] == saved[1], "drafting changes nothing that is saved")
    }

    private final class ImageCarries: @unchecked Sendable {
        private let lock = NSLock()
        private var rows: [(id: CBv2RequestID, tokens: Int, held: Bool)] = []
        func record(_ id: CBv2RequestID, tokens: Int, held: Bool) {
            lock.withLock { rows.append((id, tokens, held)) }
        }
        func of(_ id: CBv2RequestID) -> [(id: CBv2RequestID, tokens: Int, held: Bool)] {
            lock.withLock { rows.filter { $0.id == id } }
        }
    }

    /// `first` runs alone, `second` joins after `first` wrote ten tokens and
    /// leaves long before it ends.
    private func joinAndLeave(
        _ target: Qwen4ExpTextModel, first: CBv2Request, second: CBv2Request, onlyAlone: Bool
    ) async throws -> (outputs: [CBv2RequestID: [Int]], carries: ImageCarries, cohortRows: Int) {
        let engine = try imageEngine(target, rows: 2, drafts: true, onlyAlone: onlyAlone)
        let loop = engine.loopForTesting
        let carries = ImageCarries()
        loop.onEngineQueueSync {
            loop.mtp?.carryStoredObserverForTesting = { [unowned loop] carry in
                carries.record(carry.id, tokens: carry.tokensCount, held: loop.mtpMediaRowsHeld)
            }
        }
        let before = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        var outputs: [CBv2RequestID: [Int]] = [:]
        var joined: Task<CBv2SchedCollected, Never>?
        var written: [Int] = []
        for await event in try engine.submit(first) {
            if case .delta(_, let tokens, _) = event { written.append(contentsOf: tokens) }
            if joined == nil, written.count >= 10 {
                let stream = try engine.submit(second)
                joined = Task { await cbv2SchedCollect(stream, timeoutSeconds: 120) }
            }
            if case .finished = event { break }
        }
        outputs[first.id] = written
        outputs[second.id] = await joined?.value.tokens
        #expect(loop.mtp?.requestStateCountForTesting ?? 0 == 0, "assistant states released")
        let after = Qwen4ExpMTPCohortDraftInvocation.snapshot()
        await engine.shutdown()
        return (outputs, carries, (after.rows - before.rows) - (after.calls - before.calls))
    }

    /// The default (`mediaRowsDraftOnlyAlone`): a request with images drafts
    /// alone, stops while another request runs beside it, and drafts again
    /// once that one has left. A request with images that joins and leaves
    /// never drafts. Every token stays its own. With the rule off the same
    /// requests draft together.
    @Test func testImageRequestsDraftOnlyWhileNoOtherRequestRuns() async throws {
        let target = model(budget: 256)
        let image = imageRequest(
            841, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 400, target: target)
        let joining = [
            textRequest(842, length: 23, maxTokens: 40),
            imageRequest(
                843, length: 33, spans: [1 ..< 32], delta: 6, maxTokens: 40, target: target),
        ]
        let text = textRequest(844, length: 30, maxTokens: 400)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in [image, text] + joining {
            expected[request.id] =
                try await imageRun(target, groups: [[request]], rows: 1, drafts: false)
                .outputs[request.id]?.tokens
            #expect(expected[request.id]?.count == request.maxTokens)
        }
        for second in joining {
            for onlyAlone in [true, false] {
                let label = "\(second.id) onlyAlone=\(onlyAlone)"
                let run = try await joinAndLeave(
                    target, first: image, second: second, onlyAlone: onlyAlone)
                #expect(run.outputs[image.id] == expected[image.id], "\(label)")
                #expect(run.outputs[second.id] == expected[second.id], "\(label)")
                let counts = run.carries.of(image.id).map(\.tokens)
                let gaps = zip(counts, counts.dropFirst()).map { $1 - $0 }
                let widest = try #require(gaps.indices.max { gaps[$0] < gaps[$1] }, "\(label)")
                if onlyAlone {
                    // Plain from the plan after `second` joined to its last
                    // token, with drafts on both sides.
                    #expect(gaps[widest] >= second.maxTokens - 2, "\(label) \(gaps[widest])")
                    #expect(widest > 0 && counts.count - widest > 20, "\(label) \(counts.count)")
                    #expect(run.carries.of(image.id).filter { $0.held }.isEmpty, "\(label)")
                    #expect(run.cohortRows == 0, "\(label) \(run.cohortRows)")
                } else {
                    #expect(gaps[widest] < second.maxTokens / 2, "\(label) \(gaps[widest])")
                    #expect(run.cohortRows > 0, "\(label)")
                }
            }
        }
        let guest = joining[1]
        for onlyAlone in [true, false] {
            let run = try await joinAndLeave(
                target, first: text, second: guest, onlyAlone: onlyAlone)
            #expect(run.outputs[text.id] == expected[text.id], "\(onlyAlone)")
            #expect(run.outputs[guest.id] == expected[guest.id], "\(onlyAlone)")
            #expect(run.carries.of(guest.id).isEmpty == onlyAlone, "\(onlyAlone)")
            #expect((run.carries.of(text.id).last?.tokens ?? 0) > 200, "the text drafts again")
        }
    }

    /// The shared rotary launch gives every row the bits of its one-request
    /// call: `mrope`'s for rows with their own positions, the offset rotary for
    /// text rows, in any mix.
    @Test func testRowsWithTheirOwnPositionsRotateAsAlone() throws {
        let target = productionAttentionModel()
        let attention = try #require(target.model.layers.compactMap(\.selfAttn).first)
        let starts: [Int32] = [17, 2_047, 131_003, 260_011]
        let offsets: [Int32] = [29, 2_300, 90_001, 131_500]
        func bits(_ x: MLXArray) -> MLXArray { x.view(dtype: .uint16) }
        for batch in 2 ... 4 {
            for length in 1 ... 4 {
                let key = UInt64(batch * 10 + length)
                let q = MLXRandom.normal([batch, length, 16, 512], key: MLXRandom.key(key))
                    .asType(.bfloat16).split(parts: 2, axis: -1)[0]
                let k = MLXRandom.normal([batch, length, 2, 256], key: MLXRandom.key(key + 50))
                    .asType(.bfloat16)
                let mixes = [
                    Array(repeating: true, count: batch), (0 ..< batch).map { $0 % 2 == 0 },
                    (0 ..< batch).map { $0 == batch - 1 },
                ]
                for explicit in mixes {
                    let from = (0 ..< batch).map { explicit[$0] ? starts[$0] : offsets[$0] }
                    let positions = MLXArray(
                        from.flatMap { start in (0 ..< length).map { start + Int32($0) } },
                        [batch, length])
                    let shared = try #require(
                        attention.rotatedRows(
                            q: q, k: k, positions: positions, explicit: explicit,
                            offsets: MLXArray(Array(offsets.prefix(batch)))))
                    for row in 0 ..< batch {
                        let slice = row ..< row + 1
                        let queries = attention.qNorm(q[slice]).transposed(0, 2, 1, 3)
                        let keys = attention.kNorm(k[slice]).transposed(0, 2, 1, 3)
                        let offset = MLXArray([offsets[row]])
                        let alone =
                            explicit[row]
                            ? attention.mrope.apply(
                                queries: queries, keys: keys, positionIds: positions[slice])
                            : (
                                attention.rope(queries, offset: offset),
                                attention.rope(keys, offset: offset)
                            )
                        let same =
                            all(bits(shared.queries[slice]) .== bits(alone.0)).item(Bool.self)
                            && all(bits(shared.keys[slice]) .== bits(alone.1)).item(Bool.self)
                        #expect(same, "batch \(batch) length \(length) \(explicit) row \(row)")
                    }
                }
            }
        }
    }

    /// Production attention geometry below the indexer budget: image rows, and
    /// text rows beside them, share one attention call while they draft, and
    /// every request keeps its own tokens. With the switch off no call is
    /// shared and the tokens are the same.
    @Test func testImageRowsShareTheGroupsAttention() async throws {
        let target = productionAttentionModel()
        let images = [
            imageRequest(
                851, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 60, target: target),
            imageRequest(
                852, length: 70, spans: [2 ..< 14, 18 ..< 34, 40 ..< 60], delta: -23,
                maxTokens: 70, target: target),
            imageRequest(
                853, length: 33, spans: [1 ..< 32], delta: 6, maxTokens: 50,
                sampling: .init(temperature: 0.8, topP: 0.95, topK: 20, seed: 4242),
                target: target),
        ]
        let texts = [
            textRequest(861, length: 23, maxTokens: 80),
            textRequest(862, length: 50, maxTokens: 30),
        ]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in images + texts {
            expected[request.id] =
                try await imageRun(target, groups: [[request]], rows: 1, drafts: false)
                .outputs[request.id]?.tokens
        }
        let batches: [(String, [[CBv2Request]])] = [
            ("three images", [images]), ("image and text", [[images[0], texts[0]]]),
            ("texts and an image", [[texts[0], images[1], texts[1]]]),
            ("joining and leaving", [[texts[1], images[2]], [images[0], texts[0]], [images[1]]]),
        ]
        defer { Qwen4ExpMultirow.rowPositionsForTesting = nil }
        for drafts in [true, false] {
            for shared in [true, false] {
                Qwen4ExpMultirow.rowPositionsForTesting = shared
                for (name, groups) in batches {
                    let label = "\(name) drafts=\(drafts) shared=\(shared)"
                    let before = Qwen4ExpRowPositionsInvocation.snapshot()
                    let run = try await imageRun(target, groups: groups, rows: 4, drafts: drafts)
                    let after = Qwen4ExpRowPositionsInvocation.snapshot()
                    let ids = Set(groups.flatMap { $0 }.map(\.id))
                    expectTokens(run, expected.filter { ids.contains($0.key) }, label)
                    #expect((run.drafted > 0) == drafts, "\(label)")
                    #expect((after.rotated > before.rotated) == shared, "\(label)")
                    #expect((after.attended > before.attended) == shared, "\(label)")
                }
            }
        }
    }

    /// Two text rows share an index bank, a request with images joins and
    /// leaves (its rows append one by one meanwhile), and the text rows then
    /// cross the indexer budget: the bank they return to must hold the rows
    /// appended without it.
    @Test func testTextRowsKeepTheirIndexWhenAnImageRequestLeaves() async throws {
        let target = productionAttentionModel()
        let texts = [
            textRequest(890, length: 1_820, maxTokens: 420),
            textRequest(891, length: 1_760, maxTokens: 460),
        ]
        let starter = textRequest(892, length: 20, maxTokens: 12)
        let image = imageRequest(
            893, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 90, target: target)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in texts + [starter, image] {
            expected[request.id] =
                try await imageRun(
                    target, groups: [[request]], rows: 1, drafts: false, maximumSequence: 2560
                ).outputs[request.id]?.tokens
        }
        for drafts in [true, false] {
            let run = try await imageRun(
                target, groups: [[starter] + texts, [image]], rows: 4, drafts: drafts,
                maximumSequence: 2560)
            expectTokens(run, expected, "drafts=\(drafts)")
        }
    }

    /// Production attention geometry: a text row builds its index history
    /// beside image rows and then crosses the 2,048-token indexer budget,
    /// where that history first selects what it reads. Image rows below and
    /// past the budget run beside it, join and leave. Text rows keep the tokens
    /// of their solo run; image rows keep those of the same mix with every row
    /// attending alone (`DARKBLOOM_QWEN4_MULTIROW_POSITIONS=0`).
    @Test(arguments: [true, false])
    func testTextRowCrossesTheIndexerBudgetBesideImageRows(drafts: Bool) async throws {
        let target = productionAttentionModel()
        defer { Qwen4ExpMultirow.rowPositionsForTesting = nil }
        func image(_ id: UInt64, _ length: Int, _ maxTokens: Int) -> CBv2Request {
            imageRequest(
                id, length: length, spans: [4 ..< length - 6], delta: -Int32(length / 2),
                maxTokens: maxTokens, target: target)
        }
        let long = textRequest(870, length: 45, maxTokens: 2_300)
        let near = textRequest(871, length: 1_960, maxTokens: 200)
        let below = [image(872, 40, 260), image(873, 700, 220)]
        let past = image(874, 2_300, 240)
        let passing = (0 ..< 7).map { image(880 + UInt64($0), 60 + 90 * Int($0), 330) }
        let mixes: [(String, [[CBv2Request]])] = [
            ("one below", [[near, below[0]]]), ("two below", [[near] + below]),
            ("one past", [[near, past]]), ("below and past", [[near, below[0], past]]),
            ("passing", [[passing[0], long, past]] + passing.dropFirst().map { [$0] }),
        ]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in [long, near] {
            expected[request.id] =
                try await imageRun(
                    target, groups: [[request]], rows: 1, drafts: false, maximumSequence: 2560
                ).outputs[request.id]?.tokens
        }
        for (name, groups) in mixes {
            var rowByRow: [CBv2RequestID: [Int]] = [:]
            for shared in [false, true] {
                Qwen4ExpMultirow.rowPositionsForTesting = shared
                let run = try await imageRun(
                    target, groups: groups, rows: 4, drafts: drafts, maximumSequence: 2560)
                for request in groups.flatMap({ $0 }) {
                    let label = "\(name) drafts=\(drafts) shared=\(shared) \(request.id)"
                    let output = try #require(run.outputs[request.id], "\(label)")
                    #expect(output.finishReason == .length, "\(label)")
                    #expect(output.tokens.count == request.maxTokens, "\(label)")
                    if !shared { rowByRow[request.id] = output.tokens }
                    let reference = try #require(
                        expected[request.id] ?? rowByRow[request.id], "\(label)")
                    let part = zip(output.tokens, reference).enumerated()
                        .first { $1.0 != $1.1 }?.offset
                    #expect(output.tokens == reference, "\(label): parts at \(part ?? -1)")
                }
            }
        }
    }

    /// Production attention geometry: image rows cross the 2,048-token indexer
    /// budget while they draft, alone and beside a short text row.
    @Test func testImageRequestsCrossTheIndexerBudgetWhileDrafting() async throws {
        let target = productionAttentionModel()
        let requests = [
            imageRequest(
                831, length: 2030, spans: [10 ..< 700, 720 ..< 1500], delta: -900, maxTokens: 70,
                target: target),
            imageRequest(
                832, length: 2300, spans: [5 ..< 1200], delta: -700, maxTokens: 50, target: target),
            textRequest(833, length: 9, maxTokens: 200),
        ]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            expected[request.id] =
                try await imageRun(
                    target, groups: [[request]], rows: 1, drafts: false, maximumSequence: 2560
                ).outputs[request.id]?.tokens
        }
        for request in requests.prefix(2) {
            let alone = try await imageRun(
                target, groups: [[request]], rows: 1, drafts: true, maximumSequence: 2560)
            expectTokens(alone, [request.id: expected[request.id]!], "budget, alone")
            #expect(alone.carried.count(request.id) > 0)
        }
        let together = try await imageRun(
            target, groups: [requests], rows: 3, drafts: true, maximumSequence: 2560)
        expectTokens(together, expected, "budget, together")
    }

    /// One request alone with `SECOND_DRAFT_FIRST`: the same tokens from the same drafts, as many
    /// of them accepted, below and above the indexer budget and across it. Run it with
    /// `DARKBLOOM_QWEN4_MTP_WIDTH_GATE_LO=0` too: then every round takes its second draft, and
    /// with `1` none does.
    @Test func testSecondDraftFirstKeepsTokensAndAcceptance() async throws {
        let target = productionAttentionModel()
        target.prepareSparseRowsSelfChecks()
        let requests = Self.budgetRequests([(300, 60), (2_020, 80), (2_301, 60)])
        func run(_ first: Bool) async throws -> (
            tokens: [[Int]], drafted: [Int], accepted: [Int], ahead: UInt64
        ) {
            var tokens: [[Int]] = []
            var drafted: [Int] = []
            var accepted: [Int] = []
            let before = CBv2WayCounts.bySize(.secondDraftFirst)[1] ?? 0
            for request in requests {
                // The engine makes its drafter with new weights: the same ones for every run.
                MLXRandom.seed(6_203)
                let engine = try engine(target: target, rows: 1, mtp: true, maximumSequence: 2560)
                let driver = try #require(engine.loopForTesting.mtp)
                driver.planDepthLimitForTesting = { _ in 2 }
                let drafter = try #require(driver.drafter as? Qwen4ExpInlineMTPAssistant)
                drafter.prefoldStorage.secondDraftFirstForTesting = first
                let output = await cbv2SchedCollect(try engine.submit(request), timeoutSeconds: 300)
                #expect(output.finishReason == .length)
                let metrics = try #require(engine.mtpMetricsSnapshot())
                tokens.append(output.tokens)
                drafted.append(metrics.draftedTokens)
                accepted.append(metrics.acceptedTokens)
                await engine.shutdown()
            }
            let after = CBv2WayCounts.bySize(.secondDraftFirst)[1] ?? 0
            return (tokens, drafted, accepted, after - before)
        }
        defer { Qwen4ExpInlineMTPAssistant.historyInTurnForTesting = nil }
        Qwen4ExpInlineMTPAssistant.historyInTurnForTesting = false
        let off = try await run(false)
        let on = try await run(true)
        // The head's history in two copies takes the rows ahead, and their rollback, too.
        Qwen4ExpInlineMTPAssistant.historyInTurnForTesting = true
        let before = CBv2WayCounts.bySize(.historyInTurn).values.reduce(0, +)
        let inTurn = try await run(true)
        let appends = CBv2WayCounts.bySize(.historyInTurn).values.reduce(0, +) - before
        #expect(appends > 0 && inTurn.ahead == on.ahead)
        #expect(inTurn.tokens == off.tokens)
        #expect(inTurn.drafted == off.drafted && inTurn.accepted == off.accepted)
        print("qwen4 second draft first: \(appends) rows appended in turn")
        #expect(on.tokens == off.tokens)
        #expect(on.drafted == off.drafted)
        #expect(on.accepted == off.accepted)
        #expect(off.ahead == 0 && on.ahead > 0)
        print(
            "qwen4 second draft first: \(on.ahead) ahead, drafted \(on.drafted), accepted \(on.accepted)"
        )
    }

    /// The index side in one launch (`Qwen4ExpJointIndex`): text and image rows
    /// past the indexer budget, and rows that cross it, alone and together,
    /// with zero to three drafts and the rollbacks they bring, keep the tokens
    /// of the separate launches. Run it with `DARKBLOOM_QWEN4_QSA_QK_KERNEL=0`
    /// too: each row then rotates its own queries and keys after this launch.
    @Test(arguments: [0, 1, 2, 3])
    func testJointIndexKeepsRowsAloneTokens(depth: Int) async throws {
        let target = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        target.prepareSparseRowsSelfChecks()
        let attentions = target.model.layers.compactMap(\.selfAttn)
        let texts = Self.budgetRequests([(2_100, 60), (2_301, 60), (2_030, 80), (2_063, 50)])
        let images = [
            imageRequest(
                841, length: 2_110, spans: [10 ..< 700, 720 ..< 2_095], delta: -900, maxTokens: 60,
                target: target),
            imageRequest(
                842, length: 2_302, spans: [5 ..< 1_200], delta: -700, maxTokens: 50,
                target: target),
            imageRequest(
                843, length: 2_035, spans: [3 ..< 90, 100 ..< 2_020], delta: -1_100, maxTokens: 70,
                target: target),
        ]
        func run(_ batch: [CBv2Request], together: Bool) async throws -> [CBv2RequestID: [Int]] {
            var tokens: [CBv2RequestID: [Int]] = [:]
            for group in together ? [batch] : batch.map({ [$0] }) {
                if group.contains(where: { request in images.contains { $0.id == request.id } }) {
                    let run = try await imageRun(
                        target, groups: [group], rows: group.count, drafts: depth > 0,
                        maximumSequence: 2560)
                    for request in group {
                        let output = try #require(run.outputs[request.id])
                        #expect(output.finishReason == .length, "\(request.id)")
                        tokens[request.id] = output.tokens
                    }
                    continue
                }
                let engine = try engine(
                    target: target, rows: group.count, mtp: depth > 0, maximumSequence: 2560)
                if depth > 0, let driver = engine.loopForTesting.mtp {
                    driver.planDepthLimitForTesting = { _ in depth }
                }
                let streams = try group.map { (id: $0.id, stream: try engine.submit($0)) }
                for item in streams {
                    let output = await cbv2SchedCollect(item.stream, timeoutSeconds: 300)
                    #expect(output.finishReason == .length, "\(item.id)")
                    tokens[item.id] = output.tokens
                }
                await engine.shutdown()
            }
            return tokens
        }
        let groups = [
            Array(texts[0 ..< 3]), texts, Array(images[0 ..< 2]), images, [texts[0], images[1]],
        ]
        // The reference without the pages, the value places and the selection tiles.
        Qwen4ExpCacheAttention.resetForTesting()
        Qwen4ExpAttentionPlaces.resetForTesting()
        Qwen4ExpSelectTiles.resetForTesting()
        let expected = try await run(texts + images, together: false)
        target.prepareSparseRowsSelfChecks()
        if Qwen4ExpAttentionPlaces.requested { Qwen4ExpAttentionPlaces.checkAlone() }
        if Qwen4ExpSelectTiles.requested { #expect(Qwen4ExpSelectTiles.check()) }
        let aloneBefore = Qwen4ExpCacheAttention.aloneCalls
        let tilesBefore = Qwen4ExpSelectTiles.calls
        for attention in attentions {
            let index = try #require(Qwen4ExpJointIndex(attention))
            #expect(index.matchesOps(attention))
            attention.jointIndex = index
        }
        let before = Qwen4ExpJointIndexInvocation.snapshot()
        let leftOutBefore = CBv2WayCounts.bySize(.weightReadsLeftOut)
        let alone = try await run(texts + images, together: false)
        #expect(alone == expected)
        #expect(
            (CBv2WayCounts.bySize(.weightReadsLeftOut) != leftOutBefore)
                == Qwen4ExpWeightWarm.fourRowsOnly)
        let aloneTiles = Qwen4ExpSelectTiles.calls.choices - tilesBefore.choices
        let between = Qwen4ExpJointIndexInvocation.snapshot()
        #expect(between[1] > before[1])
        for group in groups {
            for (id, tokens) in try await run(group, together: true) {
                #expect(tokens == expected[id], "group of \(group.count), \(id)")
            }
        }
        // Once more with segments like the app's: with `CACHE_ATTENTION` the groups then
        // read their selected rows from the pages.
        let pagesBefore = Qwen4ExpCacheAttention.calls
        let placesBefore = Qwen4ExpAttentionPlaces.calls.pages
        try await Self.$segmentBytes.withValue(16 << 20) {
            for group in groups {
                for (id, tokens) in try await run(group, together: true) {
                    #expect(
                        tokens == expected[id], "large segments, group of \(group.count), \(id)")
                }
            }
        }
        let pages = Qwen4ExpCacheAttention.calls - pagesBefore
        if Qwen4ExpCacheAttention.requested, Qwen4ExpBatchedSparseQSA.architectureVerified {
            #expect(pages > 0)
        }
        let places = Qwen4ExpAttentionPlaces.calls.pages - placesBefore
        if Qwen4ExpAttentionPlaces.requested, pages > 0 { #expect(places > 0) }
        print(
            "qwen4 cache attention depth \(depth): \(pages) calls from the pages, "
                + "\(places) with their places")
        let tiles = Qwen4ExpSelectTiles.calls.choices - tilesBefore.choices - aloneTiles
        if Qwen4ExpSelectTiles.requested { #expect(aloneTiles > 0 && tiles > 0) }
        print(
            "qwen4 one request depth \(depth): "
                + "\(Qwen4ExpCacheAttention.aloneCalls - aloneBefore) calls from the pages; "
                + "choices on tiles: \(aloneTiles) alone, \(tiles) in groups")
        let after = Qwen4ExpJointIndexInvocation.snapshot()
        print("qwen4 joint index depth \(depth): \(before) -> \(between) -> \(after)")
        // Drafted windows of several requests are joined only with
        // `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH=1`.
        if Qwen4ExpBatchedSparseQSA.architectureVerified {
            let joined = zip(after, between).map { $0 - $1 }
            if depth == 0 || attentions.contains(where: \.batchedSparseVerify) {
                for requests in 2 ... 4 { #expect(joined[requests] > 0) }
            }
        }
    }

    /// The rows past the indexer budget keep their joint window beside rows below it
    /// (`Qwen4ExpMultirow.mixedLongRows`): one and two long rows beside one and two short ones,
    /// texts and images, in every order, and rows that cross the budget while they answer.
    /// Every row emits its tokens alone with the switch on and off.
    @Test(arguments: [0, 1, 2, 3])
    func testLongRowsKeepTheirJointWindowBesideShortOnes(depth: Int) async throws {
        let target = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        target.prepareSparseRowsSelfChecks()
        let seeded = CBv2SamplingParams(temperature: 0.8, topP: 0.95, topK: 20, seed: 77)
        let long = [
            textRequest(861, length: 2_100, maxTokens: 60),
            textRequest(862, length: 2_301, maxTokens: 60, sampling: seeded),
            imageRequest(
                863, length: 2_110, spans: [10 ..< 700, 720 ..< 2_095], delta: -900, maxTokens: 60,
                target: target),
            imageRequest(
                864, length: 2_302, spans: [5 ..< 1_200], delta: -700, maxTokens: 60,
                sampling: seeded, target: target),
        ]
        let short = [
            textRequest(871, length: 300, maxTokens: 90),
            textRequest(872, length: 41, maxTokens: 90, sampling: seeded),
            imageRequest(
                873, length: 1_200, spans: [3 ..< 90, 100 ..< 1_100], delta: -600, maxTokens: 90,
                target: target),
        ]
        let crossing = [
            textRequest(881, length: 2_020, maxTokens: 90),
            imageRequest(
                882, length: 2_031, spans: [3 ..< 90, 100 ..< 2_020], delta: -1_100, maxTokens: 90,
                target: target),
        ]
        func run(_ batch: [CBv2Request]) async throws -> [CBv2RequestID: [Int]] {
            let engine = try imageEngine(
                target, rows: batch.count, drafts: depth > 0, onlyAlone: false,
                maximumSequence: 2_560)
            engine.loopForTesting.qwen4DecodeTextPositionsActive = true
            engine.loopForTesting.mtp?.planDepthLimitForTesting = { _ in depth }
            let streams = try batch.map { (id: $0.id, stream: try engine.submit($0)) }
            var tokens: [CBv2RequestID: [Int]] = [:]
            for item in streams {
                let output = await cbv2SchedCollect(item.stream, timeoutSeconds: 300)
                #expect(output.finishReason == .length, "\(item.id)")
                tokens[item.id] = output.tokens
            }
            await engine.shutdown()
            return tokens
        }
        let groups = [
            [long[0], short[0]], [short[1], long[3]], [long[2], crossing[0]],
            [long[2], long[3], short[0]], [long[0], short[2], long[3]],
            [short[1], long[0], long[1]],
            [long[2], long[3], crossing[0]], [long[0], long[2], crossing[1]],
            [long[2], short[0], short[1]], [short[0], long[1], short[2]],
            [crossing[0], long[3], crossing[1]], [long[2], short[1], long[3], short[2]],
        ]
        defer { Qwen4ExpMultirow.mixedLongRowsForTesting = nil }
        Qwen4ExpMultirow.mixedLongRowsForTesting = false
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in long + short + crossing {
            expected[request.id] = try await run([request])[request.id]
        }
        for attention in target.model.layers.compactMap(\.selfAttn) {
            let index = try #require(Qwen4ExpJointIndex(attention))
            #expect(index.matchesOps(attention))
            attention.jointIndex = index
        }
        func check(_ label: String) async throws -> [Int: UInt64] {
            let before = CBv2WayCounts.bySize(.mixedLongRows)
            for (number, group) in groups.enumerated() {
                for (id, tokens) in try await run(group) {
                    #expect(
                        tokens == expected[id], "\(label), depth \(depth), group \(number), \(id)")
                }
            }
            return CBv2WayCounts.bySize(.mixedLongRows).merging(before) { $0 - $1 }
        }
        #expect(try await check("off").values.allSatisfy { $0 == 0 })
        Qwen4ExpMultirow.mixedLongRowsForTesting = true
        let joint = Qwen4ExpJointIndexInvocation.snapshot()
        let taken = try await check("on")
        // Once more with segments like the app's: with `CACHE_ATTENTION` the long rows then
        // read their selected rows from the pages.
        let large = try await Self.$segmentBytes.withValue(16 << 20) {
            try await check("on, large segments")
        }
        print("qwen4 mixed long rows depth \(depth): \(taken), large segments \(large)")
        // Drafted windows of several requests are joined only with
        // `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH=1`.
        let attentions = target.model.layers.compactMap(\.selfAttn)
        if Qwen4ExpBatchedSparseQSA.architectureVerified,
            depth == 0 || attentions.contains(where: \.batchedSparseVerify)
        {
            for requests in 1 ... 2 {
                #expect(taken[requests, default: 0] > 0 && large[requests, default: 0] > 0)
                #expect(Qwen4ExpJointIndexInvocation.snapshot()[requests] > joint[requests])
            }
        }
    }

    /// Only an exact multirow target takes it, and only with the switch on.
    /// Drafting alone only is asked for, or follows from the shared path being off.
    @Test func testImageRequestsNeedAnExactMultirowTarget() throws {
        typealias Assistant = Qwen4ExpInlineMTPAssistant
        typealias Default = Qwen4ExpImageRowDefault
        let ultra = "applegpu_g17d"
        #expect(Default.measuredGPU == ultra)
        for value in [nil, "", "other"] {
            #expect(Default.isOn(value, gpu: ultra))
            for gpu in ["applegpu_g17s", "applegpu_g15d", ""] {
                #expect(!Default.isOn(value, gpu: gpu))
            }
        }
        for gpu in [ultra, "applegpu_g17s"] {
            for value in ["1", " On ", "true", "yes"] { #expect(Default.isOn(value, gpu: gpu)) }
            for value in ["0", " Off ", "false", "no"] { #expect(!Default.isOn(value, gpu: gpu)) }
        }
        for value in ["1", " On ", "true", "yes"] { #expect(Default.isAsked(value)) }
        for value in [nil, "", "0", "off", "other"] { #expect(!Default.isAsked(value)) }
        for (setting, sharedPath, alone) in [
            (nil, true, false), ("0", true, false), ("1", true, true),
            (nil, false, true), ("0", false, true), ("1", false, true),
        ] as [(String?, Bool, Bool)] {
            #expect(Assistant.draftsImagesOnlyAlone(setting, sharedPath: sharedPath) == alone)
        }
        for (modelType, exact) in [("qwen4_moe_text", true), ("qwen4_exp", false)] {
            var configuration = model().configuration
            configuration.modelType = modelType
            let target = Qwen4ExpTextModel(configuration)
            let assistant = try Assistant(
                configuration: configuration, blockSize: 3, target: target,
                verificationMode: .rectangular)
            for on in [true, false] {
                Assistant.$imageRequestsOverride.withValue(on) {
                    #expect(assistant.mediaHistoryStartsAtAnswer == (exact && on), "\(modelType)")
                }
            }
        }
    }

    /// Nothing set: on an M5 Ultra a group with images drafts together, on any
    /// other chip it doesn't. `DARKBLOOM_QWEN4_MULTIROW_POSITIONS=0` alone goes
    /// back to groups without drafts, and a lone request keeps its own.
    @Test func testImageGroupsDraftByDefaultOnAnM5UltraOnly() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard
            [
                Qwen4ExpInlineMTPAssistant.imageRequestsKey,
                Qwen4ExpInlineMTPAssistant.imageAloneKey, Qwen4ExpMultirow.rowPositionsKey,
            ].allSatisfy({ environment[$0] == nil })
        else { return }
        let ultra = Qwen4ExpImageRowDefault.gpu == Qwen4ExpImageRowDefault.measuredGPU
        let target = model(budget: 256)
        let requests = [
            imageRequest(
                881, length: 40, spans: [4 ..< 28], delta: -11, maxTokens: 60, target: target),
            imageRequest(
                882, length: 33, spans: [1 ..< 32], delta: 6, maxTokens: 60, target: target),
            textRequest(883, length: 30, maxTokens: 60),
        ]
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            expected[request.id] =
                try await imageRun(target, groups: [[request]], rows: 1, drafts: false)
                .outputs[request.id]?.tokens
        }
        defer { Qwen4ExpMultirow.rowPositionsForTesting = nil }
        for sharedPath in [nil, false] as [Bool?] {
            Qwen4ExpMultirow.rowPositionsForTesting = sharedPath
            let label = sharedPath == nil ? "nothing set" : "shared path off"
            let before = Qwen4ExpMTPCohortDraftInvocation.snapshot()
            let group = try await imageRun(
                target, groups: [requests], rows: 3, drafts: true, imageDrafts: nil, onlyAlone: nil)
            let after = Qwen4ExpMTPCohortDraftInvocation.snapshot()
            expectTokens(group, expected, label)
            let together = (after.rows - before.rows) - (after.calls - before.calls)
            #expect((together > 0) == (ultra && sharedPath == nil), "\(label) \(together)")
            let alone = try await imageRun(
                target, groups: [[requests[0]]], rows: 1, drafts: true, imageDrafts: nil,
                onlyAlone: nil)
            #expect((alone.drafted > 0) == ultra, "\(label) \(alone.drafted)")
            #expect(alone.outputs[requests[0].id]?.tokens == expected[requests[0].id], "\(label)")
        }
    }

    /// The static cohort cap (`DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS`): unset 5
    /// on both `qwen4_moe` and Flash-Next, `0` or negative no cap, a positive
    /// count that count, anything else the default.
    @Test func testCohortMaximumRowsSetting() {
        let key = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe_text", environment: [:]) == 5)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [:]) == 5)
        #expect(A.cohortMaximumRows(modelType: "qwen4_exp_text", environment: [:]) == 5)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [key: "4"]) == 4)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [key: "2"]) == 2)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [key: "0"]) == nil)
        #expect(A.cohortMaximumRows(modelType: "qwen4_moe", environment: [key: "x"]) == 5)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [:]) == 5)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: "0"]) == nil)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: "-1"]) == nil)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: " 4 "]) == 4)
        #expect(Qwen4ExpInlineMTPAssistant.cohortMaximumRows(environment: [key: "x"]) == 5)
    }

    /// `DARKBLOOM_QWEN4_MTP_FIXED_DEPTH=1...6`: off unless set to an integer
    /// in range, then only Qwen4 MoE targets report a fixed-depth override.
    @Test func testFixedDraftDepthSetting() throws {
        let key = "DARKBLOOM_QWEN4_MTP_FIXED_DEPTH"
        typealias A = Qwen4ExpInlineMTPAssistant
        for modelType in ["qwen4_exp", "gemma4", ""] {
            #expect(
                A.resolvedFixedDraftDepth(modelType: modelType, environment: [key: "1"]) == nil)
        }
        for value in 1
            ... min(
                CBv2MTPConfig.testedMaxDraftTokens,
                Qwen4ExpInlineMTPAssistant.parityMaximumDraftTokens)
        {
            #expect(
                A.resolvedFixedDraftDepth(modelType: "qwen4_moe", environment: [key: "\(value)"])
                    == value)
            #expect(
                A.resolvedFixedDraftDepth(
                    modelType: "qwen4_moe_text", environment: [key: " \(value) "]) == value)
        }
        for raw in ["0", "7", "8", "-1", "x", ""] {
            #expect(
                A.resolvedFixedDraftDepth(modelType: "qwen4_moe", environment: [key: raw]) == nil)
        }
        #expect(A.resolvedFixedDraftDepth(modelType: "qwen4_moe", environment: [:]) == nil)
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

    /// W7H cohort verify-row budget: the shared `cohortMaximumDraftDepth` hook
    /// with `DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET=8` caps 3–4 row plans at
    /// depth 1 (fixed depth 2 is held to it) and 5+ rows plain, while every
    /// row still emits its tokens alone.
    @Test func testCohortRowBudgetCapsHeldFixedDepthWithRowsAlone() async throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        let caps = (1 ... 8).map { rows in
            A.cohortMaximumDraftDepth(
                decodeRows: rows, maximumDepthEnvironment: [:],
                rowBudgetEnvironment: [A.cohortRowBudgetKey: "8"])
                ?? CBv2MTPConfig.testedMaxDraftTokens
        }
        #expect(
            caps == [
                CBv2MTPConfig.testedMaxDraftTokens, CBv2MTPConfig.testedMaxDraftTokens, 1, 1, 0, 0,
                0, 0,
            ])
        let target = model()
        let plain = try engine(target: target, rows: 1, mtp: false)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests() {
            let out = await cbv2SchedCollect(try plain.submit(request), timeoutSeconds: 60)
            expected[request.id] = out.tokens
        }
        await plain.shutdown()
        let together = try engine(target: target, rows: 4, mtp: true)
        together.loopForTesting.mtp?.maximumDepthByDecodeRowsForTesting = caps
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
            #expect(actual[request.id] == expected[request.id], "\(request.id)")
        }
        let metrics = try #require(together.mtpMetricsSnapshot())
        #expect(metrics.draftedTokens > 0)
        #expect((metrics.controllerFallbacks["cohort_depth_cap"] ?? 0) > 0)
        #expect(metrics.depthSelections.keys.allSatisfy { $0 <= 2 })
        #expect((metrics.depthSelections[1] ?? 0) > 0)
        await together.shutdown()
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

    /// Two engines in one process each follow their own setting, and an engine
    /// without one follows the process switch.
    @Test func testEnginesInOneProcessKeepTheirOwnMTPSettings() async throws {
        let target = model(budget: 256)
        let on = try engine(target: target, rows: 1, mtp: true, defersRecurrentCommits: true)
        let off = try engine(target: target, rows: 1, mtp: true, defersRecurrentCommits: false)
        let unset = try engine(target: target, rows: 1, mtp: true)
        #expect(on.loopForTesting.defersRecurrentCommits)
        #expect(!off.loopForTesting.defersRecurrentCommits)
        #expect(
            unset.loopForTesting.defersRecurrentCommits == EngineLoopV2.envDefersRecurrentCommits)
        for engine in [on, off, unset] { await engine.shutdown() }
    }

    /// Force a verified row back through ordinary history before step exit.
    @Test func testDeferredVerifyToOrdinaryHistoryTrio() async throws {
        let limit = chunk * 7 + 32
        let target = model(budget: limit, maximumSequence: limit)
        let batch = [chunk * 4 + 1, chunk * 5 + 3, chunk * 6 + 7].enumerated().map {
            index, length in
            CBv2Request(
                id: .init(UInt64(970 + index)),
                promptTokens: (0 ..< length).map { 1 + ($0 * 7 + index) % 61 },
                sampling: .init(temperature: 0), maxTokens: 24)
        }
        let alone = try engine(target: target, rows: 1, mtp: false, maximumSequence: limit)
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in batch {
            let out = await cbv2SchedCollect(try alone.submit(request), timeoutSeconds: 120)
            #expect(out.finishReason == .length)
            expected[request.id] = out.tokens
        }
        await alone.shutdown()

        let trio = try engine(
            target: target, rows: 3, mtp: true, maximumSequence: limit, defersRecurrentCommits: true
        )
        let pending = NSLock()
        var largestQueue = 0
        trio.loopForTesting.pendingBeforeHiddenBindForTesting = { count in
            pending.withLock { largestQueue = max(largestQueue, count) }
        }
        let driver = try #require(trio.loopForTesting.mtp)
        driver.depthZeroChaining = true
        driver.planDepthLimitForTesting = Self.schedule
        let streams = try batch.map { (id: $0.id, stream: try trio.submit($0)) }
        for item in streams {
            let out = await cbv2SchedCollect(item.stream, timeoutSeconds: 120)
            #expect(out.finishReason == .length)
            #expect(out.tokens == expected[item.id])
        }
        let metrics = try #require(trio.mtpMetricsSnapshot())
        #expect(metrics.rounds > 0)
        #expect(trio.chainedStepCount > 0)
        await trio.shutdown()
        let observed = pending.withLock { largestQueue }
        print("deferred verify commits before hidden bind: \(observed)")
        #expect(observed > 0)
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
        let eligible =
            Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra"
            && Qwen4ExpDecodeSelector.usesV2(modelType: "qwen4_moe_text")
        #expect(wide.model.layers.contains { $0.selfAttn?.wideSparseSelect == true } == eligible)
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
            if eligible && Qwen4ExpBatchedSparseQSA.architectureVerified {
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

    /// The batched sparse decode/verify optimizations
    /// (`DARKBLOOM_QWEN4_SPARSE_BATCH_OPT`, default off): `.all` turns on
    /// the pipelined batched rows, adaptive wide selection, adaptive value
    /// partitions, four-slot gather and verify batching for a `qwen4_moe_text`
    /// model; three sparse decode rows emit exactly the tokens each row emits
    /// alone with the switch off, and the optimized paths ran.
    @Test func testSparseBatchOptimizationsKeepRowsAloneTokens() async throws {
        let off = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        let on = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(true) {
            Qwen4ExpSparseBatchOptimizations.$override.withValue(
                Qwen4ExpSparseBatchOptimizations.Flags.all
            ) {
                productionAttentionModel()
            }
        }
        #expect(
            on.model.layers.contains {
                ($0.selfAttn?.sparseBatchOptimizations ?? []) == .all
            })
        #expect(
            off.model.layers.allSatisfy {
                ($0.selfAttn?.sparseBatchOptimizations ?? []) == []
            })
        let eligible = Qwen4ExpDecodeSelector.usesV2(modelType: "qwen4_moe_text")
        if eligible {
            let ultra = Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra"
            #expect(on.model.layers.contains { $0.selfAttn?.wideSparseSelect == true } == ultra)
            #expect(on.model.layers.contains { $0.selfAttn?.batchedSparseVerify == true })
        }
        on.prepareSparseRowsSelfChecks()
        let requests = Self.budgetRequests([(2_100, 24), (2_300, 24), (2_060, 24)])
        for depth in [0, 2] {
            var expected: [CBv2RequestID: [Int]] = [:]
            for request in requests {
                let alone = try await budgetRun(off, depth: depth, rows: 1, [request])
                expected[request.id] = alone[request.id]?.tokens
            }
            Qwen4ExpSparseBatchOptInvocation.resetForTesting()
            // With JOINT_KV the requests' writes and copies go together instead.
            func joint() -> UInt64 { CBv2WayCounts.bySize(.jointWrite).values.reduce(0, +) }
            let before = joint()
            let together = try await budgetRun(on, depth: depth, rows: requests.count, requests)
            let counters = Qwen4ExpSparseBatchOptInvocation.snapshot()
            print("qwen4 sparse batch opt counters depth \(depth): \(counters)")
            if Qwen4ExpBatchedSparseQSA.architectureVerified {
                #expect(counters.pipelinedRows > 0)
                #expect(counters.gatherSlotRows > 0 || joint() > before)
            }
            for request in requests {
                #expect(together[request.id]?.finishReason == .length, "\(request.id)")
                #expect(
                    together[request.id]?.tokens == expected[request.id],
                    "optimized depth \(depth) rows \(requests.count) \(request.id)")
            }
        }
    }

    /// `DARKBLOOM_QWEN4_SPARSE_BATCH_OPT=b3parts16` (default off): three
    /// sparse decode rows request 16 value partitions for the batched step,
    /// emit exactly the tokens each row emits alone with the batched sparse
    /// path off, and record the activation on M5 Ultra.
    @Test func testB3DecodePartitionOptimizationKeepsRowsAloneTokens() async throws {
        let off = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(false) {
            productionAttentionModel()
        }
        let flags = Qwen4ExpSparseBatchOptimizations.parse("b3parts16")
        #expect(flags.decodePartitions == 16)
        let on = Qwen4ExpBatchedSparseQSA.$enabledOverride.withValue(true) {
            Qwen4ExpSparseBatchOptimizations.$override.withValue(flags) {
                productionAttentionModel()
            }
        }
        #expect(
            on.model.layers.contains {
                ($0.selfAttn?.sparseBatchOptimizations ?? []) == flags
            })
        on.prepareSparseRowsSelfChecks()
        // The engine prefills one chunk a step, so the first two rows must still be
        // decoding when the third finishes its prefill: only then does a step batch three.
        let requests = Self.budgetRequests([(2_100, 96), (2_300, 64), (2_060, 24)])
        var expected: [CBv2RequestID: [Int]] = [:]
        for request in requests {
            let alone = try await budgetRun(off, depth: 0, rows: 1, [request])
            expected[request.id] = alone[request.id]?.tokens
        }
        Qwen4ExpSparseBatchOptInvocation.resetForTesting()
        let together = try await budgetRun(on, depth: 0, rows: requests.count, requests)
        let counters = Qwen4ExpSparseBatchOptInvocation.snapshot()
        print("qwen4 b3 decode partition counters: \(counters)")
        if Qwen4ExpBatchedSparseQSA.architectureVerified {
            #expect(counters.decodePartitionRows > 0)
        } else {
            #expect(counters.decodePartitionRows == 0)
        }
        for request in requests {
            #expect(together[request.id]?.finishReason == .length, "\(request.id)")
            #expect(
                together[request.id]?.tokens == expected[request.id],
                "b3parts16 rows \(requests.count) \(request.id)")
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
        // `first` is the qwen4_moe default since RC3; the baseline turns it off.
        let off = Qwen4ExpCPUPreramp.$modeOverride.withValue(.off) {
            productionAttentionModel()
        }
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
    /// on by default for all `qwen4_*` (A3B and Flash-Next) unless an off word;
    /// other families never match the Qwen4-scoped switch.
    @Test func testIdleWakeIsOnForA3BUnlessSwitchedOff() {
        let key = Qwen4ExpIdleWake.environmentKey
        for modelType in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"] {
            #expect(
                Qwen4ExpIdleWake.applies(modelType: modelType, environment: [:]), "\(modelType)")
            for off in ["0", "false", "no", " OFF "] {
                #expect(
                    !Qwen4ExpIdleWake.applies(modelType: modelType, environment: [key: off]),
                    "\(modelType) \(off)")
            }
        }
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
    /// off by default for all `qwen4_*` (eliminates lone-request wake delay on
    /// A3B); an on word opts in; other families never match.
    @Test func testIdleWakeCoalesceIsOnForA3BUnlessSwitchedOff() {
        let key = Qwen4ExpIdleWakeCoalesce.environmentKey
        for modelType in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"] {
            #expect(
                !Qwen4ExpIdleWakeCoalesce.applies(modelType: modelType, environment: [:]),
                "\(modelType)")
            for off in ["0", "false", "no", " OFF "] {
                #expect(
                    !Qwen4ExpIdleWakeCoalesce.applies(
                        modelType: modelType, environment: [key: off]),
                    "\(modelType) \(off)")
            }
            for on in ["1", "on", "true", "yes"] {
                #expect(
                    Qwen4ExpIdleWakeCoalesce.applies(modelType: modelType, environment: [key: on]),
                    "\(modelType) \(on)")
            }
        }
        #expect(
            !Qwen4ExpIdleWakeCoalesce.applies(modelType: "qwen3_5_moe", environment: [key: "1"]))
        if ProcessInfo.processInfo.environment[key] == nil {
            let model = productionAttentionModel()
            #expect(!model.idleWakeCoalesce)
            #expect(!model.cbv2IdleWakeCoalesce)
        }
        let on = Qwen4ExpIdleWakeCoalesce.$enabledOverride.withValue(true) {
            productionAttentionModel()
        }
        #expect(on.cbv2IdleWakeCoalesce)
    }

    /// The idle wake's second stage (`Qwen4ExpIdleWakeLongBackoff`,
    /// `DARKBLOOM_QWEN4_IDLE_WAKE_LONG_BACKOFF`): on by default for all
    /// `qwen4_*` (A3B and Flash-Next) unless an off word; other families never match.
    @Test func testIdleWakeLongBackoffIsOnForA3BUnlessSwitchedOff() {
        let key = Qwen4ExpIdleWakeLongBackoff.environmentKey
        for modelType in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"] {
            #expect(
                Qwen4ExpIdleWakeLongBackoff.applies(modelType: modelType, environment: [:]),
                "\(modelType)")
            for off in ["0", "false", "no", " OFF "] {
                #expect(
                    !Qwen4ExpIdleWakeLongBackoff.applies(
                        modelType: modelType, environment: [key: off]),
                    "\(modelType) \(off)")
            }
        }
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
}
