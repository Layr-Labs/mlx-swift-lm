import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The last two pieces of a prompt in one step (`Qwen4ExpPromptPair`): the
/// logits, every row the drafter keeps, every cache, the recurrent state
/// between the pieces and the prefix checkpoint are those of two steps. The
/// joint expert launch needs the real geometry and has its own load check.
final class Qwen4ExpPromptPairTests: XCTestCase {
    private func model() -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
        // Two requests may write together, and the engine sets the 2,048 grid.
        c.modelType = "qwen4_moe"
        c.hiddenSize = 64
        c.hiddenLayers = 5
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 64
        c.linearNumValueHeads = 2
        c.linearNumKeyHeads = 1
        c.linearKeyHeadDim = 64
        c.linearValueHeadDim = 64
        c.vocabularySize = 64
        c.maxPositionEmbeddings = 8192
        c.fullAttentionInterval = 2
        c.layerTypes = [
            "linear_attention", "linear_attention", "qwen_sparse_attention", "linear_attention",
            "qwen_sparse_attention",
        ]
        c.hcCount = 2
        c.hcLowrank = 8
        // As in the served model: the n-gram table sits in the second layer.
        c.pleLayerIds = [2]
        c.pleEmbedDim = 128
        c.pleConvKernelSize = 3
        c.ngramSize = 3
        c.headsPerNgram = 2
        c.ngramVocabSizeBase = 17
        c.makeNgramVocabSizeDivisibleBy = 8
        c.splitNgramParts = 1
        c.eosTokenId = [0]
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 32
        c.indexerBudget = 2048
        c.indexerCompressRatio = 4
        c.numExperts = 4
        c.numExpertsPerTok = 2
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        MLXRandom.seed(9203)
        let model = Qwen4ExpTextModel(c, pleResidency: .memory)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    private static func tokens(_ count: Int) -> [Int] { (0 ..< count).map { 1 + ($0 * 7 + 3) % 61 } }

    private struct Run {
        var hidden: [MLXArray] = []
        var logits = MLXArray(0)
        var middle: [Int: CBv2RecurrentLayerState] = [:]
        var state: [MLXArray] = []
    }

    /// `lead` whole pieces, then a whole and a last piece, together or apart.
    private func run(_ model: Qwen4ExpTextModel, lead: Int, last: Int, together: Bool) throws -> Run
    {
        let kinds = model.cbv2LayerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 512 << 20, maxPrefillChunk: 2048, nominalMaxSequenceLength: 8192,
                segmentSizeBytes: 64 << 10, layerDTypes: kinds.map { _ in .bfloat16 }))
        let prompt = Self.tokens((lead + 1) * 2048 + last)
        let rows = try backend.makeSequenceState(
            layerKinds: kinds, promptLength: prompt.count, maxLength: prompt.count + 8)
        let caches = backend.makeLayerCaches()
        for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
        let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
        func window(_ range: Range<Int>) -> MLXArray {
            MLXArray(prompt[range].map(Int32.init), [1, range.count])
        }
        let kv = caches as [any KVCache]
        func inner() -> [MLXArray] { kv.flatMap { $0.innerState() } }
        var result = Run()
        func one(_ range: Range<Int>, _ requirement: CBv2PrefillRequirement) throws {
            let transaction = try recurrent.bind()
            let out = model.cbv2ForwardWithHiddenForPrefill(
                window(range), caches: kv, recurrentState: [transaction], positionIds: nil,
                requirement: requirement)
            eval([out.logits, out.lastHidden] + (try transaction.evaluate()) + inner())
            try transaction.commit()
            result.hidden.append(out.lastHidden)
            result.logits = out.logits
        }
        for piece in 0 ..< lead { try one(piece * 2048 ..< (piece + 1) * 2048, .evaluationOnly) }
        let start = lead * 2048
        if together {
            let transaction = try recurrent.bind()
            let leading = try XCTUnwrap(transaction.makeLeadingWindow())
            let out = model.cbv2ForwardPromptPieces(
                window(start ..< start + 2048), window(start + 2048 ..< prompt.count), caches: kv,
                leading: leading, recurrentState: transaction, requirement: .lastPositionLogits)
            result.middle = try XCTUnwrap(leading.leadingWindowStates)
            eval(
                [out.logits, out.firstHidden, out.lastHidden] + (try transaction.evaluate())
                    + inner() + result.middle.values.flatMap { [$0.conv!, $0.ssm!] })
            try transaction.commit()
            result.hidden += [out.firstHidden, out.lastHidden]
            result.logits = out.logits
        } else {
            try one(start ..< start + 2048, .evaluationOnly)
            result.middle = try XCTUnwrap(recurrent.confirmedStateSnapshot())
            try one(start + 2048 ..< prompt.count, .lastPositionLogits)
        }
        let states = try XCTUnwrap(recurrent.confirmedStateSnapshot())
        result.state = states.keys.sorted().flatMap { [states[$0]!.conv!, states[$0]!.ssm!] }
        for row in rows.compactMap({ $0 as? PagedSequenceKV }) {
            let views = row.gatherRange(start: 0, count: prompt.count)
            let index = try row.snapshotQwen4Indexer(at: prompt.count, compressRatio: 4)
            result.state += [views.keys, views.values, index.indexKeys]
            result.state += index.pooledIndexKeys.map { [$0] } ?? []
        }
        eval(result.state)
        for cache in caches { cache.setRows([]) }
        backend.release(rows)
        return result
    }

    private func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.shape == b.shape, a.dtype == b.dtype else { return false }
        let bits: DType = a.dtype.size == 2 ? .uint16 : .uint32
        return arrayEqual(a.view(dtype: bits), b.view(dtype: bits)).item(Bool.self)
    }

    func testBothPiecesKeepTheBitsOfTwoSteps() throws {
        let model = model()
        for history in [nil, 513] {
            model.mtpHistory = .init()
            model.mtpHistory.adopt(history)
            for (lead, last) in [(0, 128), (0, 129), (0, 407), (0, 1601), (0, 2048), (1, 700)] {
                let label = "history \(history ?? 0), \(lead) pieces before, last \(last)"
                let apart = try run(model, lead: lead, last: last, together: false)
                let before = Qwen4ExpPromptPair.snapshot().pairs
                let together = try run(model, lead: lead, last: last, together: true)
                XCTAssertEqual(Qwen4ExpPromptPair.snapshot().pairs - before, 1, label)
                XCTAssertTrue(same(apart.logits, together.logits), label)
                XCTAssertEqual(apart.hidden.count, together.hidden.count, label)
                for (index, (a, b)) in zip(apart.hidden, together.hidden).enumerated() {
                    let rows = max(0, a.dim(1) - (history ?? a.dim(1)))
                    XCTAssertTrue(
                        same(a[0..., rows..., 0...], b[0..., rows..., 0...]), "\(label) piece \(index)")
                }
                XCTAssertEqual(Set(apart.middle.keys), Set(together.middle.keys), label)
                for (layer, state) in apart.middle {
                    XCTAssertTrue(same(state.conv!, together.middle[layer]!.conv!), "\(label) \(layer)")
                    XCTAssertTrue(same(state.ssm!, together.middle[layer]!.ssm!), "\(label) \(layer)")
                }
                XCTAssertEqual(apart.state.count, together.state.count, label)
                for (index, (a, b)) in zip(apart.state, together.state).enumerated() {
                    XCTAssertTrue(same(a, b), "\(label) state \(index)")
                }
            }
        }
    }

    private func engine(
        _ store: CompleteCheckpointFixtureStore, together: Bool,
        configure: (inout CBv2SchedulerConfig) -> Void = { _ in }
    ) throws -> EngineV2 {
        let target = model()
        target.promptPair.set(together)
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 512 << 20, maxPrefillChunk: 2048, nominalMaxSequenceLength: 8192,
                segmentSizeBytes: 64 << 10, layerDTypes: observed.layerDTypes))
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: target.configuration, blockSize: 3, target: target,
            verificationMode: .rectangularExact)
        eval(assistant)
        var config = CBv2SchedulerConfig(
            maxConcurrentRequests: 2, maxBatchedTokensPerStep: 2048, prefillChunkSize: 2048,
            maxWaiting: 4, enablePrefixCache: true)
        configure(&config)
        let engine = EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(),
            schedulerConfig: config,
            admissionConfig: .init(watermarkFraction: 0), completePrefixCache: store,
            mtpDrafter: assistant,
            mtpConfig: .init(
                enabled: true, maxDraftTokens: 2, fixedDraftTokens: 2,
                verificationMode: .rectangularExact))
        let scheduler = engine.loopForTesting.scheduler
        XCTAssertEqual(scheduler.fixedPrefillChunkGrid, 2048)
        XCTAssertTrue(scheduler.disarmsSoloStripe)
        return engine
    }

    private func ask(_ id: UInt64, _ prompt: [Int], scores: Int = 0) -> CBv2Request {
        CBv2Request(
            id: .init(id), promptTokens: prompt,
            sampling: .init(temperature: 0, topLogprobs: scores), maxTokens: 12,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(100 + id))
    }

    /// Tokens, and each token's scores where asked for.
    private static func collect(_ stream: AsyncStream<CBv2Event>) async
        -> (tokens: [Int], scores: [[Float]], usage: CBv2Usage?)
    {
        var tokens: [Int] = []
        var scores: [[Float]] = []
        for await event in stream {
            switch event {
            case .delta(_, let ids, let logprobs):
                tokens += ids
                scores += (logprobs ?? []).map { [$0.logprob] + $0.topLogprobs.map(\.logprob) }
            case .finished(_, let usage): return (tokens, scores, usage)
            }
        }
        return (tokens, scores, nil)
    }

    /// Both engines' checkpoints: the same positions and the same bytes.
    private func assertSameCheckpoints(
        _ a: CompleteCheckpointFixtureStore, _ b: CompleteCheckpointFixtureStore
    ) {
        XCTAssertEqual(a.saved.map(\.manifest.position), b.saved.map(\.manifest.position))
        for (x, y) in zip(a.saved, b.saved) {
            let at = "checkpoint at \(x.manifest.position)"
            XCTAssertEqual(x.manifest.tensors.map(\.role), y.manifest.tensors.map(\.role), at)
            XCTAssertEqual(x.chunks.map(\.tensor), y.chunks.map(\.tensor), at)
            for (p, q) in zip(x.chunks, y.chunks) {
                XCTAssertEqual(
                    p.bytes, q.bytes, "\(at), \(x.manifest.tensors[p.tensor].role) at \(p.offset)")
            }
        }
    }

    /// A cold prompt, one that goes on from the checkpoint between its pieces,
    /// one that resumes with two pieces left, and one with token scores (it
    /// can't draft, but its prompt still records the drafter's history).
    func testTheEngineLeavesTheSameTokensScoresAndCheckpoints() async throws {
        let long = Self.tokens(2 * 2048 + 300)
        var other = long
        other[2100] = 2 + other[2100] % 59
        var scored = Self.tokens(2048 + 700)
        scored[5] = 2 + scored[5] % 59
        var next = scored
        next[2050] = 2 + next[2050] % 59
        var results: [[(tokens: [Int], scores: [[Float]], usage: CBv2Usage?)]] = []
        var stores: [CompleteCheckpointFixtureStore] = []
        for together in [false, true] {
            let store = CompleteCheckpointFixtureStore(segmentBytes: 1 << 20)
            let engine = try engine(store, together: together)
            var answers: [(tokens: [Int], scores: [[Float]], usage: CBv2Usage?)] = []
            for (index, (prompt, scores, reused, pairs)) in [
                (long, 0, 0, 1), (other, 0, 2048, 1), (scored, 3, 0, 1), (next, 0, 2048, 0),
            ].enumerated() {
                let request = ask(UInt64(index + 1), prompt, scores: scores)
                if reused > 0 { XCTAssertTrue(try store.stage(engine: engine, request: request)) }
                let before = Qwen4ExpPromptPair.snapshot().pairs
                let answer = await Self.collect(try engine.submit(request))
                XCTAssertEqual(
                    Qwen4ExpPromptPair.snapshot().pairs - before, together ? pairs : 0,
                    "request \(index)")
                XCTAssertEqual(answer.tokens.count, 12, "request \(index)")
                XCTAssertEqual(answer.scores.count, scores > 0 ? 12 : 0, "request \(index)")
                XCTAssertEqual(
                    answer.usage?.prefixCachePrefillTokensSaved ?? 0, reused, "request \(index)")
                answers.append(answer)
                store.finishPublicationCallbacks(engine: engine)
            }
            XCTAssertEqual(store.donationErrors, [])
            XCTAssertGreaterThan(try XCTUnwrap(engine.mtpMetricsSnapshot()).draftedTokens, 0)
            results.append(answers)
            stores.append(store)
            await engine.shutdown()
        }
        for (index, (a, b)) in zip(results[0], results[1]).enumerated() {
            XCTAssertEqual(a.tokens, b.tokens, "request \(index)")
            XCTAssertEqual(
                a.scores.map { $0.map(\.bitPattern) }, b.scores.map { $0.map(\.bitPattern) },
                "request \(index)")
        }
        XCTAssertTrue(stores[1].saved.contains { $0.manifest.position == 2048 })
        assertSameCheckpoints(stores[0], stores[1])
    }

    /// A request cancelled while both its pieces run, or joined by a second one,
    /// leaves the engine as two steps do: the others' tokens are their own and
    /// nothing stays reserved.
    func testCancellationAndCompanyKeepTheOthersTokens() async throws {
        let first = Self.tokens(2048 + 900)
        var second = Self.tokens(2048 + 500)
        second[7] = 2 + second[7] % 59
        let store = CompleteCheckpointFixtureStore(segmentBytes: 1 << 20)
        let alone = try engine(store, together: false)
        var want: [[Int]] = []
        for (id, prompt) in [first, second].enumerated() {
            want.append(await Self.collect(try alone.submit(ask(UInt64(id + 1), prompt))).tokens)
        }
        await alone.shutdown()
        let engine = try engine(CompleteCheckpointFixtureStore(segmentBytes: 1 << 20), together: true)
        for round in 0 ..< 6 {
            let id = UInt64(10 + round * 10)
            let cancelled = try engine.submit(ask(id, first))
            // From before its first step to well inside it.
            try await Task.sleep(nanoseconds: UInt64(round) * 4_000_000)
            engine.cancel(.init(id))
            _ = await Self.collect(cancelled)
            let left = try engine.submit(ask(id + 1, first))
            let right = try engine.submit(ask(id + 2, second))
            let got = [await Self.collect(left).tokens, await Self.collect(right).tokens]
            XCTAssertEqual(got, want, "round \(round)")
        }
        let reserved = engine.loopForTesting.onEngineQueueSync {
            (engine.admissionForTesting.bytesReserved, engine.loopForTesting.recurrentStates.isEmpty)
        }
        XCTAssertEqual(reserved.0, 0)
        XCTAssertTrue(reserved.1)
        await engine.shutdown()
    }

    /// A short text that reaches the engine while both pieces run is answered as
    /// if it were alone, and so is the prompt it met, with arrival order and an
    /// answer's first turns on.
    func testAShortTextThatArrivesDuringTheJoinedStepIsAnswered() async throws {
        let long = Self.tokens(2 * 2048 + 900)
        var short = Self.tokens(300)
        short[7] = 2 + short[7] % 59
        func order(_ config: inout CBv2SchedulerConfig) {
            config.arrivalOrderShortPromptTokens = 2048
            config.arrivalOrderFirstTurns = 8
        }
        let alone = try engine(CompleteCheckpointFixtureStore(segmentBytes: 1 << 20), together: false)
        var want: [[Int]] = []
        for (id, prompt) in [long, short].enumerated() {
            want.append(await Self.collect(try alone.submit(ask(UInt64(id + 1), prompt))).tokens)
        }
        await alone.shutdown()
        let engine = try engine(
            CompleteCheckpointFixtureStore(segmentBytes: 1 << 20), together: true, configure: order)
        XCTAssertNotNil(engine.loopForTesting.scheduler.arrivalOrderShortLimit)
        for round in 0 ..< 6 {
            let before = Qwen4ExpPromptPair.snapshot().pairs
            let first = try engine.submit(ask(UInt64(10 + round * 10), long))
            let deadline = Date().addingTimeInterval(60)
            // The model counts a pair while the step is being built.
            while Qwen4ExpPromptPair.snapshot().pairs == before, Date() < deadline {
                try await Task.sleep(nanoseconds: 50_000)
            }
            XCTAssertEqual(Qwen4ExpPromptPair.snapshot().pairs - before, 1, "round \(round)")
            // From right then to when the step has just ended.
            try await Task.sleep(nanoseconds: UInt64(round) * 2_000_000)
            let second = try engine.submit(ask(UInt64(11 + round * 10), short))
            let got = [await Self.collect(first).tokens, await Self.collect(second).tokens]
            XCTAssertEqual(got, want, "round \(round)")
        }
        let left = engine.loopForTesting.onEngineQueueSync {
            (engine.admissionForTesting.bytesReserved, engine.loopForTesting.recurrentStates.isEmpty)
        }
        XCTAssertEqual(left.0, 0)
        XCTAssertTrue(left.1)
        await engine.shutdown()
    }
}
