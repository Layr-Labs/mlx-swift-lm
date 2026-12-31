import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Qwen4 QSA prefill on native paged KV reads its history from the paged
/// backend's contiguous mirror (`Qwen4ExpPrefillMirror`) instead of gathering
/// it out of the pages for every chunk, with the same stream bits.
final class Qwen4PrefillMirrorTests: XCTestCase {
    private func model(modelType: String? = nil) -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
        if let modelType { c.modelType = modelType }
        c.hiddenSize = 64
        c.hiddenLayers = 4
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
        c.layerTypes = [
            "linear_attention", "qwen_sparse_attention", "linear_attention",
            "qwen_sparse_attention",
        ]
        c.hcCount = 4
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 64
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 32
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 4
        c.numExpertsPerTok = 2
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        MLXRandom.seed(9301)
        let model = Qwen4ExpTextModel(c)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    /// Three 20-token prompt chunks (each past the 16-token QSA budget, so
    /// they take the gathered sparse prefill), then one decode
    /// step. Returns every call's stream and the caches' mirror and gather
    /// counts.
    private func run(_ model: Qwen4ExpTextModel) throws -> (
        outputs: [MLXArray], mirrorChunks: Int, gathers: Int
    ) {
        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 96,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
        let rows = try backend.makeSequenceState(
            layerKinds: backend.layerKinds, promptLength: 0, maxLength: 96)
        let caches = backend.makeLayerCaches()
        for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows)
        }
        let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
        var outputs: [MLXArray] = []
        var calls: [[Int32]] = []
        for chunk in 0 ..< 3 {
            var tokens: [Int32] = []
            for position in 0 ..< 20 {
                tokens.append(Int32(1 + (chunk * 20 + position * 7 + 3) % 61))
            }
            calls.append(tokens)
        }
        calls.append([5])
        for tokens in calls {
            let transaction = try recurrent.bind()
            let hidden = model.model.cbv2ForwardResidual(
                MLXArray(tokens, [1, tokens.count]), caches: caches,
                recurrentState: [transaction])
            let state = try transaction.evaluate()
            eval([hidden] + state + caches.flatMap { $0.innerState() })
            try transaction.commit()
            outputs.append(hidden)
        }
        return (
            outputs, caches.reduce(0) { $0 + $1.prefillMirrorChunks },
            caches.reduce(0) { $0 + $1.prefillHistoryGathers }
        )
    }

    /// A mirrored window, a rollback, page-only writes that refill the row
    /// to the mirror's length, then another window: the window attends the
    /// refilled rows' K/V (the mirror is rebuilt), not the rolled-back ones.
    /// Verification widths never arm the mirror.
    func testMirrorIsRebuiltAfterRollbackAndPageOnlyWrites() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 96,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
        let rows = try backend.makeSequenceState(
            layerKinds: backend.layerKinds, promptLength: 0, maxLength: 96)
        let caches = backend.makeLayerCaches()
        for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows)
        }
        let cache = caches[0]
        let row = try XCTUnwrap(cache.rows.first as? PagedSequenceKV)
        func kv(_ tokens: Int, _ seed: UInt64) -> (MLXArray, MLXArray) {
            let k = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed))
                .asType(.bfloat16)
            let v = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed + 1))
                .asType(.bfloat16)
            eval(k, v)
            return (k, v)
        }
        let prompt = kv(20, 1)
        let rejected = kv(5, 3)
        let refill = kv(3, 5)
        let window = kv(5, 7)

        // Prompt chunk: the mirror arms for prompt widths only.
        Qwen4ExpPrefillMirror.arm(cache, keys: prompt.0, environment: [:])
        XCTAssertTrue(cache.prefillMirrorAllowed)
        Qwen4ExpPrefillMirror.arm(cache, keys: rejected.0, environment: [:])
        XCTAssertFalse(cache.prefillMirrorAllowed)
        Qwen4ExpPrefillMirror.arm(
            cache, keys: rejected.0, environment: [Qwen4ExpPrefillMirror.envFlag: "1"])
        XCTAssertFalse(cache.prefillMirrorAllowed)

        // Force the mirror on for every window to exercise the cache's own
        // reuse rule.
        cache.prefillMirrorAllowed = true
        _ = cache.updateKVAndAdvanceOffsets(keys: prompt.0, values: prompt.1)
        _ = cache.updateKVAndAdvanceOffsets(keys: rejected.0, values: rejected.1)
        XCTAssertEqual(cache.prefillMirrorChunks, 2)
        row.rollback(3)
        for t in 0 ..< 3 {
            _ = cache.updateKVAndAdvanceOffsets(
                keys: refill.0[0..., 0..., t ..< t + 1], values: refill.1[0..., 0..., t ..< t + 1])
        }
        XCTAssertEqual(row.absoluteOffset, 25)
        let gathersBefore = cache.prefillHistoryGathers
        let views = cache.updateKVAndAdvanceOffsets(keys: window.0, values: window.1)
        XCTAssertEqual(cache.prefillHistoryGathers, gathersBefore + 1, "mirror rebuilt")
        let expectedKeys = concatenated(
            [prompt.0, rejected.0[0..., 0..., 0 ..< 2], refill.0, window.0], axis: 2)
        let expectedValues = concatenated(
            [prompt.1, rejected.1[0..., 0..., 0 ..< 2], refill.1, window.1], axis: 2)
        eval(views[0].keys, views[0].values, expectedKeys, expectedValues)
        XCTAssertEqual(
            Qwen4ExpKernelSupport.bitPatterns(views[0].keys),
            Qwen4ExpKernelSupport.bitPatterns(expectedKeys))
        XCTAssertEqual(
            Qwen4ExpKernelSupport.bitPatterns(views[0].values),
            Qwen4ExpKernelSupport.bitPatterns(expectedValues))
    }

    /// The mirror serves prompt chunks only. A one-token write and a
    /// selected-KV write bypass it and drop it; an MTP verify window neither
    /// reads nor keeps it and attends the pages' rows (a mirror kept across
    /// verify rounds could match a window's offset by count while holding
    /// rolled-back draft rows).
    func testMirrorIsDroppedPastThePromptAndNeverServesAVerifyWindow() throws {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 64,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16]))
        let rows = try backend.makeSequenceState(
            layerKinds: backend.layerKinds, promptLength: 0, maxLength: 64)
        let cache = try XCTUnwrap(backend.makeLayerCaches().first)
        cache.setRows([try XCTUnwrap(rows[0])])
        defer {
            Stream.gpu.synchronize()
            cache.setRows([])
            backend.release(rows)
        }
        cache.prefillMirrorAllowed = true
        func kv(_ n: Int, _ seed: Float) -> MLXArray {
            (MLXArray(0 ..< Int32(n * 64)).asType(.float32).reshaped([1, 1, n, 64]) * 0.03125
                + seed).asType(.bfloat16)
        }
        func bits(_ a: MLXArray) -> [UInt32] { Qwen4ExpKernelSupport.bitPatterns(a) }

        // A prompt chunk writes through the mirror.
        let (k0, v0) = (kv(4, 1), kv(4, 2))
        var views = cache.updateKVAndAdvanceOffsets(keys: k0, values: v0)
        eval(views.flatMap { [$0.keys, $0.values] } + cache.innerState())
        XCTAssertEqual(cache.prefillMirrorChunks, 1)
        XCTAssertGreaterThan(cache.prefillMirrorBytes, 0)

        // A verify window: no mirror read, mirror dropped, the pages' rows.
        let (k1, v1) = (kv(3, 3), kv(3, 4))
        cache.mtpSerializesRectangularAttention = true
        views = cache.updateKVAndAdvanceOffsets(keys: k1, values: v1)
        cache.mtpSerializesRectangularAttention = false
        eval(views.flatMap { [$0.keys, $0.values] } + cache.innerState())
        XCTAssertEqual(cache.prefillMirrorChunks, 1)
        XCTAssertEqual(cache.prefillMirrorBytes, 0)
        XCTAssertEqual(bits(views[0].keys), bits(concatenated([k0, k1], axis: 2)))
        XCTAssertEqual(bits(views[0].values), bits(concatenated([v0, v1], axis: 2)))

        // A later prompt-style chunk re-seeds the mirror; a one-token write
        // then drops it.
        views = cache.updateKVAndAdvanceOffsets(keys: kv(2, 5), values: kv(2, 6))
        eval(views.flatMap { [$0.keys, $0.values] } + cache.innerState())
        XCTAssertEqual(cache.prefillMirrorChunks, 2)
        XCTAssertGreaterThan(cache.prefillMirrorBytes, 0)
        views = cache.updateKVAndAdvanceOffsets(keys: kv(1, 7), values: kv(1, 8))
        eval(views.flatMap { [$0.keys, $0.values] } + cache.innerState())
        XCTAssertEqual(cache.prefillMirrorBytes, 0)
    }

    /// Prompt chunks of widths that end mid-block extend the pooled index
    /// bank by their completed blocks only (`Qwen4ExpPooledIndex`), then the
    /// decode steps (one completes a block) re-pool as before: every stream
    /// bit equals the full re-pool's, chunk by chunk and step by step.
    func testIncrementalPooledBankKeepsTheBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        XCTAssertTrue(Qwen4ExpPooledIndex.prefillEnabled(environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPooledIndex.prefillEnabled(environment: [
                Qwen4ExpPooledIndex.prefillEnvFlag: "0"
            ]))
        func run() throws -> [MLXArray] {
            let backend = try PagedKVBackend(
                layerKinds: model.cbv2LayerKinds,
                config: .init(
                    capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 128,
                    segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
            let rows = try backend.makeSequenceState(
                layerKinds: backend.layerKinds, promptLength: 0, maxLength: 128)
            let caches = backend.makeLayerCaches()
            for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows)
            }
            let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
            var calls: [[Int32]] = []
            var position = 0
            for width in [18, 22, 19, 21, 1, 1, 1, 1, 1] {
                calls.append((0 ..< width).map { Int32(1 + ((position + $0) * 7 + 3) % 61) })
                position += width
            }
            var outputs: [MLXArray] = []
            for tokens in calls {
                let transaction = try recurrent.bind()
                let hidden = model.model.cbv2ForwardResidual(
                    MLXArray(tokens, [1, tokens.count]), caches: caches,
                    recurrentState: [transaction])
                let state = try transaction.evaluate()
                eval([hidden] + state + caches.flatMap { $0.innerState() })
                try transaction.commit()
                outputs.append(hidden)
            }
            return outputs
        }
        let incremental = try run()
        let full = try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpPooledIndex.prefillEnvFlag: "0"
        ]) { try run() }
        XCTAssertEqual(incremental.count, full.count)
        for (index, (a, b)) in zip(incremental, full).enumerated() {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index)")
        }
    }

    /// The mirror's capacity follows the prompt, not the row's maximum
    /// length (prompt plus `max_tokens`): twice the rows held, grown with a
    /// copy of the held rows. Every window still reads the chunks' bits.
    func testMirrorGrowsWithThePromptNotTheMaximumLength() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        XCTAssertEqual(PagedLayerCache.mirrorCapacity(needed: 2048, maximum: 1 << 20), 16384)
        XCTAssertEqual(PagedLayerCache.mirrorCapacity(needed: 10000, maximum: 1 << 20), 20480)
        XCTAssertEqual(PagedLayerCache.mirrorCapacity(needed: 10000, maximum: 12000), 12000)
        XCTAssertTrue(PagedLayerCache.mirrorGrowthEnabled)
        XCTAssertEqual(
            PagedLayerCache.mirrorCapacity(needed: 2048, maximum: 1 << 20, growth: false), 1 << 20)
        let model = model()
        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 4096,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
        let rows = try backend.makeSequenceState(
            layerKinds: backend.layerKinds, promptLength: 0, maxLength: 4096)
        let caches = backend.makeLayerCaches()
        for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows)
        }
        let cache = caches[0]
        func kv(_ tokens: Int, _ seed: UInt64) -> (MLXArray, MLXArray) {
            let k = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed))
                .asType(.bfloat16)
            let v = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed + 1))
                .asType(.bfloat16)
            eval(k, v)
            return (k, v)
        }
        let first = kv(20, 11)
        let second = kv(30, 13)
        let bytesPerRow = 2 * 64 * 2  // K and V, one head of 64, bfloat16
        try PagedLayerCache.$mirrorGrowthOverride.withValue((8, 8)) {
            cache.prefillMirrorAllowed = true
            _ = cache.updateKVAndAdvanceOffsets(keys: first.0, values: first.1)
            XCTAssertEqual(cache.prefillMirrorBytes, 40 * bytesPerRow, "twice the 20 rows held")
            let views = cache.updateKVAndAdvanceOffsets(keys: second.0, values: second.1)
            XCTAssertEqual(cache.prefillMirrorBytes, 104 * bytesPerRow, "grown for 50 rows")
            XCTAssertEqual(cache.prefillMirrorChunks, 2)
            let expectedKeys = concatenated([first.0, second.0], axis: 2)
            let expectedValues = concatenated([first.1, second.1], axis: 2)
            eval(views[0].keys, views[0].values, expectedKeys, expectedValues)
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(views[0].keys),
                Qwen4ExpKernelSupport.bitPatterns(expectedKeys))
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(views[0].values),
                Qwen4ExpKernelSupport.bitPatterns(expectedValues))
            _ = try XCTUnwrap(views.first)
        }
    }

    /// A `qwen4_moe` target's decode steps and verification-width windows
    /// extend the pooled index bank (`Qwen4ExpPooledIndex.decodeEnabled`):
    /// through prompt chunks, decode steps that complete blocks and two
    /// five-column windows, every hidden state and every QSA layer's logical
    /// bank equal the full re-pool's (`DARKBLOOM_QWEN4_QSA_POOLED_INCREMENTAL=0`).
    func testDecodePooledBankKeepsTheBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let incrementalModel = model(modelType: "qwen4_moe_text")
        let fullModel = Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpPooledIndex.envFlag: "0"
        ]) { model(modelType: "qwen4_moe_text") }
        func attentions(_ model: Qwen4ExpTextModel) -> [Qwen4ExpAttention] {
            model.model.layers.compactMap { $0.selfAttn }
        }
        XCTAssertFalse(attentions(incrementalModel).isEmpty)
        XCTAssertTrue(attentions(incrementalModel).allSatisfy(\.pooledIncrementalDecode))
        XCTAssertTrue(attentions(fullModel).allSatisfy { !$0.pooledIncrementalDecode })
        func run(_ model: Qwen4ExpTextModel) throws -> (outputs: [MLXArray], banks: [[MLXArray]]) {
            let backend = try PagedKVBackend(
                layerKinds: model.cbv2LayerKinds,
                config: .init(
                    capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 128,
                    segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
            let rows = try backend.makeSequenceState(
                layerKinds: backend.layerKinds, promptLength: 0, maxLength: 128)
            let caches = backend.makeLayerCaches()
            for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows)
            }
            let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
            var calls: [[Int32]] = []
            var position = 0
            for width in [18, 22, 1, 1, 1, 1, 1, 1, 1, 5, 1, 1, 1, 5, 1, 1] {
                calls.append((0 ..< width).map { Int32(1 + ((position + $0) * 7 + 3) % 61) })
                position += width
            }
            var outputs: [MLXArray] = []
            var banks: [[MLXArray]] = []
            for tokens in calls {
                let transaction = try recurrent.bind()
                let hidden = model.model.cbv2ForwardResidual(
                    MLXArray(tokens, [1, tokens.count]), caches: caches,
                    recurrentState: [transaction])
                let state = try transaction.evaluate()
                eval([hidden] + state + caches.flatMap { $0.innerState() })
                try transaction.commit()
                outputs.append(hidden)
                banks.append(
                    caches.compactMap { $0 as? any CBv2Qwen4GatheredCache }.compactMap {
                        Qwen4ExpPooledIndex.logicalKeys(
                            $0.qwen4PooledIndexKeys, blocks: $0.qwen4PooledIndexBlocks)
                    })
            }
            return (outputs, banks)
        }
        let incremental = try run(incrementalModel)
        let full = try run(fullModel)
        XCTAssertEqual(incremental.outputs.count, full.outputs.count)
        for (index, (a, b)) in zip(incremental.outputs, full.outputs).enumerated() {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index)")
        }
        for (index, (a, b)) in zip(incremental.banks, full.banks).enumerated() {
            XCTAssertEqual(a.count, b.count, "banks \(index)")
            XCTAssertFalse(a.isEmpty, "banks \(index)")
            for (layer, (x, y)) in zip(a, b).enumerated() {
                eval(x, y)
                XCTAssertEqual(
                    Qwen4ExpKernelSupport.bitPatterns(x), Qwen4ExpKernelSupport.bitPatterns(y),
                    "bank call \(index) layer \(layer)")
            }
        }
    }

    func testQSAPrefillReadsTheMirrorWithTheSameBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let mirrored = try run(model)
        let gathered = try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpPrefillMirror.envFlag: "0"
        ]) { try run(model) }
        // Every chunk is past the budget (20 > 16), so each of the three
        // chunks of both QSA layers writes through the mirror, which starts
        // empty; without it chunks 2 and 3 each gather the history.
        XCTAssertEqual(mirrored.mirrorChunks, 3 * 2)
        XCTAssertEqual(mirrored.gathers, 0)
        XCTAssertEqual(gathered.mirrorChunks, 0)
        XCTAssertEqual(gathered.gathers, 2 * 2)
        XCTAssertEqual(mirrored.outputs.count, gathered.outputs.count)
        for (index, (a, b)) in zip(mirrored.outputs, gathered.outputs).enumerated() {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index)")
        }
    }

    // MARK: - A row's mirror ends with its prompt (`Qwen4ExpPrefillMirror.release`)

    private func pagedCaches(
        _ model: Qwen4ExpTextModel, rows count: Int = 1, maxLength: Int = 96
    ) throws -> (backend: PagedKVBackend, rows: [[CBv2SequenceKV?]], caches: [PagedLayerCache]) {
        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: maxLength,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
        var rows: [[CBv2SequenceKV?]] = []
        for _ in 0 ..< count {
            rows.append(
                try backend.makeSequenceState(
                    layerKinds: backend.layerKinds, promptLength: 0, maxLength: maxLength))
        }
        return (backend, rows, backend.makeLayerCaches())
    }

    private func bind(_ caches: [PagedLayerCache], _ row: [CBv2SequenceKV?]) throws {
        for (cache, state) in zip(caches, row) { cache.setRows([try XCTUnwrap(state)]) }
    }

    private func randomKV(_ tokens: Int, _ seed: UInt64) -> (MLXArray, MLXArray) {
        let k = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed)).asType(.bfloat16)
        let v = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed + 1))
            .asType(.bfloat16)
        eval(k, v)
        return (k, v)
    }

    private func assertBits(
        _ views: [(keys: MLXArray, values: MLXArray)], _ keys: MLXArray, _ values: MLXArray,
        _ message: String, file: StaticString = #filePath, line: UInt = #line
    ) {
        eval(views[0].keys, views[0].values, keys, values)
        XCTAssertEqual(
            Qwen4ExpKernelSupport.bitPatterns(views[0].keys),
            Qwen4ExpKernelSupport.bitPatterns(keys),
            message, file: file, line: line)
        XCTAssertEqual(
            Qwen4ExpKernelSupport.bitPatterns(views[0].values),
            Qwen4ExpKernelSupport.bitPatterns(values), message, file: file, line: line)
    }

    /// Three mirrored prompt chunks, then decode steps: the first decode
    /// step drops the row's mirror in both QSA layers and disarms the
    /// caches. Without the release (`releaseEnvFlag` = 0) the caches stay
    /// armed, and since main's prompt-mirror fix (5c306030) the paged cache
    /// drops the mirror at that first one-token write itself. Every hidden
    /// state has the bits of that run and of the run with no mirror at all.
    func testMirrorIsReleasedAtTheRowsFirstDecodeStep() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        XCTAssertTrue(Qwen4ExpPrefillMirror.releaseEnabled(environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.releaseEnabled(environment: [
                Qwen4ExpPrefillMirror.releaseEnvFlag: "0"
            ]))
        let flag = Qwen4ExpPrefillMirror.releaseEnvFlag
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.releaseApplies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.releaseApplies(modelType: "qwen4_moe_text", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.releaseApplies(modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.releaseApplies(modelType: "qwen4_moe", environment: [flag: "0"]))
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.releaseApplies(modelType: "qwen4_exp", environment: [flag: "1"]))
        let model = model(modelType: "qwen4_moe")
        func run() throws -> (outputs: [MLXArray], bytes: [Int], armed: Bool) {
            let (backend, rows, caches) = try pagedCaches(model)
            // A3B's charged mirror needs a bound admission
            // (`DARKBLOOM_QWEN4_PREFILL_MIRROR_NEEDS_ADMISSION`), as the engine
            // binds its segmented pool's.
            backend.pool.memoryAdmission = AdmissionV2(
                layerKinds: backend.layerKinds, bytesCapacity: 8 << 20,
                config: .init(watermarkFraction: 0))
            try bind(caches, rows[0])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
            }
            let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
            var calls: [[Int32]] = []
            for chunk in 0 ..< 3 {
                calls.append((0 ..< 20).map { Int32(1 + (chunk * 20 + $0 * 7 + 3) % 61) })
            }
            calls += [[5], [9], [13]]
            var outputs: [MLXArray] = []
            var bytes: [Int] = []
            for tokens in calls {
                let transaction = try recurrent.bind()
                let hidden = model.model.cbv2ForwardResidual(
                    MLXArray(tokens, [1, tokens.count]), caches: caches,
                    recurrentState: [transaction])
                let state = try transaction.evaluate()
                eval([hidden] + state + caches.flatMap { $0.innerState() })
                try transaction.commit()
                outputs.append(hidden)
                bytes.append(caches.reduce(0) { $0 + $1.prefillMirrorBytes })
            }
            return (outputs, bytes, caches.contains { $0.prefillMirrorAllowed })
        }
        let released = try run()
        let kept = try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpPrefillMirror.releaseEnvFlag: "0"
        ]) { try run() }
        let unmirrored = try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpPrefillMirror.envFlag: "0"
        ]) { try run() }
        XCTAssertGreaterThan(released.bytes[2], 0, "the prompt is mirrored")
        XCTAssertEqual(Array(released.bytes[3...]), [0, 0, 0], "released at the first decode step")
        XCTAssertFalse(released.armed)
        XCTAssertEqual(
            Array(kept.bytes[3...]), [0, 0, 0], "without the release the one-token write drops it")
        XCTAssertTrue(kept.armed, "and the caches stay armed")
        XCTAssertEqual(unmirrored.bytes, Array(repeating: 0, count: 6))
        for (index, ((a, b), c)) in zip(zip(released.outputs, kept.outputs), unmirrored.outputs)
            .enumerated()
        {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index) vs kept")
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(c),
                "call \(index) vs no mirror")
        }
    }

    /// Flash-Next (`qwen4_exp`) skips the release unless its switch is on;
    /// since main's prompt-mirror fix (5c306030) the paged cache drops a
    /// row's mirror at its first one-token write itself. After three mirrored
    /// chunks the first decode step frees the prompt's mirror either way,
    /// with the same hidden-state bits.
    func testFlashNextDropsItsMirrorAtTheFirstDecodeStepEitherWay() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        func run(_ environment: [String: String]) throws -> (outputs: [MLXArray], bytes: [Int]) {
            try Qwen4ExpKernelSupport.withEnvironment(environment) {
                let model = model()
                XCTAssertEqual(model.configuration.modelType, "qwen4_exp_text")
                let (backend, rows, caches) = try pagedCaches(model)
                try bind(caches, rows[0])
                defer {
                    Stream.gpu.synchronize()
                    for cache in caches { cache.setRows([]) }
                    backend.release(rows[0])
                }
                let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
                var calls: [[Int32]] = []
                for chunk in 0 ..< 3 {
                    calls.append((0 ..< 20).map { Int32(1 + (chunk * 20 + $0 * 7 + 3) % 61) })
                }
                calls += [[5], [9], [13]]
                var outputs: [MLXArray] = []
                var bytes: [Int] = []
                for tokens in calls {
                    let transaction = try recurrent.bind()
                    let hidden = model.model.cbv2ForwardResidual(
                        MLXArray(tokens, [1, tokens.count]), caches: caches,
                        recurrentState: [transaction])
                    let state = try transaction.evaluate()
                    eval([hidden] + state + caches.flatMap { $0.innerState() })
                    try transaction.commit()
                    outputs.append(hidden)
                    bytes.append(caches.reduce(0) { $0 + $1.prefillMirrorBytes })
                }
                return (outputs, bytes)
            }
        }
        let kept = try run([:])
        let released = try run([Qwen4ExpPrefillMirror.releaseEnvFlag: "1"])
        XCTAssertGreaterThan(kept.bytes[2], 0, "the prompt is mirrored")
        XCTAssertEqual(Array(kept.bytes[3...]), [0, 0, 0], "dropped at the first decode write")
        XCTAssertEqual(Array(released.bytes[3...]), [0, 0, 0], "released when the switch is on")
        for (index, (a, b)) in zip(kept.outputs, released.outputs).enumerated() {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index)")
        }
    }

    /// The hazard the release removes: a mirrored prompt, then an MTP
    /// verification window of 4 rows, a rollback of 2, and another 4-row
    /// window. Without the release the cache is still armed from the prompt,
    /// so the first window writes through the mirror and the second, after
    /// the rollback, rebuilds it with a whole-history gather. With it, both
    /// windows read the pages and no mirror is made; both read the bits the
    /// pages hold.
    func testVerifyWindowsAfterARollbackDoNotRebuildTheMirror() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let prompt = randomKV(20, 21)
        let first = randomKV(4, 23)
        let second = randomKV(4, 25)
        func run(_ environment: [String: String]) throws -> (
            chunks: Int, gathers: Int, bytes: Int, views: [(keys: MLXArray, values: MLXArray)]
        ) {
            let (backend, rows, caches) = try pagedCaches(model)
            try bind(caches, rows[0])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
            }
            let cache = caches[0]
            let row = try XCTUnwrap(cache.rows.first as? PagedSequenceKV)
            Qwen4ExpPrefillMirror.arm(cache, keys: prompt.0, environment: [:])
            XCTAssertTrue(cache.prefillMirrorAllowed)
            _ = cache.updateKVAndAdvanceOffsets(keys: prompt.0, values: prompt.1)
            Qwen4ExpPrefillMirror.release(cache, rows: 4, environment: environment)
            _ = cache.updateKVAndAdvanceOffsets(keys: first.0, values: first.1)
            row.rollback(2)
            Qwen4ExpPrefillMirror.release(cache, rows: 4, environment: environment)
            let views = cache.updateKVAndAdvanceOffsets(keys: second.0, values: second.1)
            return (
                cache.prefillMirrorChunks, cache.prefillHistoryGathers, cache.prefillMirrorBytes,
                views
            )
        }
        let expectedKeys = concatenated(
            [prompt.0, first.0[0..., 0..., 0 ..< 2], second.0], axis: 2)
        let expectedValues = concatenated(
            [prompt.1, first.1[0..., 0..., 0 ..< 2], second.1], axis: 2)
        let released = try run([:])
        XCTAssertEqual(released.chunks, 1, "only the prompt used the mirror")
        XCTAssertEqual(released.bytes, 0)
        assertBits(released.views, expectedKeys, expectedValues, "released")
        let kept = try run([Qwen4ExpPrefillMirror.releaseEnvFlag: "0"])
        XCTAssertEqual(kept.chunks, 3, "reused, then rebuilt after the rollback")
        XCTAssertEqual(kept.gathers, 1, "the rebuild's whole-history gather")
        XCTAssertGreaterThan(kept.bytes, 0)
        assertBits(kept.views, expectedKeys, expectedValues, "kept")
    }

    /// A row that already holds history when its prompt continues (as a row
    /// restored from a checkpoint does: pages hold the history, written here
    /// by decode-width windows) seeds its mirror with one gather of that
    /// history, reads the history's bits through it, and releases it at its
    /// first decode step.
    func testARowWithHistorySeedsItsMirrorAndReleasesItAtItsFirstDecodeStep() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let (backend, rows, caches) = try pagedCaches(model)
        try bind(caches, rows[0])
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows[0])
        }
        let cache = caches[0]
        let history = randomKV(12, 31)
        let prompt = randomKV(20, 33)
        let decode = randomKV(1, 35)
        for t in 0 ..< 12 {
            Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: [:])
            _ = cache.updateKVAndAdvanceOffsets(
                keys: history.0[0..., 0..., t ..< t + 1], values: history.1[0..., 0..., t ..< t + 1]
            )
        }
        XCTAssertEqual(cache.prefillMirrorBytes, 0)
        Qwen4ExpPrefillMirror.release(cache, rows: 20, environment: [:])
        Qwen4ExpPrefillMirror.arm(cache, keys: prompt.0, environment: [:])
        let views = cache.updateKVAndAdvanceOffsets(keys: prompt.0, values: prompt.1)
        XCTAssertEqual(cache.prefillMirrorChunks, 1)
        XCTAssertEqual(cache.prefillHistoryGathers, 1, "one gather seeds the history")
        XCTAssertGreaterThan(cache.prefillMirrorBytes, 0, "a prompt chunk keeps its mirror")
        assertBits(
            views, concatenated([history.0, prompt.0], axis: 2),
            concatenated([history.1, prompt.1], axis: 2), "seeded mirror")
        Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: [:])
        _ = cache.updateKVAndAdvanceOffsets(keys: decode.0, values: decode.1)
        XCTAssertEqual(cache.prefillMirrorBytes, 0)
        XCTAssertFalse(cache.prefillMirrorAllowed)
    }

    /// One row prefilling in chunks while another row decodes between them,
    /// as concurrent requests do on one cache bank, then both rows decode
    /// in one window. A decode window releases only its own rows' mirrors:
    /// the release adds no gather and changes no bit, every prompt chunk
    /// still writes through a mirror, and the prefilled row's mirror ends at
    /// its own first decode step. Since main's prompt-mirror fix (5c306030)
    /// the paged cache's own one-token write also drops these uncharged
    /// mirrors (every uncharged one, the bound rows' charged ones), with or
    /// without the release, so both runs reseed alike and end without one.
    /// (Rebinding the bank to the decoding row alone drops the prefilling
    /// row's mirror on its own, before and after this change: `setRows`
    /// keeps only bound rows' mirrors, so the next chunk seeds it again.)
    func testADecodingRowReleasesOnlyItsOwnMirror() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let chunks = (0 ..< 3).map { randomKV(20, 41 + 2 * UInt64($0)) }
        let decoded = randomKV(20, 61)
        let steps = (0 ..< 2).map { randomKV(1, 71 + 2 * UInt64($0)) }
        let both = randomKV(2, 81)
        func run(_ environment: [String: String]) throws -> (
            gathers: Int, chunks: Int, views: [[(keys: MLXArray, values: MLXArray)]],
            bytesAfterChunk: [Int], bytesAtEnd: Int
        ) {
            let (backend, rows, caches) = try pagedCaches(model, rows: 2)
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
                backend.release(rows[1])
            }
            let cache = caches[0]
            // The decoding row's prompt; its decode steps interleave below.
            try bind(caches, rows[1])
            Qwen4ExpPrefillMirror.arm(cache, keys: decoded.0, environment: [:])
            _ = cache.updateKVAndAdvanceOffsets(keys: decoded.0, values: decoded.1)
            var views: [[(keys: MLXArray, values: MLXArray)]] = []
            var bytesAfterChunk: [Int] = []
            for (index, chunk) in chunks.enumerated() {
                try bind(caches, rows[0])
                Qwen4ExpPrefillMirror.release(cache, rows: 20, environment: environment)
                Qwen4ExpPrefillMirror.arm(cache, keys: chunk.0, environment: [:])
                views.append(cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1))
                bytesAfterChunk.append(cache.prefillMirrorBytes)
                guard index < steps.count else { continue }
                try bind(caches, rows[1])
                Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: environment)
                _ = cache.updateKVAndAdvanceOffsets(keys: steps[index].0, values: steps[index].1)
            }
            // Both rows decode in one window: the prefilled row's first step.
            for (cache, (p, d)) in zip(caches, zip(rows[0], rows[1])) {
                cache.setRows([try XCTUnwrap(p), try XCTUnwrap(d)])
            }
            Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: environment)
            _ = cache.updateKVAndAdvanceOffsets(
                keys: both.0.reshaped([2, 1, 1, 64]), values: both.1.reshaped([2, 1, 1, 64]))
            return (
                cache.prefillHistoryGathers, cache.prefillMirrorChunks, views, bytesAfterChunk,
                cache.prefillMirrorBytes
            )
        }
        let released = try run([:])
        let kept = try run([Qwen4ExpPrefillMirror.releaseEnvFlag: "0"])
        XCTAssertEqual(released.gathers, kept.gathers, "the release adds no gather")
        XCTAssertEqual(released.chunks, kept.chunks)
        XCTAssertEqual(released.chunks, 1 + 3, "every prompt chunk writes through a mirror")
        XCTAssertTrue(released.bytesAfterChunk.allSatisfy { $0 > 0 })
        XCTAssertEqual(released.bytesAtEnd, 0, "released at the row's own first decode step")
        XCTAssertEqual(kept.bytesAtEnd, 0, "the one-token write drops it without the release too")
        for index in 0 ..< 3 {
            let keys = concatenated(chunks[0 ... index].map(\.0), axis: 2)
            let values = concatenated(chunks[0 ... index].map(\.1), axis: 2)
            assertBits(released.views[index], keys, values, "chunk \(index) released")
            assertBits(kept.views[index], keys, values, "chunk \(index) kept")
        }
    }

    // MARK: - The mirror-less prompt-chunk gather keeps one layer's range (`boundedGatherEnvFlag`)

    /// With the mirror off, a prompt chunk after another gathers the row's
    /// history: bounded, it writes the chunk first and gathers the whole range
    /// once (no concatenation). Both read the same rows, with one gather each.
    func testTheBoundedGatherReadsTheSameRows() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let first = randomKV(20, 91)
        let second = randomKV(20, 93)
        func run(bounded: Bool) throws -> (
            views: [(keys: MLXArray, values: MLXArray)], gathers: Int
        ) {
            let (backend, rows, caches) = try pagedCaches(model)
            try bind(caches, rows[0])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
            }
            let cache = caches[0]
            let off = [Qwen4ExpPrefillMirror.envFlag: "0"]
            Qwen4ExpPrefillMirror.arm(
                cache, keys: first.0, boundedGather: bounded, environment: off)
            _ = cache.updateKVAndAdvanceOffsets(keys: first.0, values: first.1)
            Qwen4ExpPrefillMirror.arm(
                cache, keys: second.0, boundedGather: bounded, environment: off)
            XCTAssertEqual(cache.qwen4BoundedPrefillGather, bounded)
            XCTAssertFalse(cache.prefillMirrorAllowed)
            let views = cache.updateKVAndAdvanceOffsets(keys: second.0, values: second.1)
            return (views, cache.prefillHistoryGathers)
        }
        let bounded = try run(bounded: true)
        let unbounded = try run(bounded: false)
        XCTAssertEqual(bounded.gathers, 1)
        XCTAssertEqual(unbounded.gathers, 1)
        let keys = concatenated([first.0, second.0], axis: 2)
        let values = concatenated([first.1, second.1], axis: 2)
        assertBits(bounded.views, keys, values, "bounded")
        assertBits(unbounded.views, keys, values, "unbounded")
    }

    /// A qwen4_moe model with the mirror off: three prompt chunks and decode
    /// steps have the same hidden-state bits with the bounded gather (and its
    /// layer boundaries) as with today's gather.
    func testTheBoundedGatherKeepsTheModelBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        func run(_ environment: [String: String]) throws -> [MLXArray] {
            try Qwen4ExpKernelSupport.withEnvironment(environment) {
                let model = model(modelType: "qwen4_moe")
                let (backend, rows, caches) = try pagedCaches(model)
                try bind(caches, rows[0])
                defer {
                    Stream.gpu.synchronize()
                    for cache in caches { cache.setRows([]) }
                    backend.release(rows[0])
                }
                let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
                var calls: [[Int32]] = []
                for chunk in 0 ..< 3 {
                    calls.append((0 ..< 20).map { Int32(1 + (chunk * 20 + $0 * 7 + 3) % 61) })
                }
                calls += [[5], [9]]
                var outputs: [MLXArray] = []
                for tokens in calls {
                    let transaction = try recurrent.bind()
                    let hidden = model.model.cbv2ForwardResidual(
                        MLXArray(tokens, [1, tokens.count]), caches: caches,
                        recurrentState: [transaction])
                    let state = try transaction.evaluate()
                    eval([hidden] + state + caches.flatMap { $0.innerState() })
                    try transaction.commit()
                    outputs.append(hidden)
                }
                XCTAssertEqual(caches.reduce(0) { $0 + $1.prefillHistoryGathers }, 2 * 2)
                return outputs
            }
        }
        let off = Qwen4ExpPrefillMirror.envFlag
        let bounded = try run([off: "0"])
        let unbounded = try run([off: "0", Qwen4ExpPrefillMirror.boundedGatherEnvFlag: "0"])
        // The bounded gather's K and V as copies instead of views of its one gather.
        let copied = try run([off: "0", Qwen4ExpPrefillMirror.gatherViewsEnvFlag: "0"])
        // Without the wait after each sparse layer.
        let ahead = try Qwen4ExpPrefillMirror.$shortRangeAheadOverride.withValue(true) {
            try run([off: "0"])
        }
        XCTAssertEqual(bounded.count, unbounded.count)
        XCTAssertEqual(bounded.count, copied.count)
        XCTAssertEqual(bounded.count, ahead.count)
        for (index, (a, b)) in zip(bounded, ahead).enumerated() {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index) ahead")
        }
        for (index, (a, (b, c))) in zip(bounded, zip(unbounded, copied)).enumerated() {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index)")
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(c),
                "call \(index) vs copies")
        }
    }

    /// Short ranges: a forward holds at most two layers it went past, a long
    /// range or a decode window waits as before, and admission declares the
    /// further ranges only with the switch on.
    func testShortRangesGoAheadByTwoLayersAndAreDeclared() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        typealias Mirror = Qwen4ExpPrefillMirror
        XCTAssertFalse(Mirror.shortRangeAhead)
        Mirror.withAhead(rows: 2_048) { XCTAssertNil(Mirror.ahead) }
        let model = model(modelType: "qwen4_moe")
        let before = try XCTUnwrap(model.prefillGatherAllocationSpec)
        XCTAssertEqual(before.tokenPadding, 0)
        try Mirror.$shortRangeAheadOverride.withValue(true) {
            Mirror.withAhead(rows: Mirror.maximumVerifyRows) { XCTAssertNil(Mirror.ahead) }
            Mirror.withAhead(rows: 2_048) {
                let ahead = Mirror.ahead!
                for layer in 1 ... 5 {
                    Mirror.layerBoundary(
                        MLXArray.ones([4]) * layer, rangeBytes: Mirror.shortRangeBytes)
                    XCTAssertEqual(ahead.outputs.count, min(layer, 2))
                }
                Mirror.layerBoundary(MLXArray.ones([4]), rangeBytes: Mirror.shortRangeBytes + 1)
                XCTAssertEqual(ahead.outputs.count, 2)
            }
            let spec = try XCTUnwrap(model.prefillGatherAllocationSpec)
            XCTAssertEqual(spec.bytesPerToken, before.bytesPerToken)
            XCTAssertEqual(spec.tokenPadding * spec.bytesPerToken, 2 * Mirror.shortRangeBytes)
            // Three ranges up to the limit, one above it: both are covered.
            for tokens in [2_049, 16_384, 131_072] {
                let range = tokens * spec.bytesPerToken
                let alive = range <= Mirror.shortRangeBytes ? 3 * range : range
                XCTAssertGreaterThanOrEqual(
                    (tokens + spec.tokenPadding) * spec.bytesPerToken, alive)
            }
        }
    }

    /// The bounded gather of a 16,384-token row in 1,024-token chunks, mirror
    /// off: as views of its one combined gather, a chunk's peak above the level
    /// before it is about one range (K and V, 4 MiB at the last chunk); as the
    /// two copies the integer subscripts take, about two. Both read the rows'
    /// bits. Logs both arms' last-chunk peak.
    func testTheGatherViewsHoldOneRange() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let flag = Qwen4ExpPrefillMirror.gatherViewsEnvFlag
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.gatherViewsApplies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.gatherViewsApplies(modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.gatherViewsApplies(
                modelType: "qwen4_exp", environment: [flag: "1"]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.gatherViewsApplies(
                modelType: "qwen4_moe", environment: [flag: "0"]))
        let model = model()
        let prompt = 16384
        let width = 1024
        let chunks = (0 ..< prompt / width).map { randomKV(width, 501 + 2 * UInt64($0)) }
        let expectedKeys = concatenated(chunks.map(\.0), axis: 2)
        let expectedValues = concatenated(chunks.map(\.1), axis: 2)
        eval(expectedKeys, expectedValues)
        let rangeBytes = 2 * prompt * 64 * 2  // K and V, one head of 64, bfloat16
        func lastPeak(views: Bool) throws -> Int {
            let backend = try PagedKVBackend(
                layerKinds: model.cbv2LayerKinds,
                config: .init(
                    capacityBytes: 64 << 20, maxPrefillChunk: width,
                    nominalMaxSequenceLength: prompt, segmentSizeBytes: 32768,
                    layerDTypes: [.bfloat16, .bfloat16]))
            let rows = try backend.makeSequenceState(
                layerKinds: backend.layerKinds, promptLength: prompt, maxLength: prompt)
            let caches = backend.makeLayerCaches()
            try bind(caches, rows)
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows)
            }
            let cache = caches[0]
            let off = [Qwen4ExpPrefillMirror.envFlag: "0"]
            var peak = 0
            for (index, chunk) in chunks.enumerated() {
                Qwen4ExpPrefillMirror.arm(
                    cache, keys: chunk.0, boundedGather: true, gatherViews: views,
                    environment: off)
                XCTAssertFalse(cache.prefillMirrorAllowed)
                Stream.gpu.synchronize()
                let before = Memory.activeMemory
                Memory.peakMemory = 0
                let kv = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
                eval([kv[0].keys, kv[0].values] + cache.innerState())
                Stream.gpu.synchronize()
                if index == chunks.count - 1 {
                    peak = Memory.peakMemory - before
                    assertBits(kv, expectedKeys, expectedValues, "views \(views)")
                }
            }
            XCTAssertEqual(cache.prefillHistoryGathers, chunks.count - 1)
            return peak
        }
        let viewed = try lastPeak(views: true)
        let copied = try lastPeak(views: false)
        print(
            "Qwen4 bounded gather, last chunk's peak above the level before it (range "
                + "\(rangeBytes) B): views \(viewed) B, copies \(copied) B")
        XCTAssertLessThan(viewed, rangeBytes * 3 / 2, "one range, not two")
    }

    // MARK: - The charged prompt mirror (`Qwen4ExpPrefillMirror.chargedEnvFlag`)

    private final class ReservationLedger: @unchecked Sendable {
        private let lock = NSLock()
        private var outstandingBytes = 0
        private var reservations = 0
        var refuse = false
        var outstanding: Int { lock.withLock { outstandingBytes } }
        var taken: Int { lock.withLock { reservations } }
        func reserve(_ bytes: Int) throws -> CBv2CheckpointReservation? {
            try lock.withLock {
                if refuse { throw CBv2KVError.capacityExhausted(needed: bytes, available: 0) }
                outstandingBytes += bytes
                reservations += 1
            }
            return CBv2CheckpointReservation { [self] in
                lock.withLock { outstandingBytes -= bytes }
            }
        }
    }

    private func chargedCaches(_ model: Qwen4ExpTextModel, prompts: [Int]) throws -> (
        backend: PagedKVBackend, rows: [[CBv2SequenceKV?]], caches: [PagedLayerCache]
    ) {
        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 96,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
        let rows = try prompts.map {
            try backend.makeSequenceState(
                layerKinds: backend.layerKinds, promptLength: $0, maxLength: 96)
        }
        return (backend, rows, backend.makeLayerCaches())
    }

    /// A charged mirror is made once for the row's 60-token prompt (not its
    /// 96-token maximum), reserving exactly its K and V; later chunks take no
    /// reservation, read the chunks' bits, and the first decode window returns
    /// it. Off, the cache takes no reservation.
    func testAChargedMirrorReservesThePromptOnceAndReleasesItAtDecode() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let flag = Qwen4ExpPrefillMirror.chargedEnvFlag
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.chargedApplies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.chargedApplies(modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.chargedApplies(modelType: "qwen4_exp", environment: [flag: "1"]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.chargedApplies(modelType: "qwen4_moe", environment: [flag: "0"]))
        let model = model()
        let chunks = (0 ..< 3).map { randomKV(20, 101 + 2 * UInt64($0)) }
        let ledger = ReservationLedger()
        try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({ try ledger.reserve($0) }) {
            let (backend, rows, caches) = try chargedCaches(model, prompts: [60])
            try bind(caches, rows[0])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
            }
            let cache = caches[0]
            var views: [(keys: MLXArray, values: MLXArray)] = []
            for chunk in chunks {
                Qwen4ExpPrefillMirror.arm(cache, keys: chunk.0, charged: true, environment: [:])
                views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
            }
            XCTAssertEqual(ledger.taken, 1, "one reservation for the prompt")
            XCTAssertEqual(
                ledger.outstanding,
                PagedLayerCache.qwen4MirrorBytes(heads: 1, tokens: 60, dim: 64, dtype: .bfloat16))
            XCTAssertEqual(cache.prefillMirrorBytes, 2 * 60 * 64 * 2, "sized to the prompt")
            XCTAssertEqual(cache.prefillMirrorChunks, 3)
            XCTAssertEqual(cache.prefillHistoryGathers, 0)
            assertBits(
                views, concatenated(chunks.map(\.0), axis: 2),
                concatenated(chunks.map(\.1), axis: 2),
                "charged")
            Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: [:])
            XCTAssertEqual(ledger.outstanding, 0, "the first decode window returns it")
            XCTAssertEqual(cache.prefillMirrorBytes, 0)
        }
        let off = ReservationLedger()
        try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({ try off.reserve($0) }) {
            let (backend, rows, caches) = try chargedCaches(model, prompts: [60])
            try bind(caches, rows[0])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
            }
            Qwen4ExpPrefillMirror.arm(
                caches[0], keys: chunks[0].0, charged: false, environment: [:])
            _ = caches[0].updateKVAndAdvanceOffsets(keys: chunks[0].0, values: chunks[0].1)
            XCTAssertEqual(off.taken, 0, "uncharged: no reservation")
            XCTAssertGreaterThan(caches[0].prefillMirrorBytes, 0)
        }
    }

    /// A refused reservation serves every chunk without a mirror, with the
    /// bounded gather's rows: the same bits.
    func testARefusedReservationServesTheChunksWithTheSameRows() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let chunks = (0 ..< 2).map { randomKV(20, 121 + 2 * UInt64($0)) }
        let ledger = ReservationLedger()
        ledger.refuse = true
        try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({ try ledger.reserve($0) }) {
            let (backend, rows, caches) = try chargedCaches(model, prompts: [60])
            try bind(caches, rows[0])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
            }
            let cache = caches[0]
            var views: [(keys: MLXArray, values: MLXArray)] = []
            for chunk in chunks {
                Qwen4ExpPrefillMirror.arm(
                    cache, keys: chunk.0, boundedGather: true, charged: true, environment: [:])
                views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
            }
            XCTAssertEqual(cache.prefillMirrorRefusals, 2)
            XCTAssertEqual(cache.prefillMirrorBytes, 0)
            XCTAssertEqual(cache.prefillHistoryGathers, 1, "the second chunk gathers")
            assertBits(
                views, concatenated(chunks.map(\.0), axis: 2),
                concatenated(chunks.map(\.1), axis: 2),
                "refused")
        }
    }

    /// A request cancelled mid-prompt: releasing its row returns the charged
    /// mirror's reservation at once, with no later step rebinding the cache.
    func testACancelledPromptReturnsItsReservation() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let chunk = randomKV(20, 141)
        let ledger = ReservationLedger()
        try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({ try ledger.reserve($0) }) {
            let (backend, rows, caches) = try chargedCaches(model, prompts: [60])
            try bind(caches, rows[0])
            Qwen4ExpPrefillMirror.arm(caches[0], keys: chunk.0, charged: true, environment: [:])
            _ = caches[0].updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            XCTAssertGreaterThan(ledger.outstanding, 0, "unbound, the prompt's mirror stays")
            backend.release(rows[0])
            XCTAssertEqual(ledger.outstanding, 0, "released with the row")
            XCTAssertEqual(caches[0].prefillMirrorBytes, 0)
        }
    }

    /// A row prefilling in chunks while another row decodes between them: its
    /// charged mirror stays across the rebinds (one reservation, no reseeding
    /// gather) and goes at its own first decode step; the other row's mirror
    /// goes at its first decode step. The chunks read their bits.
    func testInterleavedDecodeStepsDoNotReReserveOrReseed() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let chunks = (0 ..< 3).map { randomKV(20, 161 + 2 * UInt64($0)) }
        let decoded = randomKV(20, 181)
        let steps = (0 ..< 2).map { randomKV(1, 191 + 2 * UInt64($0)) }
        let both = randomKV(2, 199)
        let ledger = ReservationLedger()
        try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({ try ledger.reserve($0) }) {
            let (backend, rows, caches) = try chargedCaches(model, prompts: [60, 20])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
                backend.release(rows[1])
            }
            let cache = caches[0]
            try bind(caches, rows[1])
            Qwen4ExpPrefillMirror.arm(cache, keys: decoded.0, charged: true, environment: [:])
            _ = cache.updateKVAndAdvanceOffsets(keys: decoded.0, values: decoded.1)
            var views: [(keys: MLXArray, values: MLXArray)] = []
            for (index, chunk) in chunks.enumerated() {
                try bind(caches, rows[0])
                Qwen4ExpPrefillMirror.arm(cache, keys: chunk.0, charged: true, environment: [:])
                views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
                guard index < steps.count else { continue }
                try bind(caches, rows[1])
                Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: [:])
                _ = cache.updateKVAndAdvanceOffsets(keys: steps[index].0, values: steps[index].1)
            }
            XCTAssertEqual(ledger.taken, 2, "one reservation a row")
            XCTAssertEqual(cache.prefillHistoryGathers, 0, "no reseeding gather")
            XCTAssertEqual(cache.prefillMirrorChunks, 1 + 3)
            XCTAssertEqual(
                ledger.outstanding,
                PagedLayerCache.qwen4MirrorBytes(heads: 1, tokens: 60, dim: 64, dtype: .bfloat16),
                "the decoding row's mirror went at its first decode step")
            assertBits(
                views, concatenated(chunks.map(\.0), axis: 2),
                concatenated(chunks.map(\.1), axis: 2),
                "interleaved")
            for (cache, (p, d)) in zip(caches, zip(rows[0], rows[1])) {
                cache.setRows([try XCTUnwrap(p), try XCTUnwrap(d)])
            }
            Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: [:])
            _ = cache.updateKVAndAdvanceOffsets(
                keys: both.0.reshaped([2, 1, 1, 64]), values: both.1.reshaped([2, 1, 1, 64]))
            XCTAssertEqual(ledger.outstanding, 0)
        }
    }

    /// A mixed step: a row prefilling in chunks while another row decodes
    /// DENSELY between them through `updateAndAttend` (Qwen4's below-budget
    /// decode and the A3B multirow bank call it). The prefilling row's charged
    /// mirror stays (one reservation, no reseeding gather); the decoding row's
    /// goes at its first step. With the keep off
    /// (`DARKBLOOM_QWEN4_PREFILL_MIRROR_KEEP=0`) every decode step drops it, so
    /// each later chunk makes a new mirror and seeds it with a history gather.
    /// The chunks read their bits either way.
    func testADenseDecodeStepKeepsAnotherRowsChargedMirror() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        XCTAssertTrue(PagedLayerCache.qwen4MirrorKeepEnabled)
        let model = model()
        let chunks = (0 ..< 3).map { randomKV(20, 211 + 2 * UInt64($0)) }
        let decoded = randomKV(20, 231)
        let steps = (0 ..< 2).map { randomKV(1, 241 + 2 * UInt64($0)) }
        let queries = (0 ..< 2).map {
            MLXRandom.normal([1, 2, 1, 64], key: MLXRandom.key(261 + UInt64($0))).asType(.bfloat16)
        }
        eval(queries)
        func run(keep: Bool) throws -> (
            views: [(keys: MLXArray, values: MLXArray)], gathers: Int, taken: Int, outstanding: Int,
            mirrorBytesAfterSteps: [Int]
        ) {
            let ledger = ReservationLedger()
            return try PagedLayerCache.$qwen4MirrorKeepOverride.withValue(keep) {
                try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({
                    try ledger.reserve($0)
                }) {
                    let (backend, rows, caches) = try chargedCaches(model, prompts: [60, 20])
                    defer {
                        Stream.gpu.synchronize()
                        for cache in caches { cache.setRows([]) }
                        backend.release(rows[0])
                        backend.release(rows[1])
                    }
                    let cache = caches[0]
                    // The decoding row's own prompt (a charged mirror of its own).
                    try bind(caches, rows[1])
                    Qwen4ExpPrefillMirror.arm(
                        cache, keys: decoded.0, charged: true, environment: [:])
                    _ = cache.updateKVAndAdvanceOffsets(keys: decoded.0, values: decoded.1)
                    var views: [(keys: MLXArray, values: MLXArray)] = []
                    var mirrorBytesAfterSteps: [Int] = []
                    for (index, chunk) in chunks.enumerated() {
                        try bind(caches, rows[0])
                        Qwen4ExpPrefillMirror.arm(
                            cache, keys: chunk.0, charged: true, environment: [:])
                        views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
                        eval(views[0].keys, views[0].values)
                        guard index < steps.count else { continue }
                        // The other row's dense decode step.
                        try bind(caches, rows[1])
                        let output = cache.updateAndAttend(
                            queries: queries[index], keys: steps[index].0,
                            values: steps[index].1, scale: 0.125, sinks: nil)
                        eval(output)
                        mirrorBytesAfterSteps.append(cache.prefillMirrorBytes)
                    }
                    return (
                        views, cache.prefillHistoryGathers, ledger.taken, ledger.outstanding,
                        mirrorBytesAfterSteps
                    )
                }
            }
        }
        let kept = try run(keep: true)
        let dropped = try run(keep: false)
        let promptBytes = PagedLayerCache.qwen4MirrorBytes(
            heads: 1, tokens: 60, dim: 64, dtype: .bfloat16)
        XCTAssertEqual(kept.gathers, 0, "kept: no reseeding gather")
        XCTAssertEqual(kept.taken, 2, "one reservation a row")
        XCTAssertEqual(kept.outstanding, promptBytes, "only the prefilling row's mirror remains")
        // After each decode step: only the prefilling row's 60-token mirror
        // (kept), or nothing (dropped); the decoding row's went at its first step.
        XCTAssertEqual(kept.mirrorBytesAfterSteps, [2 * 60 * 64 * 2, 2 * 60 * 64 * 2])
        XCTAssertEqual(dropped.mirrorBytesAfterSteps, [0, 0])
        XCTAssertEqual(dropped.gathers, 2, "dropped: chunk 2 reseeds, final chunk gathers directly")
        XCTAssertEqual(
            dropped.taken, 1 + 2,
            "dropped: chunks 1 and 2 mirror; final chunk without a mirror refuses a throwaway mirror"
        )
        let keys = concatenated(chunks.map(\.0), axis: 2)
        let values = concatenated(chunks.map(\.1), axis: 2)
        assertBits(kept.views, keys, values, "kept")
        assertBits(dropped.views, keys, values, "dropped")
    }

    /// A one-token write (`updateKVAndAdvanceOffsets`, the path the compact
    /// selected-KV write shares) drops its own rows' mirrors only: main's
    /// prompt-mirror fix (5c306030) next to the per-row keep. The prefilling
    /// row's charged mirror stays across the other row's one-token writes (one
    /// reservation, no reseeding gather); with the keep off
    /// (`DARKBLOOM_QWEN4_PREFILL_MIRROR_KEEP=0`) every such write drops it, as
    /// 5c306030's drop of every mirror did, and each later chunk reseeds. The
    /// chunks read their bits either way.
    func testAOneTokenWriteKeepsAnotherRowsChargedMirror() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let chunks = (0 ..< 3).map { randomKV(20, 311 + 2 * UInt64($0)) }
        let decoded = randomKV(20, 331)
        let steps = (0 ..< 2).map { randomKV(1, 341 + 2 * UInt64($0)) }
        func run(keep: Bool) throws -> (
            views: [(keys: MLXArray, values: MLXArray)], gathers: Int, taken: Int, outstanding: Int,
            mirrorBytesAfterSteps: [Int]
        ) {
            let ledger = ReservationLedger()
            return try PagedLayerCache.$qwen4MirrorKeepOverride.withValue(keep) {
                try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({
                    try ledger.reserve($0)
                }) {
                    let (backend, rows, caches) = try chargedCaches(model, prompts: [60, 20])
                    defer {
                        Stream.gpu.synchronize()
                        for cache in caches { cache.setRows([]) }
                        backend.release(rows[0])
                        backend.release(rows[1])
                    }
                    let cache = caches[0]
                    // The decoding row's own prompt (a charged mirror of its own).
                    try bind(caches, rows[1])
                    Qwen4ExpPrefillMirror.arm(
                        cache, keys: decoded.0, charged: true, environment: [:])
                    _ = cache.updateKVAndAdvanceOffsets(keys: decoded.0, values: decoded.1)
                    var views: [(keys: MLXArray, values: MLXArray)] = []
                    var mirrorBytesAfterSteps: [Int] = []
                    for (index, chunk) in chunks.enumerated() {
                        try bind(caches, rows[0])
                        Qwen4ExpPrefillMirror.arm(
                            cache, keys: chunk.0, charged: true, environment: [:])
                        views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
                        eval(views[0].keys, views[0].values)
                        guard index < steps.count else { continue }
                        // The other row's one-token write.
                        try bind(caches, rows[1])
                        let written = cache.updateKVAndAdvanceOffsets(
                            keys: steps[index].0, values: steps[index].1)
                        eval(written[0].keys, written[0].values)
                        mirrorBytesAfterSteps.append(cache.prefillMirrorBytes)
                    }
                    return (
                        views, cache.prefillHistoryGathers, ledger.taken, ledger.outstanding,
                        mirrorBytesAfterSteps
                    )
                }
            }
        }
        let kept = try run(keep: true)
        let dropped = try run(keep: false)
        let promptBytes = PagedLayerCache.qwen4MirrorBytes(
            heads: 1, tokens: 60, dim: 64, dtype: .bfloat16)
        XCTAssertEqual(kept.gathers, 0, "kept: no reseeding gather")
        XCTAssertEqual(kept.taken, 2, "one reservation a row")
        XCTAssertEqual(kept.outstanding, promptBytes, "only the prefilling row's mirror remains")
        // After each one-token write: only the prefilling row's 60-token
        // mirror (kept), or nothing (dropped); the writing row's went at its
        // first write.
        XCTAssertEqual(kept.mirrorBytesAfterSteps, [2 * 60 * 64 * 2, 2 * 60 * 64 * 2])
        XCTAssertEqual(dropped.mirrorBytesAfterSteps, [0, 0])
        XCTAssertEqual(dropped.gathers, 2, "dropped: chunk 2 reseeds, final chunk gathers directly")
        XCTAssertEqual(
            dropped.taken, 1 + 2,
            "dropped: chunks 1 and 2 mirror; final chunk without a mirror refuses a throwaway mirror"
        )
        let keys = concatenated(chunks.map(\.0), axis: 2)
        let values = concatenated(chunks.map(\.1), axis: 2)
        assertBits(kept.views, keys, values, "kept")
        assertBits(dropped.views, keys, values, "dropped")
    }

    /// A prompt aborted mid-prefill while another row decodes densely: its
    /// mirror, kept across that row's decode step, returns its reservation
    /// when the row is released, with the decoding row still bound.
    func testAnAbortedPromptReturnsItsKeptMirror() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let chunk = randomKV(20, 271)
        let decoded = randomKV(20, 273)
        let step = randomKV(1, 275)
        let query = MLXRandom.normal([1, 2, 1, 64], key: MLXRandom.key(277)).asType(.bfloat16)
        let ledger = ReservationLedger()
        try PagedLayerCache.$qwen4MirrorKeepOverride.withValue(true) {
            try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({ try ledger.reserve($0) }
            ) {
                let (backend, rows, caches) = try chargedCaches(model, prompts: [60, 20])
                defer {
                    Stream.gpu.synchronize()
                    for cache in caches { cache.setRows([]) }
                    backend.release(rows[1])
                }
                let cache = caches[0]
                try bind(caches, rows[1])
                Qwen4ExpPrefillMirror.arm(cache, keys: decoded.0, charged: true, environment: [:])
                _ = cache.updateKVAndAdvanceOffsets(keys: decoded.0, values: decoded.1)
                try bind(caches, rows[0])
                Qwen4ExpPrefillMirror.arm(cache, keys: chunk.0, charged: true, environment: [:])
                _ = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
                try bind(caches, rows[1])
                eval(
                    cache.updateAndAttend(
                        queries: query, keys: step.0, values: step.1, scale: 0.125, sinks: nil))
                XCTAssertEqual(
                    ledger.outstanding,
                    PagedLayerCache.qwen4MirrorBytes(
                        heads: 1, tokens: 60, dim: 64, dtype: .bfloat16),
                    "the prefilling row's mirror is kept across the decode step")
                Stream.gpu.synchronize()
                backend.release(rows[0])
                XCTAssertEqual(ledger.outstanding, 0, "released with its row")
                XCTAssertEqual(cache.prefillMirrorBytes, 0)
            }
        }
    }
}

// MARK: - A charged mirror needs a bound admission

extension Qwen4PrefillMirrorTests {
    /// `DARKBLOOM_QWEN4_PREFILL_MIRROR_NEEDS_ADMISSION`: on a pool with no
    /// admission bound, a charged mirror is refused and every chunk takes the
    /// bounded gather with the same rows, holding no mirror; off, the mirror
    /// is made with no reservation (uncharged, and past the arming rule).
    func testAChargedMirrorWithoutAnAdmissionTakesTheBoundedGather() throws {
        let flag = Qwen4ExpPrefillMirror.requiresAdmissionEnvFlag
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.requiresAdmissionApplies(modelType: "qwen4_moe", environment: [:])
        )
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.requiresAdmissionApplies(
                modelType: "qwen4_moe_text", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.requiresAdmissionApplies(
                modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.requiresAdmissionApplies(
                modelType: "qwen4_exp", environment: [flag: "1"]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.requiresAdmissionApplies(
                modelType: "qwen4_moe", environment: [flag: "0"]))
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        XCTAssertNil(PagedLayerCache.qwen4MirrorReservationOverride, "the pool's own path")
        let attentions = { (model: Qwen4ExpTextModel) in
            model.modules().compactMap { $0 as? Qwen4ExpAttention }
        }
        XCTAssertTrue(
            attentions(model(modelType: "qwen4_moe_text")).allSatisfy(
                \.prefillMirrorRequiresAdmission))
        XCTAssertTrue(attentions(model()).allSatisfy { !$0.prefillMirrorRequiresAdmission })
        let flashNext = model()
        let chunks = (0 ..< 2).map { randomKV(20, 191 + 2 * UInt64($0)) }
        for requires in [true, false] {
            let (backend, rows, caches) = try chargedCaches(flashNext, prompts: [60])
            XCTAssertNil(backend.pool.memoryAdmission)
            try bind(caches, rows[0])
            defer {
                Stream.gpu.synchronize()
                for cache in caches { cache.setRows([]) }
                backend.release(rows[0])
            }
            let cache = caches[0]
            var views: [(keys: MLXArray, values: MLXArray)] = []
            for chunk in chunks {
                Qwen4ExpPrefillMirror.arm(
                    cache, keys: chunk.0, boundedGather: true, charged: true,
                    requiresAdmission: requires,
                    environment: [:])
                views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
            }
            if requires {
                XCTAssertEqual(cache.prefillMirrorReservations, 0)
                XCTAssertEqual(cache.prefillMirrorRefusals, 2, "refused at every chunk")
                XCTAssertEqual(cache.prefillMirrorBytes, 0)
                XCTAssertEqual(cache.prefillHistoryGathers, 1, "the second chunk gathers")
            } else {
                XCTAssertEqual(cache.prefillMirrorReservations, 1)
                XCTAssertEqual(cache.prefillMirrorRefusals, 0)
                XCTAssertGreaterThan(cache.prefillMirrorBytes, 0, "made with no reservation")
            }
            assertBits(
                views, concatenated(chunks.map(\.0), axis: 2),
                concatenated(chunks.map(\.1), axis: 2),
                "no admission, requires \(requires)")
        }
    }
}

// MARK: - Guard: the charged mirror is paid for through admission

/// Since `DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`, A3B's budget line alone no longer
/// covers a mirrored prompt: measured on the b1 + b3 build, held memory came
/// 1.8 GiB above the line at a 72 GiB cap, 8.0 GiB above it at 1M tokens and
/// 0.65 GiB above it for one 128K prompt, all with the mirror in use. The
/// mirror's own reservation (2,048 B a token for each QSA layer) is what covers
/// those bytes. `DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED` restores the
/// partitioned backlog when a switch stops the charge. These tests pin the
/// charge itself with a real `AdmissionV2` and no reservation override, so a
/// change that stops charging while the switches still say "charged" fails here.
extension Qwen4PrefillMirrorTests {
    /// A3B charges its mirror by default; Flash-Next does not unless switched on.
    func testA3BChargesItsMirrorByDefault() throws {
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.chargedApplies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.chargedApplies(modelType: "qwen4_moe_text", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.chargedApplies(modelType: "qwen4_exp_text", environment: [:]))
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let attentions = { (model: Qwen4ExpTextModel) in
            model.modules().compactMap { $0 as? Qwen4ExpAttention }
        }
        let a3b = attentions(model(modelType: "qwen4_moe_text"))
        XCTAssertFalse(a3b.isEmpty)
        XCTAssertTrue(
            a3b.allSatisfy(\.chargedPrefillMirror), "every A3B QSA layer charges its mirror")
        XCTAssertTrue(
            attentions(model(modelType: "qwen4_exp_text")).allSatisfy { !$0.chargedPrefillMirror })
    }

    /// With the pool's own `AdmissionV2` and no override, a charged mirror
    /// reserves exactly its K and V through `reserveTransient` once for the
    /// prompt, reads the chunks' bits, and the row's first decode window
    /// returns the bytes.
    func testAChargedMirrorIsReservedThroughThePoolsAdmission() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        XCTAssertNil(PagedLayerCache.qwen4MirrorReservationOverride, "the real admission path")
        let model = model()
        let chunks = (0 ..< 3).map { randomKV(20, 161 + 2 * UInt64($0)) }
        let (backend, rows, caches) = try chargedCaches(model, prompts: [60])
        let admission = AdmissionV2(
            layerKinds: backend.layerKinds, bytesCapacity: 8 << 20,
            config: .init(watermarkFraction: 0))
        backend.pool.memoryAdmission = admission
        try bind(caches, rows[0])
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows[0])
        }
        let cache = caches[0]
        let mirrorBytes = try XCTUnwrap(
            PagedLayerCache.qwen4MirrorBytes(heads: 1, tokens: 60, dim: 64, dtype: .bfloat16))
        let before = admission.transientBytesReserved
        var views: [(keys: MLXArray, values: MLXArray)] = []
        for chunk in chunks {
            Qwen4ExpPrefillMirror.arm(
                cache, keys: chunk.0, charged: true, requiresAdmission: true, environment: [:])
            views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
        }
        XCTAssertEqual(cache.prefillMirrorReservations, 1)
        XCTAssertEqual(cache.prefillMirrorRefusals, 0)
        XCTAssertEqual(
            admission.transientBytesReserved - before, mirrorBytes,
            "the mirror's K and V are charged through AdmissionV2.reserveTransient")
        XCTAssertGreaterThan(cache.prefillMirrorBytes, 0)
        assertBits(
            views, concatenated(chunks.map(\.0), axis: 2), concatenated(chunks.map(\.1), axis: 2),
            "charged through admission")
        Qwen4ExpPrefillMirror.release(cache, rows: 1, environment: [:])
        XCTAssertEqual(
            admission.transientBytesReserved, before, "the first decode window returns it")
        XCTAssertEqual(cache.prefillMirrorBytes, 0)
    }

    /// Short headroom: an admission that cannot fund the mirror refuses it, and
    /// every chunk takes the bounded gather with the same rows, holding no
    /// mirror and no transient bytes.
    func testAnAdmissionWithoutRoomServesTheChunksWithTheBoundedGather() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        XCTAssertNil(PagedLayerCache.qwen4MirrorReservationOverride, "the real admission path")
        let model = model()
        let chunks = (0 ..< 2).map { randomKV(20, 181 + 2 * UInt64($0)) }
        let (backend, rows, caches) = try chargedCaches(model, prompts: [60])
        let admission = AdmissionV2(
            layerKinds: backend.layerKinds, bytesCapacity: 1024,
            config: .init(watermarkFraction: 0))
        backend.pool.memoryAdmission = admission
        try bind(caches, rows[0])
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows[0])
        }
        let cache = caches[0]
        XCTAssertLessThan(
            1024,
            try XCTUnwrap(
                PagedLayerCache.qwen4MirrorBytes(heads: 1, tokens: 60, dim: 64, dtype: .bfloat16)))
        var views: [(keys: MLXArray, values: MLXArray)] = []
        for chunk in chunks {
            Qwen4ExpPrefillMirror.arm(
                cache, keys: chunk.0, boundedGather: true, charged: true, requiresAdmission: true,
                environment: [:])
            views = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
        }
        XCTAssertEqual(cache.prefillMirrorReservations, 0)
        XCTAssertEqual(cache.prefillMirrorRefusals, 2)
        XCTAssertEqual(cache.prefillMirrorBytes, 0)
        XCTAssertEqual(admission.transientBytesReserved, 0)
        XCTAssertEqual(cache.prefillHistoryGathers, 1, "the second chunk gathers")
        assertBits(
            views, concatenated(chunks.map(\.0), axis: 2), concatenated(chunks.map(\.1), axis: 2),
            "refused by admission")
    }

    /// H12: keep the same paged prefix and recurrent state but discard the
    /// transient mirror for the warm case, as on a page-only prefix restore.
    func testFinalSuffixRollbackKeepsColdAndWarmGreedyTokens() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let target = model(modelType: "qwen4_moe_text")
        func generate(warm: Bool, skip: String?) throws -> (tokens: [Int], mirrored: Int) {
            try Qwen4ExpKernelSupport.withEnvironment([
                Qwen4ExpPrefillMirror.envFlag: nil,
                "DARKBLOOM_QWEN4_SKIP_FINAL_SUFFIX_MIRROR": skip,
            ]) {
                let (backend, rows, caches) = try chargedCaches(target, prompts: [60])
                backend.pool.memoryAdmission = AdmissionV2(
                    layerKinds: backend.layerKinds, bytesCapacity: 8 << 20,
                    config: .init(watermarkFraction: 0))
                try bind(caches, rows[0])
                defer {
                    Stream.gpu.synchronize()
                    for cache in caches { cache.setRows([]) }
                    backend.release(rows[0])
                }
                let recurrent = try CBv2RecurrentRequestState(spec: target.cbv2RecurrentStateSpec)
                func forward(_ ids: [Int32]) throws -> Int {
                    let tx = try recurrent.bind()
                    let logits = target.cbv2RecurrentPrefill(
                        MLXArray(ids, [1, ids.count]), inputEmbedding: nil, cache: caches,
                        recurrentState: [tx], positionIds: nil, requirement: .lastPositionLogits)
                    let state = try tx.evaluate()
                    eval([logits] + state + caches.flatMap { $0.innerState() })
                    try tx.commit()
                    return argMax(logits, axis: -1).item(Int.self)
                }
                let prompt = (0 ..< 60).map { Int32(1 + ($0 * 7 + 3) % 61) }
                _ = try forward(Array(prompt[0 ..< 20]))
                _ = try forward(Array(prompt[20 ..< 40]))
                XCTAssertTrue(caches.allSatisfy { $0.prefillMirrorBytes > 0 })
                if warm { for cache in caches { cache.dropPrefillMirrorsOfBoundRows() } }
                let before = caches.reduce(0) { $0 + $1.prefillMirrorChunks }
                var tokens = [try forward(Array(prompt[40 ..< 60]))]
                let mirrored = caches.reduce(0) { $0 + $1.prefillMirrorChunks } - before
                for _ in 0 ..< 3 {
                    let next = try forward([Int32(try XCTUnwrap(tokens.last))])
                    tokens.append(next)
                }
                return (tokens, mirrored)
            }
        }
        let cold = try generate(warm: false, skip: "0")
        for warm in [false, true] {
            for skip: String? in [nil, "0", "1"] {
                let run = try generate(warm: warm, skip: skip)
                XCTAssertEqual(run.tokens, cold.tokens)
                XCTAssertEqual(run.mirrored, warm && skip != "0" ? 0 : 2)
            }
        }
    }

    /// A single/final warm-hit suffix chunk (`row.absoluteOffset > 0` and
    /// `row.absoluteOffset + L >= row.admittedPromptLength`) without an
    /// existing mirror must refuse mirror arming (even when another concurrent
    /// row holds a kept mirror on the same cache), while a multi-chunk warm
    /// suffix or a multi-chunk cold prompt whose mirror was already created
    /// continues to admit it.
    func testFinalWarmSuffixWithoutMirrorRefusesArming() throws {
        let model = model()
        let (backend, rows, caches) = try chargedCaches(model, prompts: [60, 80, 96])
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            for row in rows { backend.release(row) }
        }
        let cache = caches[0]
        let prefix60 = randomKV(60, 405)
        let kv20 = randomKV(20, 411)

        // Row 1: restored warm prefix at offset 60, final 20-token suffix completes prompt 80.
        try bind(caches, rows[1])
        let warmFinal = try XCTUnwrap(rows[1][0] as? PagedSequenceKV)
        warmFinal.write(keys: prefix60.0.squeezed(axis: 0), values: prefix60.1.squeezed(axis: 0))
        eval(cache.innerState())
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.admits(
                cache, keys: kv20.0, charged: true, environment: [:],
                physicalMemory: 64 << 30))
        XCTAssertFalse(
            Qwen4ExpPrefillMirror.admits(
                cache, keys: kv20.0, charged: false, environment: [:],
                physicalMemory: 64 << 30))

        XCTAssertTrue(
            Qwen4ExpPrefillMirror.admits(
                cache, keys: kv20.0, charged: true,
                environment: ["DARKBLOOM_QWEN4_SKIP_FINAL_SUFFIX_MIRROR": "0"],
                physicalMemory: 64 << 30))

        // Row 2: restored warm prefix at offset 60, non-final 20-token chunk (80 < 96) admits.
        try bind(caches, rows[2])
        let warmMulti = try XCTUnwrap(rows[2][0] as? PagedSequenceKV)
        warmMulti.write(keys: prefix60.0.squeezed(axis: 0), values: prefix60.1.squeezed(axis: 0))
        eval(cache.innerState())
        XCTAssertTrue(
            Qwen4ExpPrefillMirror.admits(
                cache, keys: kv20.0, charged: true, environment: [:],
                physicalMemory: 64 << 30))

        // Row 0: multi-chunk cold prompt (60 = 20 + 20 + 20) builds a mirror on
        // chunk 0; while Row 0's mirror is live (`prefillMirrorBytes > 0`),
        // Row 1's final warm suffix STILL refuses arming, whereas Row 0's own
        // final chunk reuses its live mirror.
        let ledger = ReservationLedger()
        try PagedLayerCache.$qwen4MirrorReservationOverride.withValue({ try ledger.reserve($0) }) {
            let coldChunks = (0 ..< 3).map { randomKV(20, 421 + 2 * UInt64($0)) }
            try bind(caches, rows[0])
            Qwen4ExpPrefillMirror.arm(cache, keys: coldChunks[0].0, charged: true, environment: [:])
            XCTAssertTrue(cache.prefillMirrorAllowed)
            _ = cache.updateKVAndAdvanceOffsets(keys: coldChunks[0].0, values: coldChunks[0].1)
            XCTAssertGreaterThan(cache.prefillMirrorBytes, 0)

            try bind(caches, rows[1])
            XCTAssertFalse(
                Qwen4ExpPrefillMirror.admits(
                    cache, keys: kv20.0, charged: true, environment: [:],
                    physicalMemory: 64 << 30),
                "another row's mirror must not arm a final warm suffix")

            try bind(caches, rows[0])
            for chunk in coldChunks.dropFirst() {
                Qwen4ExpPrefillMirror.arm(cache, keys: chunk.0, charged: true, environment: [:])
                XCTAssertTrue(cache.prefillMirrorAllowed)
                _ = cache.updateKVAndAdvanceOffsets(keys: chunk.0, values: chunk.1)
            }
            XCTAssertEqual(cache.prefillMirrorChunks, 3)
            XCTAssertEqual(cache.prefillHistoryGathers, 0)
            let cold = try XCTUnwrap(rows[0][0] as? PagedSequenceKV)
            cold.rollback(20)
            cold.write(keys: kv20.0.squeezed(axis: 0), values: kv20.1.squeezed(axis: 0))
            XCTAssertFalse(cache.hasLivePrefillMirror(for: cold), "same frontier, stale generation")
            for charged in [false, true] {
                XCTAssertFalse(
                    Qwen4ExpPrefillMirror.admits(
                        cache, keys: kv20.0, charged: charged, environment: [:],
                        physicalMemory: 64 << 30))
            }
        }
    }

    /// Short warm-hit suffixes (`L` in `7...64` at `offset >= 16_384` with
    /// `L * 2051 < offset + L`) tile `Qwen4ExpCompactQSA.attend` in `<= 6`-token
    /// micro-batches, staying bit-exact with full-history native sparse GQA
    /// while avoiding any full-history paged gather or mirror allocation.
    func testTiledCompactQSAEligibility() throws {
        XCTAssertEqual(Qwen4ExpCompactQSA.tiledSuffixMaxQueryTokens, 64)
        XCTAssertEqual(Qwen4ExpCompactQSA.tiledSuffixMinOffset, 16_384)
        XCTAssertFalse(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_383, width: 7))
        XCTAssertFalse(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_384, width: 6))
        XCTAssertTrue(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_384, width: 7))
        XCTAssertFalse(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 16_384, width: 8))
        XCTAssertTrue(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 32_768, width: 15))
        XCTAssertTrue(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 65_536, width: 31))
        XCTAssertFalse(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 65_536, width: 32))
        XCTAssertTrue(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 70_000, width: 32))
        XCTAssertTrue(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 200_000, width: 64))
        XCTAssertFalse(Qwen4ExpCompactQSA.tiledSuffixEligible(offset: 200_000, width: 65))

    }

    func testTiledCompactQSABits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")

        let kind = CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)
        let cases: [(offset: Int, width: Int)] = [(16_400, 7), (32_800, 13), (66_000, 32)]
        for (caseIndex, item) in cases.enumerated() {
            let total = item.offset + item.width
            let maxLength = total + 16
            let backend = try PagedKVBackend(
                layerKinds: [kind],
                config: .init(
                    capacityBytes: 256 << 20, maxPrefillChunk: 4096,
                    nominalMaxSequenceLength: maxLength,
                    segmentSizeBytes: 8 << 20, layerDTypes: [.bfloat16]))
            let seed = UInt64(8100 + caseIndex * 100)
            let prefixK = MLXRandom.normal(
                [1, 2, item.offset, 256], key: MLXRandom.key(seed)
            ).asType(.bfloat16)
            let prefixV = MLXRandom.normal(
                [1, 2, item.offset, 256], key: MLXRandom.key(seed + 1)
            ).asType(.bfloat16)
            let suffixQ = MLXRandom.normal(
                [1, 16, item.width, 256], key: MLXRandom.key(seed + 2)
            ).asType(.bfloat16)
            let suffixK = MLXRandom.normal(
                [1, 2, item.width, 256], key: MLXRandom.key(seed + 3)
            ).asType(.bfloat16)
            let suffixV = MLXRandom.normal(
                [1, 2, item.width, 256], key: MLXRandom.key(seed + 4)
            ).asType(.bfloat16)
            let indexQueries = MLXRandom.normal(
                [1, item.width, 4, 128], key: MLXRandom.key(seed + 5)
            ).asType(.bfloat16)
            let pooled = MLXRandom.normal(
                [1, total / 4, 128], key: MLXRandom.key(seed + 6)
            ).asType(.bfloat16)
            eval(prefixK, prefixV, suffixQ, suffixK, suffixV, indexQueries, pooled)

            let fullK = concatenated([prefixK, suffixK], axis: 2)
            let fullV = concatenated([prefixV, suffixV], axis: 2)
            var tiledOutputs: [Bool: [UInt32]] = [:]
            for selectorV2 in [false, true] {
                let rows = try backend.makeSequenceState(
                    layerKinds: backend.layerKinds, promptLength: total, maxLength: maxLength)
                let cache = try XCTUnwrap(backend.makeLayerCaches().first)
                cache.setRetainsChunkForBorrowers(false)
                cache.setRows([try XCTUnwrap(rows[0])])
                defer {
                    Stream.gpu.synchronize()
                    cache.setRows([])
                    backend.release(rows)
                }

                // Seed paged prefix KV and pre-pooled indexer bank (warm hit).
                let row = try XCTUnwrap(cache.rows.first as? PagedSequenceKV)
                row.write(keys: prefixK.squeezed(axis: 0), values: prefixV.squeezed(axis: 0))
                cache.setRows([row])
                eval(cache.innerState())
                cache.qwen4PooledIndexKeys = pooled
                cache.qwen4PooledIndexBlocks = total / 4
                let gathersBefore = cache.prefillHistoryGathers

                let tiled = try XCTUnwrap(
                    Qwen4ExpCompactQSA.attendTiledSuffix(
                        queries: suffixQ, keys: suffixK, values: suffixV,
                        indexQueries: indexQueries,
                        cache: cache, offset: item.offset, indexerHeadDim: 128,
                        indexKeyNorm: { $0 }, applyIndexRope: { states, _ in states },
                        decodeSelector: true, selectorV2: selectorV2, modelType: "",
                        fusedGather: true,
                        decodeCore: true, decodeQK: true,
                        incrementalDecode: false, environment: [:]))
                eval([tiled] + cache.innerState())
                XCTAssertEqual(row.absoluteOffset, total)
                XCTAssertEqual(
                    cache.prefillHistoryGathers, gathersBefore, "zero full-history gather")
                XCTAssertEqual(cache.prefillMirrorBytes, 0, "zero mirror allocation")

                let selected = Qwen4ExpGatheredQSA.verifySelectedBlocks(
                    indexQueries: indexQueries, pooledIndexKeys: pooled, keyTokens: total,
                    indexerHeadDim: 128, maxBlocks: total / 4, blockBudget: 512, ratio: 4,
                    decodeSelector: true, selectorV2: selectorV2)
                let reference = try XCTUnwrap(
                    Qwen4ExpNativeSparseGQA.attend(
                        queries: suffixQ, keys: fullK, values: fullV,
                        selectedBlocks: selected, qOffset: item.offset, outputPartitions: 1))
                eval(reference)
                let tiledBits = Qwen4ExpKernelSupport.bitPatterns(tiled)
                tiledOutputs[selectorV2] = tiledBits
                XCTAssertEqual(
                    tiledBits,
                    Qwen4ExpKernelSupport.bitPatterns(reference),
                    "offset=\(item.offset) width=\(item.width) selectorV2=\(selectorV2)")
            }
            XCTAssertEqual(
                tiledOutputs[true], tiledOutputs[false],
                "selectorV2 parity offset=\(item.offset) width=\(item.width)")
            Memory.clearCache()
        }
    }
}

extension Qwen4PrefillMirrorTests {
    func testPrefillSuffixDeclinesCompactVerifyBeforePageWrites() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")

        let kind = CBv2LayerKind(attention: .full, headDim: 256, kvHeads: 2, queryHeads: 16)
        let cases: [(offset: Int, width: Int)] = [(16_400, 7), (32_800, 13), (66_000, 32)]
        for (caseIndex, item) in cases.enumerated() {
            let total = item.offset + item.width
            let maxLength = total + 16
            let backend = try PagedKVBackend(
                layerKinds: [kind],
                config: .init(
                    capacityBytes: 256 << 20, maxPrefillChunk: 4096,
                    nominalMaxSequenceLength: maxLength,
                    segmentSizeBytes: 8 << 20, layerDTypes: [.bfloat16]))
            let seed = UInt64(8100 + caseIndex * 100)
            let prefixK = MLXRandom.normal(
                [1, 2, item.offset, 256], key: MLXRandom.key(seed)
            ).asType(.bfloat16)
            let prefixV = MLXRandom.normal(
                [1, 2, item.offset, 256], key: MLXRandom.key(seed + 1)
            ).asType(.bfloat16)
            let suffixQ = MLXRandom.normal(
                [1, 16, item.width, 256], key: MLXRandom.key(seed + 2)
            ).asType(.bfloat16)
            let suffixK = MLXRandom.normal(
                [1, 2, item.width, 256], key: MLXRandom.key(seed + 3)
            ).asType(.bfloat16)
            let suffixV = MLXRandom.normal(
                [1, 2, item.width, 256], key: MLXRandom.key(seed + 4)
            ).asType(.bfloat16)
            let indexQueries = MLXRandom.normal(
                [1, item.width, 4, 128], key: MLXRandom.key(seed + 5)
            ).asType(.bfloat16)
            let pooled = MLXRandom.normal(
                [1, total / 4, 128], key: MLXRandom.key(seed + 6)
            ).asType(.bfloat16)
            eval(prefixK, prefixV, suffixQ, suffixK, suffixV, indexQueries, pooled)

            for selectorV2 in [false, true] {
                let rows = try backend.makeSequenceState(
                    layerKinds: backend.layerKinds, promptLength: total, maxLength: maxLength)
                let cache = try XCTUnwrap(backend.makeLayerCaches().first)
                cache.setRetainsChunkForBorrowers(false)
                cache.setRows([try XCTUnwrap(rows[0])])
                defer {
                    Stream.gpu.synchronize()
                    cache.setRows([])
                    backend.release(rows)
                }

                // Seed paged prefix KV and pre-pooled indexer bank (warm hit).
                let row = try XCTUnwrap(cache.rows.first as? PagedSequenceKV)
                row.write(keys: prefixK.squeezed(axis: 0), values: prefixV.squeezed(axis: 0))
                cache.setRows([row])
                eval(cache.innerState())
                cache.qwen4PooledIndexKeys = pooled
                cache.qwen4PooledIndexBlocks = total / 4
                let gathersBefore = cache.prefillHistoryGathers

                XCTAssertNil(
                    Qwen4ExpCompactQSA.attend(
                        queries: suffixQ, keys: suffixK, values: suffixV,
                        indexQueries: indexQueries,
                        cache: cache, offset: item.offset, indexerHeadDim: 128,
                        indexKeyNorm: { $0 }, applyIndexRope: { states, _ in states },
                        decodeSelector: true, selectorV2: selectorV2, fusedGather: true,
                        decodeCore: true, decodeQK: true,
                        incrementalDecode: false, environment: [:]))
                XCTAssertEqual(row.absoluteOffset, item.offset)
                XCTAssertEqual(cache.prefillHistoryGathers, gathersBefore)
            }
        }
    }
}
