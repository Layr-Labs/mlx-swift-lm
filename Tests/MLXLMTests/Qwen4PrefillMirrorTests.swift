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
    private func model() -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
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
}
