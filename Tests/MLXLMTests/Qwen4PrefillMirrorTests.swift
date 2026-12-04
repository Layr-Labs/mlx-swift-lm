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
