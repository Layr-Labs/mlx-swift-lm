import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Each layer's MLP injection runs inside the next layer's attention mixer
/// call, and the attention injection inside the MLP mixer call. The model's
/// streams must keep their bits: the same forwards with
/// `DARKBLOOM_QWEN4_HC_FUSE_RESIDUAL=0` give the reference.
final class Qwen4HyperConnectionDeferredTests: XCTestCase {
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
        MLXRandom.seed(8901)
        let model = Qwen4ExpTextModel(c)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    private struct State {
        let recurrent: CBv2RecurrentRequestState
        let caches: [CBv2LayerCache]
    }

    private func empty(_ model: Qwen4ExpTextModel) throws -> State {
        let caches = try model.cbv2LayerKinds.enumerated().map { index, kind in
            let row = CBv2FullSequenceKV(promptLength: 64, maxLength: 512, kvHeads: 1, headDim: 64)
            return try CBv2LayerCache(layerIndex: index, kind: kind, rows: [row])
        }
        return try State(
            recurrent: CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec),
            caches: caches)
    }

    /// Prefill, one decode step and one three-token verify window; the
    /// streams of every call.
    private func run(_ model: Qwen4ExpTextModel) throws -> [MLXArray] {
        let state = try empty(model)
        var outputs: [MLXArray] = []
        let calls: [[Int32]] = [
            (0 ..< 21).map { Int32(1 + ($0 * 7 + 3) % 61) }, [5], [9, 17, 33],
        ]
        for tokens in calls {
            let transaction = try state.recurrent.bind()
            let hidden = model.model.cbv2ForwardResidual(
                MLXArray(tokens, [1, tokens.count]), caches: state.caches,
                recurrentState: [transaction])
            let recurrent = try transaction.evaluate()
            eval([hidden] + recurrent + state.caches.flatMap { $0.innerState() })
            try transaction.commit()
            outputs.append(hidden)
        }
        return outputs
    }

    /// The same calls on native paged KV, where early layer submission
    /// enqueues each layer (the production decode schedule).
    private func runPaged(_ model: Qwen4ExpTextModel) throws -> [MLXArray] {
        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 16, nominalMaxSequenceLength: 64,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
        let rows = try backend.makeSequenceState(
            layerKinds: backend.layerKinds, promptLength: 0, maxLength: 48)
        let caches = backend.makeLayerCaches()
        for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows)
        }
        let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
        var outputs: [MLXArray] = []
        let calls: [[Int32]] = [(0 ..< 12).map { Int32(1 + ($0 * 7 + 3) % 61) }, [5], [9, 17, 33]]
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

    func testDeferredInjectionWithLayerSubmissionKeepsEveryStreamBit() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model()
        let submitted = Qwen4ExpLayerSubmissionInvocation.snapshot()
        let fusedBefore = Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot()
        let deferred = try runPaged(model)
        // Decode and verify submit each of the 4 layers.
        XCTAssertEqual(Qwen4ExpLayerSubmissionInvocation.snapshot() - submitted, 2 * 4)
        // All three calls fit the compiled mixer (the 12-token prefill too).
        XCTAssertEqual(Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot() - fusedBefore, 3 * 7)
        let separate = try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpHyperConnectionCompile.residualFusionEnvFlag: "0"
        ]) { try runPaged(model) }
        for (index, (a, b)) in zip(deferred, separate).enumerated() {
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index)")
        }
    }

    func testDeferredInjectionKeepsEveryStreamBit() throws {
        let model = model()
        let fusedBefore = Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot()
        let deferred = try run(model)
        let fusedCalls = Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot() - fusedBefore
        // Decode and verify (the prefill is wider than the compiled mixer):
        // 4 attention-to-MLP plus 3 MLP-to-attention injections per call.
        XCTAssertEqual(fusedCalls, 2 * 7)
        let separate = try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpHyperConnectionCompile.residualFusionEnvFlag: "0"
        ]) {
            let before = Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot()
            let outputs = try run(model)
            XCTAssertEqual(Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot(), before)
            return outputs
        }
        XCTAssertEqual(deferred.count, separate.count)
        for (index, (a, b)) in zip(deferred, separate).enumerated() {
            XCTAssertEqual(a.shape, b.shape)
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(a), Qwen4ExpKernelSupport.bitPatterns(b),
                "call \(index)")
        }
    }
}
