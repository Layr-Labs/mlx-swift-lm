import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// The served path of `Qwen4ExpGreedyPick`: production wraps the loaded model
/// in `CBv2SteppableLanguageModelAdapter`, and every Qwen4 checkpoint with a
/// vision config loads through the VLM factory as `MLXVLM.Qwen4Exp`. The
/// engine offers certified tokens only when `model as? CBv2CertifiedTokenModel`
/// holds for that adapter, so each wrapper must forward the conformance, and an
/// engine running the wrapped miniature target must fulfill greedy decode
/// steps with the tokens of the same target off the seam.
final class Qwen4ExpGreedyPickServedPathTests: XCTestCase {
    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    /// The miniature GDN + QSA target of `Qwen4NativeCheckpointEngineTests`.
    private func textConfiguration(modelType: String) -> Qwen4ExpTextConfiguration {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = modelType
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
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 1
        c.numExpertsPerTok = 1
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        return c
    }

    /// The served wrapper: `MLXVLM.Qwen4Exp` (no vision tower), BF16, seeded.
    private func servedModel(modelType: String, seed: UInt64) -> MLXVLM.Qwen4Exp {
        var text = Qwen4ExpConfiguration(textConfig: textConfiguration(modelType: modelType))
        text.modelType = modelType
        MLXRandom.seed(seed)
        let model = MLXVLM.Qwen4Exp(Qwen4ExpVLMConfiguration(text: text))
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    /// Every wrapper production can hand the engine forwards the seam, for
    /// `qwen4_moe` only.
    func testServedWrappersForwardTheSeamForQwen4MoEOnly() {
        for (modelType, expected) in [("qwen4_moe", true), ("qwen4_exp", false)] {
            let served = servedModel(modelType: modelType, seed: 11)
            let adapter = CBv2SteppableLanguageModelAdapter(served)
            XCTAssertEqual(served.cbv2SupportsCertifiedTokens, expected, modelType)
            XCTAssertEqual(adapter.cbv2SupportsCertifiedTokens, expected, "adapter \(modelType)")
            XCTAssertEqual(adapter.cbv2CertifiedVocabularySize, 64, modelType)
            let llm = Qwen4ExpModel(
                {
                    var c = Qwen4ExpConfiguration(
                        textConfig: textConfiguration(modelType: modelType))
                    c.modelType = modelType
                    return c
                }())
            XCTAssertEqual(
                CBv2SteppableLanguageModelAdapter(llm).cbv2SupportsCertifiedTokens, expected,
                "LLM factory \(modelType)")
        }
    }

    private func run(_ served: MLXVLM.Qwen4Exp, prompts: [[Int]]) async throws -> (
        tokens: [[Int]], certifiedSteps: Int
    ) {
        let adapter = CBv2SteppableLanguageModelAdapter(served)
        let target = served.languageModel
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 256 << 20, maxPrefillChunk: chunk, nominalMaxSequenceLength: 512,
                segmentSizeBytes: 64 << 10, layerDTypes: observed.layerDTypes))
        let engine = EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: 3),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0))
        var tokens: [[Int]] = []
        for (index, prompt) in prompts.enumerated() {
            let stream = try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(UInt64(index + 1)), promptTokens: prompt,
                    sampling: CBv2SamplingParams(temperature: 0), maxTokens: 12))
            tokens.append(await cbv2SchedCollect(stream).tokens)
        }
        let steps = engine.certifiedTokenSteps
        await engine.shutdown()
        return (tokens, steps)
    }

    /// An engine on the adapter-wrapped VLM target fulfills greedy decode steps
    /// (the offer reaches the text model's hook) with the tokens the same
    /// target gives off the seam.
    func testEngineOnTheServedWrapperFulfillsGreedySteps() async throws {
        let prompts = [
            (0 ..< 20).map { ($0 * 7 + 3) % 60 }, (0 ..< 9).map { ($0 * 11 + 5) % 60 },
        ]
        // The miniature keeps its default model type; the test gate decides.
        let picking = Qwen4ExpGreedyPick.$gateOverride.withValue(true) {
            servedModel(modelType: "qwen4_exp_text", seed: 8_301)
        }
        let plain = Qwen4ExpGreedyPick.$gateOverride.withValue(false) {
            servedModel(modelType: "qwen4_exp_text", seed: 8_301)
        }
        XCTAssertTrue(CBv2SteppableLanguageModelAdapter(picking).cbv2SupportsCertifiedTokens)
        XCTAssertFalse(CBv2SteppableLanguageModelAdapter(plain).cbv2SupportsCertifiedTokens)
        let picked = try await run(picking, prompts: prompts)
        let reference = try await run(plain, prompts: prompts)
        XCTAssertGreaterThan(picked.certifiedSteps, 0, "greedy decode steps took the offer")
        XCTAssertEqual(reference.certifiedSteps, 0)
        XCTAssertEqual(picked.tokens, reference.tokens)
        XCTAssertTrue(picked.tokens.allSatisfy { $0.count == 12 })
    }
}
