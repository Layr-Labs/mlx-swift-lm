import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// GPU validation for Inkling 2 PR 5 (`CBv2PrewarmAll` parameterized prewarm
/// hooks for `featuresOneCopy`, DSpark shortlist SLC-touch, sibling/earlyContext
/// `fusedSpecPreambleAndContextKV`, and `cbv2MTPJoinSeedDraftKernel`).
@Suite(.serialized, .tags(.kernel))
struct Inkling2PrewarmPR5Tests {
    private static func makeTinyTargetAndDrafter(seed: UInt64 = 91) throws -> (
        Inkling2Model, Inkling2DSparkDrafter
    ) {
        let visits = [5, 23, 41, 48]
        let localLayers = [
            0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
        ]
        let config: [String: Any] = [
            "model_type": "inkling2_loop",
            "text_config": [
                "hidden_size": 128,
                "num_hidden_layers": 24,
                "vocab_size": 256,
                "unpadded_vocab_size": 256,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "d_rel": 4,
                "rel_extent": 24,
                "log_scaling_n_floor": 8,
                "log_scaling_alpha": 0.5,
                "qk_l2_clip_threshold": 8.0,
                "rel_l2_clip_threshold": 2.0,
                "local_layer_ids": localLayers,
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 16,
                "n_layers_per_attn_res_block": 6,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "intermediate_size": 32,
                "loop_config": [
                    "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 8,
                ],
            ] as [String: Any],
            "mtp_config": [
                "hidden_size": 128,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "intermediate_size": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1_000_000.0,
                "local_layer_ids": [0, 2],
                "sliding_window_size": 16,
                "block_size": 8,
                "markov_rank": 16,
                "markov_head_type": "rnn_hidden",
                "target_layer_ids": visits,
            ] as [String: Any],
        ]
        let target = Inkling2Model(
            try SyntheticModel.configuration(Inkling2Configuration.self, config))
        SyntheticModel.randomize(target, seed: seed)
        _ = target.update(
            parameters: ModuleParameters.unflattened(
                target.parameters().flattened().map {
                    (
                        $0.0,
                        $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                            ? $0.1.asType(.bfloat16) : $0.1
                    )
                }))
        eval(target)

        let dsparkConfig = Inkling2DSparkConfiguration(
            hiddenSize: 128,
            numHiddenLayers: 3,
            numAttentionHeads: 2,
            numKeyValueHeads: 1,
            headDim: 64,
            intermediateSize: 64,
            localLayerIds: [0, 2],
            slidingWindowSize: 16,
            blockSize: 8,
            markovRank: 16,
            targetLayerIds: visits,
            vocabularySize: 256,
            paddedVocabularySize: 256,
            finalLogitSoftcapping: 30,
            targetLayerVisits: 48)
        try dsparkConfig.validate()
        let dsparkModel = Inkling2DSparkModel(dsparkConfig)
        SyntheticModel.randomize(dsparkModel, seed: seed + 1)
        _ = dsparkModel.update(
            parameters: ModuleParameters.unflattened(
                dsparkModel.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(dsparkModel)
        dsparkModel.prepareDerivedWeights()

        let drafter = Inkling2DSparkDrafter(
            model: dsparkModel,
            target: target,
            requiredVerificationMode: Inkling2DSparkDrafter.servingVerificationMode,
            commitsAcceptedPrefixPerRow: true)
        dsparkModel.prepareShortlistTouch(head: drafter.head)
        return (target, drafter)
    }

    private static func runSpeculativeDecode(
        target: Inkling2Model,
        drafter: Inkling2DSparkDrafter,
        prompt: [Int],
        maxTokens: Int
    ) async throws -> [Int] {
        let kinds = target.cbv2LayerKinds
        let paged = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 128 << 20,
                dtype: .bfloat16,
                maxPrefillChunk: 32,
                nominalMaxSequenceLength: 256,
                segmentSizeBytes: 1 << 20,
                layerDTypes: Array(repeating: .bfloat16, count: kinds.count)))
        let storage = paged.makeLayerCaches()
        let caches = target.newCacheV2 { index, _ in storage[index] }
        let engine = EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: paged,
            cacheProvider: CBv2LayerCacheBank(caches: caches),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1,
                maxBatchedTokensPerStep: 128,
                prefillChunkSize: 32,
                maxWaiting: 4,
                enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: drafter,
            mtpConfig: Inkling2DSparkDrafter.defaultMTPConfig(adaptive: false))
        let stream = try engine.submit(
            CBv2Request(
                id: .init(1),
                promptTokens: prompt,
                sampling: .init(temperature: 0, seed: 0),
                maxTokens: maxTokens,
                prefixCacheEnabled: false))
        var tokens: [Int] = []
        for await event in stream {
            if case .delta(_, let ts, _) = event {
                tokens.append(contentsOf: ts)
            }
        }
        await engine.shutdown()
        return tokens
    }

    @Test("prewarmMTPSeedDraftJoin and prewarmFeaturesOneCopy execute cleanly and match reference")
    func prewarmKernelsExecuteAndMatchReference() throws {
        CBv2PrewarmAll.$enabledOverride.withValue(true) {
            CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths: [3, 4, 8, 1, 999, 4])
            Inkling2Model.prewarmFeaturesOneCopy(rows: 1, width: 128)
            Inkling2Model.prewarmFeaturesOneCopy(rows: 16, width: 128)
            Inkling2Model.prewarmFeaturesOneCopy(rows: 0, width: 128)
            Inkling2Model.prewarmFeaturesOneCopy(
                rows: CBv2PrewarmAll.maxPromptRowsBucket + 1, width: 128)
        }

        // Verify featuresOneCopy matches concatenated(rows, axis: -1) bit-for-bit after prewarm.
        MLXRandom.seed(123)
        let rows = (0 ..< 4).map { _ in
            MLXRandom.normal([1, 17, 128]).asType(.bfloat16)
        }
        eval(rows)
        let oneCopy = try #require(Inkling2Model.featuresOneCopy(rows))
        let ref = concatenated(rows, axis: -1)
        eval(oneCopy, ref)
        let aBits = oneCopy.view(dtype: .uint16).asArray(UInt16.self)
        let bBits = ref.view(dtype: .uint16).asArray(UInt16.self)
        #expect(aBits == bBits)

        // Disabled override must no-op cleanly.
        CBv2PrewarmAll.$enabledOverride.withValue(false) {
            CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths: [3, 4, 8])
            Inkling2Model.prewarmFeaturesOneCopy(rows: 16, width: 128)
        }
    }

    @Test("Parameterized drafter.prewarm(promptRows:) is compile-only and preserves exact decode")
    func drafterPrewarmIsCompileOnlyAndBitExact() async throws {
        let prompt = SyntheticModel.tokens(count: 21, vocabularySize: 200, seed: 55)

        let baselineTokens: [Int] = try await CBv2PrewarmAll.$enabledOverride.withValue(false) {
            let (target, drafter) = try Self.makeTinyTargetAndDrafter(seed: 91)
            drafter.prewarm(promptRows: [16, 64])
            return try await Self.runSpeculativeDecode(
                target: target, drafter: drafter, prompt: prompt, maxTokens: 20)
        }

        let prewarmedTokens: [Int] = try await CBv2PrewarmAll.$enabledOverride.withValue(true) {
            let (target, drafter) = try Self.makeTinyTargetAndDrafter(seed: 91)
            Memory.clearCache()
            let beforeActive = Memory.activeMemory
            drafter.prewarm(promptRows: [16, 64, 16, -4, 99_999])
            Memory.clearCache()
            let afterActive = Memory.activeMemory
            // Compile-only prewarm must not retain persistent MLX arrays across clearCache().
            #expect(
                afterActive <= beforeActive + (4 << 20),
                "prewarm must remain compile-only (before=\(beforeActive), after=\(afterActive))")
            return try await Self.runSpeculativeDecode(
                target: target, drafter: drafter, prompt: prompt, maxTokens: 20)
        }

        #expect(baselineTokens.count == 20)
        #expect(prewarmedTokens == baselineTokens)
    }
}
