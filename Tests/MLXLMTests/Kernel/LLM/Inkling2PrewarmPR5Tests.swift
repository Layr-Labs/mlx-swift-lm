import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// GPU validation for all 5 Inkling 2 PR 5 compile-only prewarm hooks:
    /// 1. `CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths:)`
    /// 2. `Inkling2Model.prewarmFeaturesOneCopy(rows:width:)`
    /// 3. `Inkling2DSparkModel.prewarmShortlistTouch()` (Q3/VQ shortlist SLC-touch)
    /// 4. `Inkling2DSparkDrafter.prewarmExtendedContextKV(model:)` (`m in [8, 32]`)
    /// 5. `Inkling2DSparkDrafter.prewarmExtendedFusedSpec3(...)` (sibling + `earlyContext` at `k in [2, 3]`)
    @Suite(.serialized)
    struct Inkling2PrewarmPR5Tests {
        private static func makeTinyTargetAndDSparkModel(seed: UInt64 = 91) throws -> (
            Inkling2Model, Inkling2DSparkModel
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
            return (target, dsparkModel)
        }

        private static func makeProductionAttentionDSparkModel(
            hiddenSize: Int,
            numAttentionHeads: Int,
            numKeyValueHeads: Int,
            headDim: Int,
            intermediateSize: Int,
            seed: UInt64
        ) throws -> Inkling2DSparkModel {
            let config = Inkling2DSparkConfiguration(
                hiddenSize: hiddenSize,
                numHiddenLayers: 3,
                numAttentionHeads: numAttentionHeads,
                numKeyValueHeads: numKeyValueHeads,
                headDim: headDim,
                intermediateSize: intermediateSize,
                localLayerIds: [0, 2],
                slidingWindowSize: 64,
                blockSize: 8,
                markovRank: 32,
                targetLayerIds: [5, 23, 41, 48],
                vocabularySize: 512,
                paddedVocabularySize: 512,
                finalLogitSoftcapping: 30,
                targetLayerVisits: 48)
            try config.validate()
            let model = Inkling2DSparkModel(config)
            SyntheticModel.randomize(model, seed: seed)
            _ = model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(model)
            model.prepareDerivedWeights()
            return model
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

        @Test(
            "prewarmMTPSeedDraftJoin and prewarmFeaturesOneCopy execute cleanly and match reference"
        )
        func prewarmKernelsExecuteAndMatchReference() throws {
            CBv2PrewarmAll.$enabledOverride.withValue(true) {
                CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths: [3, 4, 8, 1, 999, 4])
                Inkling2Model.prewarmFeaturesOneCopy(rows: 1, width: 128)
                Inkling2Model.prewarmFeaturesOneCopy(rows: 16, width: 128)
                Inkling2Model.prewarmFeaturesOneCopy(rows: 0, width: 128)
                Inkling2Model.prewarmFeaturesOneCopy(
                    rows: CBv2PrewarmAll.maxPromptRowsBucket + 1, width: 128)
            }

            // Verify cbv2MTPJoinSeedDraftKernel matches concatenated([seed, draft], axis: 1) bit-for-bit.
            for width in [3, 4, 8] {
                let depth = width - 1
                let seed = MLXArray([Int32(42)], [1, 1])
                let draft = MLXArray((0 ..< depth).map { Int32(100 + $0) }, [1, depth])
                let joined = cbv2MTPJoinSeedDraftKernel(
                    [seed, draft],
                    grid: (width, 1, 1),
                    threadGroup: (min(width, 32), 1, 1),
                    outputShapes: [[1, width]],
                    outputDTypes: [.int32])[0]
                let ref = concatenated([seed, draft], axis: 1)
                eval(joined, ref)
                #expect(joined.asArray(Int32.self) == ref.asArray(Int32.self))
            }

            // Verify featuresOneCopy matches concatenated(rows, axis: -1) bit-for-bit after prewarm.
            let rows = (0 ..< 4).map { idx in
                MLXRandom.normal([1, 17, 128], key: MLXRandom.key(UInt64(123 + idx))).asType(
                    .bfloat16)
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

        @Test(
            "prewarmShortlistTouch executes Q3 shortlist SLC-touch kernel and honors kill switches")
        func prewarmShortlistTouchExecutesAndHonorsSwitches() async throws {
            let dsparkModel = try Self.makeProductionAttentionDSparkModel(
                hiddenSize: 512,
                numAttentionHeads: 4,
                numKeyValueHeads: 2,
                headDim: 128,
                intermediateSize: 512,
                seed: 201)
            let weight = (MLXRandom.normal([512, 512], key: MLXRandom.key(202)) * 0.08)
                .asType(.bfloat16)
            eval(weight)
            let approxHead = try Inkling2CertifiedHead(weight: weight) { $0 }
            let shortlist = MLXArray((0 ..< 258).map(UInt32.init))
            eval(shortlist)

            // When DSpark VQ is OFF, prepareShortlistTouch and prewarmShortlistTouch must no-op.
            try await Inkling2CertifiedHead.withDsparkVQOverrideForTesting(false) {
                dsparkModel.prepareShortlistTouch(approx: approxHead, list: shortlist)
                #expect(!dsparkModel.hasShortlistTouchWeights)
                CBv2PrewarmAll.$enabledOverride.withValue(true) {
                    #expect(!dsparkModel.prewarmShortlistTouch())
                }
            }

            // When DSpark VQ is ON, prepareShortlistTouch populates Q3 shortlist weights and
            // prewarmShortlistTouch actually launches `shortlistTouchKernel` with zero persistent residency.
            try await Inkling2CertifiedHead.withDsparkVQOverrideForTesting(true) {
                dsparkModel.prepareShortlistTouch(approx: approxHead, list: shortlist)
                #expect(dsparkModel.hasShortlistTouchWeights)

                CBv2PrewarmAll.$enabledOverride.withValue(false) {
                    #expect(!dsparkModel.prewarmShortlistTouch())
                }

                Memory.clearCache()
                let beforeActive = Memory.activeMemory
                CBv2PrewarmAll.$enabledOverride.withValue(true) {
                    #expect(dsparkModel.prewarmShortlistTouch())
                }
                Memory.clearCache()
                let afterActive = Memory.activeMemory
                #expect(
                    afterActive <= beforeActive + (4 << 20),
                    "prewarmShortlistTouch must remain compile-only (before=\(beforeActive), after=\(afterActive))"
                )
                dsparkModel.clearShortlistTouch()
                approxHead.invalidateShortlistCaches()
            }
        }

        @Test(
            "Extended contextKV [8, 32] and fusedSpec3 sibling/earlyContext prewarm execute on GPU")
        func extendedContextKVAndFusedSpec3PrewarmExecute() throws {
            // Production DSpark attention geometry (hidden=2304, headDim=128, kvHeads=8)
            // satisfies canUseFusedContiguousSDPA, canUseFusedSpec3, AND earlyContextProjection.
            let model = try Self.makeProductionAttentionDSparkModel(
                hiddenSize: 2304,
                numAttentionHeads: 16,
                numKeyValueHeads: 8,
                headDim: 128,
                intermediateSize: 512,
                seed: 303)
            #expect(model.canUseFusedContiguousSDPA)
            #expect(model.canUseFusedSpec3)

            let wk = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, 16, 128], dtype: .bfloat16) }
            let wv = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, 16, 128], dtype: .bfloat16) }
            let embedWeight = (MLXRandom.normal([64, 2304], key: MLXRandom.key(304)) * 0.05)
                .asType(.bfloat16)
            let embedNorm = MLXArray.ones([2304], dtype: .bfloat16)
            eval(wk + wv + [embedWeight, embedNorm])
            let embedParams: (weight: MLXArray, normWeight: MLXArray, eps: Float) = (
                embedWeight, embedNorm, 1e-6
            )

            // Disabled override must skip both extended warmups cleanly.
            CBv2PrewarmAll.$enabledOverride.withValue(false) {
                #expect(Inkling2DSparkDrafter.prewarmExtendedContextKV(model: model) == 0)
                for kWarm in [2, 3] {
                    let res = Inkling2DSparkDrafter.prewarmExtendedFusedSpec3(
                        model: model, kWarm: kWarm, embedParams: embedParams,
                        kBufs: wk, vBufs: wv, earlyContextEnabled: true)
                    #expect(!res.siblingWarmed)
                    #expect(res.earlyContextWarmed == 0)
                }
            }

            // Enabled override must execute contextKV at m in [8, 32] (6 layer projections)
            // and fusedSpecPreambleAndContextKV for sibling + earlyContext (nil & sibZero) at k=2,3.
            Memory.clearCache()
            let beforeActive = Memory.activeMemory
            CBv2PrewarmAll.$enabledOverride.withValue(true) {
                let ctxCount = Inkling2DSparkDrafter.prewarmExtendedContextKV(model: model)
                #expect(ctxCount == 2 * model.configuration.numHiddenLayers)

                for kWarm in [2, 3] {
                    let res = Inkling2DSparkDrafter.prewarmExtendedFusedSpec3(
                        model: model, kWarm: kWarm, embedParams: embedParams,
                        kBufs: wk, vBufs: wv, earlyContextEnabled: true)
                    #expect(res.siblingWarmed)
                    #expect(res.earlyContextWarmed == 2)
                }
            }
            Memory.clearCache()
            let afterActive = Memory.activeMemory
            #expect(
                afterActive <= beforeActive + (4 << 20),
                "extended DSpark prewarm must remain compile-only (before=\(beforeActive), after=\(afterActive))"
            )
        }

        @Test(
            "Parameterized drafter.prewarm(promptRows:) is compile-only and preserves exact decode")
        func drafterPrewarmIsCompileOnlyAndBitExact() async throws {
            let prompt = SyntheticModel.tokens(count: 21, vocabularySize: 200, seed: 55)

            let baseline: (tokens: [Int], activeAfter: Int) =
                try await CBv2PrewarmAll.$enabledOverride.withValue(false) {
                    let (target, dsparkModel) = try Self.makeTinyTargetAndDSparkModel(seed: 91)
                    let drafter = Inkling2DSparkDrafter(
                        model: dsparkModel,
                        target: target,
                        requiredVerificationMode: Inkling2DSparkDrafter.servingVerificationMode,
                        commitsAcceptedPrefixPerRow: true)
                    drafter.prewarm(promptRows: [16, 64])
                    Memory.clearCache()
                    let active = Memory.activeMemory
                    let tokens = try await Self.runSpeculativeDecode(
                        target: target, drafter: drafter, prompt: prompt, maxTokens: 20)
                    return (tokens, active)
                }

            let prewarmedTokens: [Int] = try await CBv2PrewarmAll.$enabledOverride.withValue(true) {
                let (target, dsparkModel) = try Self.makeTinyTargetAndDSparkModel(seed: 91)
                // Capture baseline BEFORE Inkling2DSparkDrafter.init and drafter.prewarm(promptRows:).
                Memory.clearCache()
                let beforeInitActive = Memory.activeMemory
                let drafter = Inkling2DSparkDrafter(
                    model: dsparkModel,
                    target: target,
                    requiredVerificationMode: Inkling2DSparkDrafter.servingVerificationMode,
                    commitsAcceptedPrefixPerRow: true)
                drafter.prewarm(promptRows: [16, 64, 16, -4, 99_999])
                Memory.clearCache()
                let afterPrewarmActive = Memory.activeMemory
                // Prewarm must not retain persistent buffers beyond the un-prewarmed drafter footprint.
                #expect(
                    afterPrewarmActive <= max(beforeInitActive, baseline.activeAfter) + (4 << 20),
                    "prewarm must remain compile-only (beforeInit=\(beforeInitActive), baseline=\(baseline.activeAfter), after=\(afterPrewarmActive))"
                )
                return try await Self.runSpeculativeDecode(
                    target: target, drafter: drafter, prompt: prompt, maxTokens: 20)
            }

            #expect(baseline.tokens.count == 20)
            #expect(prewarmedTokens == baseline.tokens)
        }
    }
}
