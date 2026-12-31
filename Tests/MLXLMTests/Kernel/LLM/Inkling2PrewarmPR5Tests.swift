import Foundation
import MLX
import MLXNN
import Metal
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
        private static func requireMetalDevice() throws {
            _ = try #require(
                MTLCreateSystemDefaultDevice(),
                "Inkling2PrewarmPR5Tests requires a Metal GPU device")
        }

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

        private struct SpeculativeDecodeOutcome {
            let tokens: [Int]
            let finishReason: CBv2FinishReason?
            let mtpMetrics: CBv2MTPMetrics?
        }

        private final class StepCounter: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0

            func increment() {
                lock.lock()
                value += 1
                lock.unlock()
            }

            var count: Int {
                lock.lock()
                defer { lock.unlock() }
                return value
            }
        }

        private static func runSpeculativeDecode(
            target: Inkling2Model,
            drafter: Inkling2DSparkDrafter,
            prompt: [Int],
            prefillChunkSize: Int,
            maxTokens: Int
        ) async throws -> SpeculativeDecodeOutcome {
            let kinds = target.cbv2LayerKinds
            let paged = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 128 << 20,
                    dtype: .bfloat16,
                    maxPrefillChunk: prefillChunkSize,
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
                    maxBatchedTokensPerStep: max(128, prefillChunkSize),
                    prefillChunkSize: prefillChunkSize,
                    maxWaiting: 4,
                    enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: drafter,
                mtpConfig: Inkling2DSparkDrafter.defaultMTPConfig(adaptive: false))
            var tokens: [Int] = []
            var finishReason: CBv2FinishReason?
            do {
                let stream = try engine.submit(
                    CBv2Request(
                        id: .init(1),
                        promptTokens: prompt,
                        sampling: .init(temperature: 0, seed: 0),
                        maxTokens: maxTokens,
                        prefixCacheEnabled: false))
                for await event in stream {
                    switch event {
                    case .delta(_, let ts, _):
                        tokens.append(contentsOf: ts)
                    case .finished(let reason, _):
                        finishReason = reason
                    }
                }
            } catch {
                await engine.shutdown()
                throw error
            }
            let mtpMetrics = engine.mtpMetricsSnapshot()
            await engine.shutdown()
            return SpeculativeDecodeOutcome(
                tokens: tokens, finishReason: finishReason, mtpMetrics: mtpMetrics)
        }

        @Test("Disabled prewarm short-circuits all 5 hooks")
        func disabledRunsZeroGPUWork() throws {
            try Self.requireMetalDevice()
            #expect(!CBv2PrewarmAll.parseEnabled(environment: [CBv2PrewarmAll.shapeWarmupKey: "0"]))

            let dsparkModel = try Inkling2DSparkModel.$dsparkBitsOverride.withValue(4) {
                try Inkling2DSparkModel.$dsparkAttnBitsOverride.withValue(8) {
                    try Self.makeProductionAttentionDSparkModel(
                        hiddenSize: 2304,
                        numAttentionHeads: 16,
                        numKeyValueHeads: 8,
                        headDim: 128,
                        intermediateSize: 512,
                        seed: 101)
                }
            }
            let wk = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, 16, 128], dtype: .bfloat16) }
            let wv = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, 16, 128], dtype: .bfloat16) }
            eval(wk + wv)

            CBv2PrewarmAll.$enabledOverride.withValue(false) {
                Inkling2DSparkModel.$fusedKernelsOverride.withValue(true) {
                    #expect(CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths: [3, 4, 8]) == 0)
                    #expect(!Inkling2Model.prewarmFeaturesOneCopy(rows: 32, width: 128))
                    #expect(!dsparkModel.prewarmShortlistTouch())
                    #expect(Inkling2DSparkDrafter.prewarmExtendedContextKV(model: dsparkModel) == 0)
                    let fused = Inkling2DSparkDrafter.prewarmExtendedFusedSpec3(
                        model: dsparkModel, kWarm: 3, embedParams: nil,
                        kBufs: wk, vBufs: wv, earlyContextEnabled: true)
                    #expect(!fused.siblingWarmed)
                    #expect(fused.earlyContextWarmed == 0)
                }
            }
        }

        @Test(
            "prewarmMTPSeedDraftJoin and prewarmFeaturesOneCopy execute cleanly and match reference"
        )
        func prewarmKernelsExecuteAndMatchReference() throws {
            try Self.requireMetalDevice()

            Inkling2Model.$featuresOneCopyOverride.withValue(true) {
                CBv2PrewarmAll.$enabledOverride.withValue(true) {
                    #expect(
                        CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths: [3, 4, 8, 1, 999, 4]) == 3)
                    #expect(Inkling2Model.prewarmFeaturesOneCopy(rows: 1, width: 128))
                    #expect(Inkling2Model.prewarmFeaturesOneCopy(rows: 16, width: 128))
                    #expect(!Inkling2Model.prewarmFeaturesOneCopy(rows: 0, width: 128))
                    #expect(
                        !Inkling2Model.prewarmFeaturesOneCopy(
                            rows: CBv2PrewarmAll.maxPromptRowsBucket + 1, width: 128))
                }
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

            // Disabled override must no-op cleanly even when featuresOneCopy is enabled.
            Inkling2Model.$featuresOneCopyOverride.withValue(true) {
                CBv2PrewarmAll.$enabledOverride.withValue(false) {
                    #expect(CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths: [3, 4, 8]) == 0)
                    #expect(!Inkling2Model.prewarmFeaturesOneCopy(rows: 16, width: 128))
                }
            }
        }

        @Test(
            "prewarmShortlistTouch executes Q3 shortlist SLC-touch kernel and honors kill switches")
        func prewarmShortlistTouchExecutesAndHonorsSwitches() throws {
            try Self.requireMetalDevice()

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

            defer {
                dsparkModel.clearShortlistTouch()
                approxHead.invalidateShortlistCaches()
            }

            // When DSpark VQ is OFF, prepareShortlistTouch and prewarmShortlistTouch must no-op.
            Inkling2DSparkModel.$slcTouchOverride.withValue(true) {
                Inkling2CertifiedHead.$dsparkVQOverride.withValue(false) {
                    Inkling2CertifiedHead.$dsparkQ4Override.withValue(true) {
                        Inkling2DSparkModel.$dsparkBaseBitsOverride.withValue(4) {
                            dsparkModel.prepareShortlistTouch(approx: approxHead, list: shortlist)
                            #expect(!dsparkModel.hasShortlistTouchWeights)
                            CBv2PrewarmAll.$enabledOverride.withValue(true) {
                                #expect(!dsparkModel.prewarmShortlistTouch())
                            }
                        }
                    }
                }
            }

            // When DSpark VQ + Q4 + SLC touch are opted ON, prepareShortlistTouch populates Q3
            // shortlist weights and prewarmShortlistTouch launches `shortlistTouchKernel` with
            // compile-only residency.
            Inkling2DSparkModel.$slcTouchOverride.withValue(true) {
                Inkling2CertifiedHead.$dsparkVQOverride.withValue(true) {
                    Inkling2CertifiedHead.$dsparkQ4Override.withValue(true) {
                        Inkling2DSparkModel.$dsparkBaseBitsOverride.withValue(4) {
                            dsparkModel.prepareShortlistTouch(approx: approxHead, list: shortlist)
                            #expect(dsparkModel.hasShortlistTouchWeights)

                            CBv2PrewarmAll.$enabledOverride.withValue(false) {
                                #expect(!dsparkModel.prewarmShortlistTouch())
                            }

                            let beforeActive = Memory.activeMemory
                            CBv2PrewarmAll.$enabledOverride.withValue(true) {
                                #expect(dsparkModel.prewarmShortlistTouch())
                            }
                            let afterActive = Memory.activeMemory
                            #expect(
                                afterActive <= beforeActive + (256 << 10),
                                "prewarmShortlistTouch must remain compile-only (before=\(beforeActive), after=\(afterActive))"
                            )
                        }
                    }
                }
            }
        }

        @Test(
            "Extended contextKV [8, 32] and fusedSpec3 sibling/earlyContext prewarm execute on GPU")
        func extendedContextKVAndFusedSpec3PrewarmExecute() throws {
            try Self.requireMetalDevice()

            // Production DSpark attention geometry (hidden=2304, headDim=128, kvHeads=8)
            // with quantized context KV weights satisfies canUseFusedContiguousSDPA,
            // canUseFusedSpec3, AND earlyContextProjection.
            try Inkling2DSparkModel.$fusedKernelsOverride.withValue(true) {
                let model = try Inkling2DSparkModel.$dsparkBitsOverride.withValue(4) {
                    try Inkling2DSparkModel.$dsparkAttnBitsOverride.withValue(8) {
                        try Self.makeProductionAttentionDSparkModel(
                            hiddenSize: 2304,
                            numAttentionHeads: 16,
                            numKeyValueHeads: 8,
                            headDim: 128,
                            intermediateSize: 512,
                            seed: 303)
                    }
                }

                let wk = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, 16, 128], dtype: .bfloat16) }
                let wv = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, 16, 128], dtype: .bfloat16) }
                let embedWeight = (MLXRandom.normal([64, 2304], key: MLXRandom.key(304)) * 0.05)
                    .asType(.bfloat16)
                let embedNorm = MLXArray.ones([2304], dtype: .bfloat16)
                eval(wk + wv + [embedWeight, embedNorm])
                let embedParams: (weight: MLXArray, normWeight: MLXArray, eps: Float) = (
                    embedWeight, embedNorm, 1e-6
                )

                #expect(model.canUseFusedContiguousSDPA)
                #expect(model.canUseFusedSpec3)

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
                let beforeActive = Memory.activeMemory
                CBv2PrewarmAll.$enabledOverride.withValue(true) {
                    let ctxCount = Inkling2DSparkDrafter.prewarmExtendedContextKV(model: model)
                    #expect(ctxCount == 2 * model.configuration.numHiddenLayers)

                    Inkling2SiblingVerify.$enabledOverride.withValue(false) {
                        let off = Inkling2DSparkDrafter.prewarmExtendedFusedSpec3(
                            model: model, kWarm: 2, embedParams: embedParams,
                            kBufs: wk, vBufs: wv, earlyContextEnabled: true)
                        #expect(!off.siblingWarmed)
                    }

                    Inkling2SiblingVerify.$enabledOverride.withValue(true) {
                        for kWarm in [2, 3] {
                            let res = Inkling2DSparkDrafter.prewarmExtendedFusedSpec3(
                                model: model, kWarm: kWarm, embedParams: embedParams,
                                kBufs: wk, vBufs: wv, earlyContextEnabled: true)
                            #expect(res.siblingWarmed)
                            #expect(res.earlyContextWarmed == 2)
                        }
                    }
                }
                let afterActive = Memory.activeMemory
                #expect(
                    afterActive <= beforeActive + (256 << 10),
                    "extended DSpark prewarm must remain compile-only (before=\(beforeActive), after=\(afterActive))"
                )
            }
        }

        @Test(
            "Parameterized drafter.prewarm(promptRows:) matches warmed bucket, stays compile-only, and preserves bit-exact decode"
        )
        func drafterPrewarmIsCompileOnlyAndBitExact() async throws {
            try Self.requireMetalDevice()

            // Prompt length and prefill chunk size both equal warmed bucket 32 so decode
            // exercises the exact bucket warmed by `drafter.prewarm(promptRows: [32, ...])`.
            let warmedBucket = 32
            let prompt = SyntheticModel.tokens(count: warmedBucket, vocabularySize: 200, seed: 55)

            let baselineStepScope: @Sendable (() -> Void) -> Void = { body in
                Inkling2Model.$featuresOneCopyOverride.withValue(false) {
                    body()
                }
            }

            let baseline: (outcome: SpeculativeDecodeOutcome, activeAfter: Int) =
                try await CBv2PrewarmAll.$enabledOverride.withValue(false) {
                    try await EngineLoopV2.$stepTaskLocalScopeForTesting.withValue(
                        baselineStepScope
                    ) {
                        let (target, dsparkModel) = try Self.makeTinyTargetAndDSparkModel(seed: 91)
                        let drafter = Inkling2DSparkDrafter(
                            model: dsparkModel,
                            target: target,
                            requiredVerificationMode: Inkling2DSparkDrafter.servingVerificationMode,
                            commitsAcceptedPrefixPerRow: true)
                        drafter.prewarm(promptRows: [warmedBucket, 64])
                        let active = Memory.activeMemory
                        let outcome = try await Self.runSpeculativeDecode(
                            target: target, drafter: drafter, prompt: prompt,
                            prefillChunkSize: warmedBucket, maxTokens: 20)
                        return (outcome, active)
                    }
                }

            let oneCopySteps = StepCounter()
            let prewarmedStepScope: @Sendable (() -> Void) -> Void = { body in
                Inkling2Model.$featuresOneCopyOverride.withValue(true) {
                    if Inkling2Model.featuresOneCopyEnabled {
                        oneCopySteps.increment()
                    }
                    body()
                }
            }

            let prewarmed: SpeculativeDecodeOutcome =
                try await Inkling2Model.$featuresOneCopyOverride.withValue(true) {
                    try await CBv2PrewarmAll.$enabledOverride.withValue(true) {
                        try await EngineLoopV2.$stepTaskLocalScopeForTesting.withValue(
                            prewarmedStepScope
                        ) {
                            let (target, dsparkModel) = try Self.makeTinyTargetAndDSparkModel(
                                seed: 91)
                            let beforeInitActive = Memory.activeMemory
                            let drafter = Inkling2DSparkDrafter(
                                model: dsparkModel,
                                target: target,
                                requiredVerificationMode: Inkling2DSparkDrafter
                                    .servingVerificationMode,
                                commitsAcceptedPrefixPerRow: true)
                            // Also verify empty promptRows clears MLX's cache without retaining buffers.
                            drafter.prewarm(promptRows: [])
                            drafter.prewarm(
                                promptRows: [warmedBucket, 64, warmedBucket, -4, 99_999])
                            let afterPrewarmActive = Memory.activeMemory
                            #expect(
                                afterPrewarmActive <= max(beforeInitActive, baseline.activeAfter)
                                    + (256 << 10),
                                "prewarm must remain compile-only (beforeInit=\(beforeInitActive), baseline=\(baseline.activeAfter), after=\(afterPrewarmActive))"
                            )
                            return try await Self.runSpeculativeDecode(
                                target: target, drafter: drafter, prompt: prompt,
                                prefillChunkSize: warmedBucket, maxTokens: 20)
                        }
                    }
                }

            #expect(
                baseline.outcome.finishReason == .length || baseline.outcome.finishReason == .stop)
            #expect(prewarmed.finishReason == .length || prewarmed.finishReason == .stop)
            let baselineMetrics = try #require(baseline.outcome.mtpMetrics)
            let prewarmedMetrics = try #require(prewarmed.mtpMetrics)
            #expect(
                baselineMetrics.rounds > 0 && baselineMetrics.draftedTokens > 0,
                "baseline decode must actively speculate (rounds=\(baselineMetrics.rounds), drafted=\(baselineMetrics.draftedTokens))"
            )
            #expect(
                prewarmedMetrics.rounds > 0 && prewarmedMetrics.draftedTokens > 0,
                "prewarmed decode must actively speculate (rounds=\(prewarmedMetrics.rounds), drafted=\(prewarmedMetrics.draftedTokens))"
            )
            #expect(
                oneCopySteps.count > 0,
                "featuresOneCopyOverride must propagate onto EngineV2 engineQueue")
            #expect(baseline.outcome.tokens.count == 20)
            #expect(prewarmed.tokens == baseline.outcome.tokens)
        }
    }
}
