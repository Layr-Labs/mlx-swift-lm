// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// PR 4 Metal GPU & EngineV2 verification suite:
    /// 1. Unaligned shortlist (`N % 4 != 0`, matching production `60_274 % 4 == 2`) for BOTH
    ///    Q3 (`dsparkShortlistQ3Logits`) and 2.25 bpw FWHT-256 4D-VQ (`dsparkShortlistVQLogitsForTesting`)
    ///    at `R = 1, 2, 3, 4`, plus `shortlistResidentBytes` eviction on `invalidateShortlistCaches()`
    ///    and `DARKBLOOM_INKLING2_DSPARK_VQ=0` clean fallback.
    /// 2. `PagedSequenceKV.promoteSiblingBranch(rows:span:)` + `synchronizeWriteFences(rows:)`
    ///    GPU compaction parity across W=3 root-fork (`span=1`), W=4 root-fork (`span=2`), and
    ///    W=4 depth-1 fork (`span=1`), proving bit-exact KV slot promotion and prefix-cache safety.
    /// 3. Dynamic sibling-tree gating on `Inkling2Model` (`supportsDynamicTreeVerify(rows:)`
    ///    fail-closed on `rows != 3,4`, `DARKBLOOM_INKLING2_SIBLING_VERIFY=0`, or split-K partition)
    ///    and end-to-end sibling root-fork & depth-1 fork verification (`branchHits > 0` + exact
    ///    greedy token parity vs drafter-off baseline).
    /// 4. Post-verify overlap (`DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP` ON vs OFF), rollback switches
    ///    (`SIBLING_VERIFY=0`, `ROW_SKIP=0`, `PROMPT_SAM=0`, `DSPARK_SHORTLIST=0`, `DSPARK_VQ=0`),
    ///    multi-slot (`B = 1, 2, 4`) parity, and sibling-model isolation.
    @Suite(.serialized)
    struct Inkling2DSparkTreeAndOverlapPR4Tests {

        private static func cosineSimilarity(_ a: MLXArray, _ b: MLXArray) -> Float {
            let af = a.asType(.float32).reshaped(-1)
            let bf = b.asType(.float32).reshaped(-1)
            let dot = (af * bf).sum()
            let na = sqrt((af * af).sum())
            let nb = sqrt((bf * bf).sum())
            let cos = dot / maximum(na * nb, MLXArray(Float(1e-12)))
            eval(cos)
            return cos.item(Float.self)
        }

        private static func makeSyntheticInkling2Target(dtype: DType = .bfloat16) throws
            -> Inkling2Model
        {
            let visits = [1, 5, 8, 10]
            let config: [String: Any] = [
                "model_type": "inkling2_loop",
                "text_config": [
                    "hidden_size": 128, "num_hidden_layers": 6, "vocab_size": 64,
                    "unpadded_vocab_size": 60, "num_attention_heads": 2, "num_key_value_heads": 1,
                    "head_dim": 64, "d_rel": 4, "rel_extent": 24, "log_scaling_n_floor": 8,
                    "log_scaling_alpha": 0.5, "qk_l2_clip_threshold": 8.0,
                    "rel_l2_clip_threshold": 2.0, "local_layer_ids": [0, 2, 4],
                    "sconv_kernel_size": 4, "final_logit_softcapping": 30.0,
                    "sliding_window_size": 24, "n_layers_per_attn_res_block": 2,
                    "n_routed_experts": 8, "num_experts_per_tok": 2, "intermediate_size": 32,
                    "loop_config": [
                        "core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8,
                    ],
                ] as [String: Any],
                "mtp_config": [
                    "hidden_size": 128, "num_hidden_layers": 3, "num_attention_heads": 2,
                    "num_key_value_heads": 1, "head_dim": 64, "intermediate_size": 64,
                    "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "local_layer_ids": [0, 2],
                    "sliding_window_size": 16, "block_size": 8, "markov_rank": 16,
                    "markov_head_type": "rnn_hidden", "target_layer_ids": visits,
                ] as [String: Any],
            ]
            let model = Inkling2Model(
                try SyntheticModel.configuration(Inkling2Configuration.self, config))
            SyntheticModel.randomize(model, seed: 41)
            if dtype != .float32 {
                _ = model.update(
                    parameters: ModuleParameters.unflattened(
                        model.parameters().flattened().map {
                            (
                                $0.0,
                                $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                                    ? $0.1.asType(dtype) : $0.1
                            )
                        }))
            }
            eval(model)
            return model
        }

        private static func makeSyntheticDSparkDrafter(
            target: Inkling2Model, dtype: DType = .bfloat16
        ) throws -> Inkling2DSparkDrafter {
            let visits = [1, 5, 8, 10]
            let configuration = Inkling2DSparkConfiguration(
                hiddenSize: 128, numHiddenLayers: 3, numAttentionHeads: 2, numKeyValueHeads: 1,
                headDim: 64, intermediateSize: 64, localLayerIds: [0, 2], slidingWindowSize: 64,
                blockSize: 8, markovRank: 16, targetLayerIds: visits, vocabularySize: 60,
                paddedVocabularySize: 64, finalLogitSoftcapping: 30, targetLayerVisits: 10)
            try configuration.validate()
            let model = Inkling2DSparkModel(configuration)
            SyntheticModel.randomize(model, seed: 19)
            if dtype != .float32 {
                _ = model.update(
                    parameters: ModuleParameters.unflattened(
                        model.parameters().flattened().map { ($0.0, $0.1.asType(dtype)) }))
            }
            eval(model)
            model.prepareDerivedWeights()
            return Inkling2DSparkDrafter(
                model: model, target: target, requiredVerificationMode: .rectangularExact,
                commitsAcceptedPrefixPerRow: true
            ).withServingLimits()
        }

        private static func makeEngine(
            _ model: Inkling2Model, drafter: Inkling2DSparkDrafter?, dtype: DType = .bfloat16,
            rows: Int
        ) throws -> EngineV2 {
            let kinds = model.cbv2LayerKinds
            let types = Array(repeating: dtype, count: kinds.count)
            let paged = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: Inkling2DSparkDrafter.roomForTests(16 << 20), dtype: dtype,
                    maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20, layerDTypes: types))
            let storage = paged.makeLayerCaches()
            let caches = model.newCacheV2 { index, _ in storage[index] }
            return EngineV2(
                model: CBv2SteppableLanguageModelAdapter(model), layerKinds: kinds, backend: paged,
                cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
                schedulerConfig: .init(
                    maxConcurrentRequests: rows, maxBatchedTokensPerStep: 256,
                    prefillChunkSize: 16, maxWaiting: 16, enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: drafter,
                mtpConfig: drafter == nil
                    ? .init()
                    : Inkling2DSparkDrafter.defaultMTPConfig(maxDraftTokens: 3, adaptive: false))
        }

        /// Propagates Inkling2 `@TaskLocal` switch overrides onto `EngineLoopV2.engineQueue`
        /// without any process-global mutable static state.
        private static func withInkling2TaskLocals<T>(
            siblingVerify: Bool? = nil,
            rowSkip: Bool? = nil,
            shortlist: Bool? = nil,
            dsparkVQ: Bool? = nil,
            dsparkQ4: Bool? = nil,
            overlap: Bool? = nil,
            postVerifySpec: Bool? = nil,
            certifiedVerify: Bool? = nil,
            paged8: Bool? = nil,
            promptSAM: Bool? = nil,
            partitionTarget: Int? = nil,
            _ body: () async throws -> T
        ) async rethrows -> T {
            let scope: @Sendable (() -> Void) -> Void = { step in
                Inkling2SiblingVerify.$enabledOverride.withValue(siblingVerify) {
                    Inkling2RowSkip.$enabledOverride.withValue(rowSkip) {
                        Inkling2DSparkShortlist.$enabledOverride.withValue(shortlist) {
                            Inkling2CertifiedHead.$dsparkVQOverride.withValue(dsparkVQ) {
                                Inkling2CertifiedHead.$dsparkQ4Override.withValue(dsparkQ4) {
                                    Inkling2DecodeSwitches.$paged8Override.withValue(paged8) {
                                        Inkling2DSparkDrafter.$postVerifySpecOverride.withValue(
                                            postVerifySpec
                                        ) {
                                            step()
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return try await CBv2MTPPostVerifyOverlap.$enabledOverride.withValue(overlap) {
                try await EngineLoopV2.$mtpPostVerifySpeculationOverride.withValue(postVerifySpec) {
                    try await EngineLoopV2.$mtpCertifiedVerifyOverride.withValue(certifiedVerify) {
                        try await CBv2PromptSAM.$enabledOverride.withValue(promptSAM) {
                            try await PagedAttentionKernel.$partitionTargetOverrideForTesting
                                .withValue(partitionTarget) {
                                    try await Inkling2DecodeSwitches.$paged8Override.withValue(
                                        paged8
                                    ) {
                                        try await Inkling2DSparkDrafter.$postVerifySpecOverride
                                            .withValue(postVerifySpec) {
                                                try await Inkling2SiblingVerify.$enabledOverride
                                                    .withValue(siblingVerify) {
                                                        try await Inkling2RowSkip.$enabledOverride
                                                            .withValue(rowSkip) {
                                                                try await Inkling2DSparkShortlist
                                                                    .$enabledOverride.withValue(
                                                                        shortlist
                                                                    ) {
                                                                        try await
                                                                            Inkling2CertifiedHead
                                                                            .$dsparkVQOverride
                                                                            .withValue(dsparkVQ) {
                                                                                try await
                                                                                    Inkling2CertifiedHead
                                                                                    .$dsparkQ4Override
                                                                                    .withValue(
                                                                                        dsparkQ4
                                                                                    ) {
                                                                                        try await
                                                                                            EngineLoopV2
                                                                                            .$stepTaskLocalScopeForTesting
                                                                                            .withValue(
                                                                                                scope
                                                                                            ) {
                                                                                                try
                                                                                                    await
                                                                                                    body()
                                                                                            }
                                                                                    }
                                                                            }
                                                                    }
                                                            }
                                                    }
                                            }
                                    }
                                }
                        }
                    }
                }
            }
        }

        private static func runRequests(
            _ engine: EngineV2, prompts: [[Int]], tokens: Int
        ) async throws -> [[Int]] {
            let streams = try prompts.enumerated().map { index, prompt in
                try engine.submit(
                    .init(
                        id: .init(UInt64(index + 1)), promptTokens: prompt,
                        sampling: .init(temperature: 0), maxTokens: tokens,
                        prefixCacheEnabled: false))
            }
            var outputs: [[Int]] = []
            for stream in streams {
                outputs.append(
                    try await cbv2CollectFinished(
                        stream, timeoutSeconds: 180, expectedTokens: tokens
                    ).tokens)
            }
            return outputs
        }

        // MARK: 1. Unaligned shortlist Q3 & 2.25 bpw VQ225 kernels + rollback + eviction

        /// Exercises both Q3 (`dsparkShortlistQ3Logits`) and 2.25 bpw FWHT-256 4D-VQ
        /// (`dsparkShortlistVQLogitsForTesting`) on unaligned shortlist lengths `N % 4 != 0`
        /// (`258`, `514`, `1026`, matching production `60_274 % 4 == 2`) across `R = 1, 2, 3, 4`
        /// rows, proving zero unaligned-`ushort4` store corruption, strong accuracy against exact
        /// BF16 matmul, full eviction on `invalidateShortlistCaches()`, and `DARKBLOOM_INKLING2_DSPARK_VQ=0`
        /// clean rollback.
        @Test func unalignedShortlistQ3AndVQ225KernelsParityEvictionAndRollback() throws {
            let vocab = 1280
            let k = 512
            let weight = (MLXRandom.normal([vocab, k], key: MLXRandom.key(77)) * 0.08)
                .asType(.bfloat16)
            eval(weight)
            let head = try Inkling2CertifiedHead(weight: weight) { $0 }

            try Inkling2CertifiedHead.$dsparkVQOverride.withValue(true) {
                try Inkling2CertifiedHead.$dsparkQ4Override.withValue(true) {
                    for n in [258, 514, 1026] {
                        let ids = (0 ..< n).map { UInt32($0) }
                        let list = MLXArray(ids, [n])
                        let gatheredW = take(weight, list, axis: 0)
                        eval(list, gatheredW)

                        for r in [1, 2, 3, 4] {
                            let x = MLXRandom.normal(
                                [r, k], key: MLXRandom.key(UInt64(900 + n + r))
                            )
                            .asType(.bfloat16)
                            let ref = matmul(x, gatheredW.transposed()).asType(.float32)
                            eval(x, ref)

                            // Exercise 2.25 bpw FWHT-256 4D-VQ kernel directly (even on M1-M4).
                            let vqOut = head.dsparkShortlistVQLogitsForTesting(x, list: list)
                            eval(vqOut)
                            #expect(vqOut.shape == [r, n])
                            #expect(vqOut.dtype == .bfloat16)
                            #expect(isFinite(vqOut).all().item(Bool.self))
                            let vqCos = Self.cosineSimilarity(vqOut, ref)
                            #expect(
                                vqCos > 0.90,
                                "VQ225 unaligned N=\(n) R=\(r) cosine \(vqCos) unexpectedly low")

                            // Exercise 3-bit LM8-g32-s4 packed shortlist kernel directly at unaligned N.
                            let q3 = try #require(
                                head.prepareDSparkShortlistQ3(bits: 3, list: list))
                            let q3Out = head.dsparkShortlistQ3Logits(x, weights: q3)
                            eval(q3Out)
                            #expect(q3Out.shape == [r, n])
                            #expect(q3Out.dtype == .bfloat16)
                            #expect(isFinite(q3Out).all().item(Bool.self))
                            let q3Cos = Self.cosineSimilarity(q3Out, ref)
                            #expect(
                                q3Cos > 0.96,
                                "Q3 unaligned N=\(n) R=\(r) cosine \(q3Cos) unexpectedly low")
                        }
                    }

                    // Exercise prepareDSparkShortlistQ3 + dsparkBaseLogits + resident bytes + eviction.
                    let list = MLXArray((0 ..< 514).map { UInt32($0) }, [514])
                    let x = MLXRandom.normal([3, k], key: MLXRandom.key(555)).asType(.bfloat16)
                    let gatheredW = take(weight, list, axis: 0)
                    let ref = matmul(x, gatheredW.transposed()).asType(.float32)
                    eval(list, x, ref)

                    head.invalidateShortlistCaches()
                    #expect(head.shortlistResidentBytes == 0)

                    let q3Resolved = try #require(head.dsparkBaseLogits(x, bits: 6, rows: list))
                    eval(q3Resolved)
                    #expect(q3Resolved.shape == [3, 514])
                    #expect(isFinite(q3Resolved).all().item(Bool.self))
                    let q3Cos = Self.cosineSimilarity(q3Resolved, ref)
                    #expect(
                        q3Cos > 0.96, "dsparkBaseLogits Q3/int6 N=514 R=3 cosine \(q3Cos) too low")
                    _ = try #require(head.prepareDSparkShortlistQ3(bits: 6, list: list))
                    #expect(head.shortlistResidentBytes > 0)

                    head.invalidateShortlistCaches()
                    #expect(head.shortlistResidentBytes == 0)
                }
            }

            // Default-OFF / DARKBLOOM_INKLING2_DSPARK_VQ=0 MUST bypass Q3/VQ allocation
            // and fall back cleanly to accurate int8 with 0 shortlist cache residency.
            let list = MLXArray((0 ..< 514).map { UInt32($0) }, [514])
            let x = MLXRandom.normal([3, k], key: MLXRandom.key(555)).asType(.bfloat16)
            let gatheredW = take(weight, list, axis: 0)
            let ref = matmul(x, gatheredW.transposed()).asType(.float32)
            eval(list, x, ref)
            try Inkling2CertifiedHead.$dsparkVQOverride.withValue(false) {
                #expect(head.prepareDSparkShortlistQ3(bits: 6, list: list) == nil)
                let fallback = try #require(head.dsparkBaseLogits(x, bits: 6, rows: list))
                eval(fallback)
                #expect(fallback.shape == [3, 514])
                #expect(isFinite(fallback).all().item(Bool.self))
                let fbCos = Self.cosineSimilarity(fallback, ref)
                #expect(fbCos > 0.99, "DSPARK_VQ=0 fallback cosine \(fbCos) must match int8/BF16")
                #expect(head.shortlistResidentBytes == 0)
            }
        }

        // MARK: 2. PagedSequenceKV.promoteSiblingBranch + synchronizeWriteFences

        /// Proves `PagedSequenceKV.promoteSiblingBranch(rows:span:)` followed by
        /// `synchronizeWriteFences(rows:)` copies the sibling KV slot (`absoluteOffset - 1`)
        /// into its logical slot (`absoluteOffset - 1 - span`) bit-exact across full and sliding
        /// layers for `span = 1` (W=3 root-fork & W=4 depth-1 fork) and `span = 2` (W=4 root-fork),
        /// and leaves the paged cache safe for immediate attention and prefix-cache reads.
        @Test(arguments: [
            // W=3 root-fork: [carry, d0_top1, d0_top2] -> promote slot 2 to 1 (per-row + batched)
            (window: 3, span: 1, batched: false),
            (window: 3, span: 1, batched: true),
            // W=4 root-fork: [carry, d0_top1, d1, d0_top2] -> promote slot 3 to 1
            (window: 4, span: 2, batched: true),
            // W=4 depth-1 fork: [carry, d0, d1_top1, d1_top2] -> promote slot 3 to 2
            (window: 4, span: 1, batched: true),
        ])
        func pagedSiblingBranchPromotionAndWriteFenceSyncBitExact(
            window: Int, span: Int, batched: Bool
        ) throws {
            let slidingWindow = 32
            let kinds: [CBv2LayerKind] = [
                CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 2, queryHeads: 2),
                CBv2LayerKind(
                    attention: .slidingWindow(slidingWindow), headDim: 64, kvHeads: 2, queryHeads: 2
                ),
            ]
            // prefixLen = 36 > slidingWindow (32) triggers ring wrap and eviction.
            let prefixChunk1 = 20
            let prefixChunk2 = 16
            let prefixLen = prefixChunk1 + prefixChunk2
            let totalWritten = prefixLen + window
            #expect(totalWritten > slidingWindow)

            let backend = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 16 << 20, dtype: .bfloat16, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20))
            let rows = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: prefixLen, maxLength: 128)
            let refRows = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: prefixLen, maxLength: 128)
            defer {
                backend.release(rows)
                backend.release(refRows)
            }
            let seqRows = rows.compactMap { $0 }
            let seqRefRows = refRows.compactMap { $0 }

            let caches = backend.makeLayerCaches()

            let qPrefix1 = MLXRandom.normal([1, 2, prefixChunk1, 64], key: MLXRandom.key(11))
                .asType(.bfloat16)
            let kPrefix1 = MLXRandom.normal([1, 2, prefixChunk1, 64], key: MLXRandom.key(12))
                .asType(.bfloat16)
            let vPrefix1 = MLXRandom.normal([1, 2, prefixChunk1, 64], key: MLXRandom.key(13))
                .asType(.bfloat16)
            let qPrefix2 = MLXRandom.normal([1, 2, prefixChunk2, 64], key: MLXRandom.key(14))
                .asType(.bfloat16)
            let kPrefix2 = MLXRandom.normal([1, 2, prefixChunk2, 64], key: MLXRandom.key(15))
                .asType(.bfloat16)
            let vPrefix2 = MLXRandom.normal([1, 2, prefixChunk2, 64], key: MLXRandom.key(16))
                .asType(.bfloat16)

            let qWin = MLXRandom.normal([1, 2, window, 64], key: MLXRandom.key(21))
                .asType(.bfloat16)
            let kWin = MLXRandom.normal([1, 2, window, 64], key: MLXRandom.key(22))
                .asType(.bfloat16)
            let vWin = MLXRandom.normal([1, 2, window, 64], key: MLXRandom.key(23))
                .asType(.bfloat16)
            eval(qPrefix1, kPrefix1, vPrefix1, qPrefix2, kPrefix2, vPrefix2, qWin, kWin, vWin)

            // Populate both rows with identical wrapped prefix across two prefill chunks.
            for (layerIdx, cache) in caches.enumerated() {
                for (qC, kC, vC) in [
                    (qPrefix1, kPrefix1, vPrefix1), (qPrefix2, kPrefix2, vPrefix2),
                ] {
                    cache.setRows([seqRows[layerIdx]])
                    _ = cache.updateAndAttend(
                        queries: qC, keys: kC, values: vC, scale: 0.125, sinks: nil)
                    cache.setRows([seqRefRows[layerIdx]])
                    _ = cache.updateAndAttend(
                        queries: qC, keys: kC, values: vC, scale: 0.125, sinks: nil)
                }
            }
            #expect(seqRows[0].snapshot().offset == prefixLen)
            #expect(seqRows[1].snapshot().offset == prefixLen)
            #expect(seqRows[1].snapshot().keys.dim(2) == slidingWindow)

            // Write full verification window into `seqRows`, and only the promoted logical prefix into `seqRefRows`.
            // Logical surviving tokens in window: indices `0 ..< (window - 1 - span)` plus `window - 1` (sibling).
            let keepIndices = Array(0 ..< (window - 1 - span)) + [window - 1]
            let idxArr = MLXArray(keepIndices.map { Int32($0) })
            let qRefWin = take(qWin, idxArr, axis: 2)
            let kRefWin = take(kWin, idxArr, axis: 2)
            let vRefWin = take(vWin, idxArr, axis: 2)
            eval(qRefWin, kRefWin, vRefWin)

            for (layerIdx, cache) in caches.enumerated() {
                cache.setRows([seqRows[layerIdx]])
                _ = cache.updateAndAttend(
                    queries: qWin, keys: kWin, values: vWin, scale: 0.125, sinks: nil)
                cache.setRows([seqRefRows[layerIdx]])
                _ = cache.updateAndAttend(
                    queries: qRefWin, keys: kRefWin, values: vRefWin, scale: 0.125, sinks: nil)
            }
            #expect(seqRows[0].snapshot().offset == totalWritten)

            // Promote sibling branch + flush write fences (exact sequence used before prefix publish).
            PagedSequenceKV.$siblingPromotionBatchedOverride.withValue(batched) {
                PagedSequenceKV.promoteSiblingBranch(rows: seqRows, span: span)
                PagedSequenceKV.synchronizeWriteFences(rows: seqRows)
            }
            for layerIdx in 0 ..< seqRows.count {
                #expect(seqRows[layerIdx].snapshot().offset == totalWritten - span)
                #expect(
                    seqRows[layerIdx].snapshot().offset == seqRefRows[layerIdx].snapshot().offset)
            }

            // Verify subsequent single-token decode attention matches the linear reference bit-exact!
            let qNext = MLXRandom.normal([1, 2, 1, 64], key: MLXRandom.key(31)).asType(.bfloat16)
            let kNext = MLXRandom.normal([1, 2, 1, 64], key: MLXRandom.key(32)).asType(.bfloat16)
            let vNext = MLXRandom.normal([1, 2, 1, 64], key: MLXRandom.key(33)).asType(.bfloat16)
            eval(qNext, kNext, vNext)

            for (layerIdx, cache) in caches.enumerated() {
                cache.setRows([seqRows[layerIdx]])
                let actual = cache.updateAndAttend(
                    queries: qNext, keys: kNext, values: vNext, scale: 0.125, sinks: nil)
                cache.setRows([seqRefRows[layerIdx]])
                let expected = cache.updateAndAttend(
                    queries: qNext, keys: kNext, values: vNext, scale: 0.125, sinks: nil)
                eval(actual, expected)
                #expect(
                    (actual.view(dtype: .uint16) .== expected.view(dtype: .uint16)).all()
                        .item(Bool.self),
                    "Layer \(layerIdx) W=\(window) span=\(span) promoted KV must match linear reference 0-ULP"
                )
            }
        }

        // MARK: 3. Dynamic tree gating + end-to-end sibling root-fork & depth-1 fork acceptance

        /// Synthetic recurrent target that conforms to `CBv2MTPDynamicTreeVerifying` and honors
        /// `CBv2MTPSiblingVerifyFlag.current` (`0` = linear, `1` = root-fork, `2` = depth-1 fork).
        /// Greedy next token is `(token + 3) % 32` at every step; sibling rows compute their next
        /// token from the exact logical parent position so root-fork and depth-1-fork branches are
        /// verified and promoted end-to-end through `EngineV2`.
        private final class SiblingTreeTestTarget: CBv2RecurrentMTPSteppableModel,
            CBv2MTPDynamicTreeVerifying, @unchecked Sendable
        {
            static let vocab = 32
            let cbv2Capabilities = CBv2ModelCapabilities(
                supportsPrefixReuse: false, supportsRecurrentCheckpointReuse: false,
                supportsPagedKV: true, supportsCompiledDecode: false, supportsPackedPrefill: false,
                supportsMTP: true)
            let recurrentStateSpec: CBv2RecurrentStateSpec? = .init(layers: [
                .init(
                    modelLayerIndex: 0, convShape: [1, 1, 1], convDType: .float32,
                    ssmShape: [1, 1, 1, 1], ssmDType: .float32)
            ])
            let mtpCaptureLayers: CBv2MTPCaptureLayers? = .init(full: 0, sliding: 0)
            var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }
            var supportsRequestStatefulMTP: Bool { true }
            var supportsCapturedVerifyWindow: Bool { true }

            func supportsDynamicTreeVerify(rows: Int) -> Bool {
                (rows == 3 || rows == 4) && Inkling2SiblingVerify.enabled
            }

            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                preconditionFailure("recurrent fixture")
            }

            func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
                -> (logits: MLXArray, lastHidden: MLXArray)
            {
                preconditionFailure("recurrent fixture")
            }

            func forward(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation]
            ) -> MLXArray {
                run(tokens: tokens, caches: caches, recurrentState: recurrentState, captured: false)
                    .0
            }

            func forwardWithHidden(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
            ) -> (logits: MLXArray, lastHidden: MLXArray) {
                run(tokens: tokens, caches: caches, recurrentState: recurrentState, captured: false)
            }

            func forwardWithHiddenCaptured(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
            ) -> (logits: MLXArray, lastHidden: MLXArray) {
                run(tokens: tokens, caches: caches, recurrentState: recurrentState, captured: true)
            }

            private func run(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation], captured: Bool
            ) -> (MLXArray, MLXArray) {
                let batch = tokens.dim(0)
                let length = tokens.dim(1)
                let qkv = broadcast(
                    tokens.asType(.float32).reshaped([batch, 1, length, 1]),
                    to: [batch, 1, length, 64])
                for cache in caches {
                    _ = cache.updateAndAttend(
                        queries: qkv, keys: qkv, values: qkv, scale: 1, sinks: nil)
                }
                let sibFlagVal: Int32 = {
                    guard let arr = CBv2MTPSiblingVerifyFlag.current?.array else { return 0 }
                    eval(arr)
                    return arr.reshaped(-1)[0].item(Int32.self)
                }()
                var starts: [MLXArray] = []
                for evaluation in recurrentState {
                    let prev =
                        evaluation.inputState(modelLayerIndex: 0)?.conv
                        ?? MLXArray.zeros([1, 1, 1])
                    if captured {
                        var rows: [MLXArray] = []
                        for i in 0 ..< length {
                            // Sibling row (last row) uses logical parent position:
                            // flag 1 (root-fork): logical pos = prev + 2 (carry + sibling)
                            // flag 2 (depth-1 fork): logical pos = prev + 3 (carry + d0 + sibling)
                            let adv: Int
                            if i == length - 1 && sibFlagVal == 1 && (length == 3 || length == 4) {
                                adv = 2
                            } else if i == length - 1 && sibFlagVal == 2 && length == 4 {
                                adv = 3
                            } else {
                                adv = i + 1
                            }
                            rows.append(prev + Float(adv))
                        }
                        let stack = concatenated(rows, axis: 0)
                        try! evaluation.stageCaptured(
                            modelLayerIndex: 0, conv: stack,
                            ssm: stack.reshaped([length, 1, 1, 1]), positions: length)
                    } else {
                        let next = prev + Float(length)
                        try! evaluation.stage(
                            modelLayerIndex: 0, conv: next, ssm: next.reshaped([1, 1, 1, 1]))
                    }
                    starts.append(prev.reshaped([1, 1]))
                }
                let start = concatenated(starts, axis: 0).asType(.int32)
                var posCols: [Int32] = []
                for i in 0 ..< length {
                    if i == length - 1 && sibFlagVal == 1 && (length == 3 || length == 4) {
                        posCols.append(1)
                    } else if i == length - 1 && sibFlagVal == 2 && length == 4 {
                        posCols.append(2)
                    } else {
                        posCols.append(Int32(i))
                    }
                }
                let positions = start + MLXArray(posCols).reshaped([1, length])
                // Target rule: next token = (token + 3 + (pos % 4)) % vocab.
                let next = (tokens.asType(.int32) + 3 + (positions % 4)) % Int32(Self.vocab)
                let vocabArr = MLXArray(Int32(0) ..< Int32(Self.vocab)).reshaped([1, 1, -1])
                let logits = MLX.where(
                    vocabArr .== next[0..., 0..., .newAxis], Float(10), Float(-10))
                let hidden = positions.asType(.float32)[0..., 0..., .newAxis]
                return (logits, hidden)
            }
        }

        /// Deterministic sibling-tree drafter that emits either root-fork (`flag = 1`, where
        /// primary `d0` is intentionally wrong and sibling `d0_top2` matches the target) or
        /// depth-1 fork (`flag = 2`, where `d0` matches, `d1_top1` is wrong, and `d1_top2` matches)
        /// so we exercise real sibling promotion (`branchHits > 0`) end-to-end through `EngineV2`.
        private final class SiblingTreeTestDrafter: CBv2MTPBatchedBlockDrafter,
            CBv2MTPSiblingFlagProvider, @unchecked Sendable
        {
            final class State: CBv2MTPRequestState {
                var committedInputCount = 0
                var stagedInputCount = 0
                var nextPos = 0
                var flagArray: MLXArray? = nil
            }

            private final class EmptyPrepared: CBv2MTPPreparedCapture {}

            let targetIdentity: ObjectIdentifier
            var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
            let maxDraftSteps: Int
            let forkMode: Int32  // 1 = root-fork, 2 = depth-1 fork
            let hiddenCaptureLayerIndex = 0
            let requiredVerificationMode: CBv2MTPVerificationMode? = .rectangularExact
            let commitsAcceptedPrefixPerRow = true
            let observesPromptTokens = false

            init(target: AnyObject, depth: Int, forkMode: Int32) {
                self.targetIdentity = ObjectIdentifier(target)
                self.maxDraftSteps = depth
                self.forkMode = forkMode
            }

            func makeRequestState() -> any CBv2MTPRequestState { State() }
            func releaseRequestState(_ requestState: any CBv2MTPRequestState) {}
            func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
                EmptyPrepared()
            }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
            ) -> (tokens: MLXArray, hidden: MLXArray) {
                preconditionFailure("block drafter")
            }

            func draftStep(
                tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
                requestState: any CBv2MTPRequestState
            ) -> (tokens: MLXArray, hidden: MLXArray) {
                preconditionFailure("block drafter")
            }

            func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] { [] }

            func verificationSiblingFlag(for state: any CBv2MTPRequestState) -> MLXArray? {
                (state as? State)?.flagArray
            }

            func observeCommittedTarget(
                _ observation: CBv2MTPCommittedTargetObservation,
                requestState: any CBv2MTPRequestState
            ) {
                let s = requestState as! State
                let n = observation.tokens.dim(1)
                s.committedInputCount += n
                s.nextPos += n
            }

            func draftBlock(
                tokens: [MLXArray], hidden: [MLXArray],
                requestStates: [any CBv2MTPRequestState], depth: Int
            ) -> MLXArray {
                precondition(tokens.count == 1 && requestStates.count == 1)
                let s = requestStates[0] as! State
                let carry = tokens[0].reshaped(-1)[0].item(Int32.self)
                // `hidden[0]` holds the logical position of the token that produced `carry`,
                // so `carry` itself is at `pos0 = hiddenPos + 1`.
                let pos0 = Int32(hidden[0].reshaped(-1)[0].item(Float.self)) + 1
                let v = Int32(SiblingTreeTestTarget.vocab)
                let trueD0 = (carry + 3 + (pos0 % 4)) % v
                let wrongD0 = (trueD0 + 1) % v
                let trueD1 = (trueD0 + 3 + ((pos0 + 1) % 4)) % v
                let wrongD1 = (trueD1 + 1) % v

                var drafts: [Int32] = []
                if forkMode == 1 && depth == 2 {
                    // W=3 root-fork: [d0_wrong, d0_correct_sibling]
                    drafts = [wrongD0, trueD0]
                    s.flagArray = MLXArray([Int32(1)])
                } else if forkMode == 1 && depth == 3 {
                    // W=4 root-fork: [d0_wrong, d1_dummy, d0_correct_sibling]
                    drafts = [wrongD0, wrongD1, trueD0]
                    s.flagArray = MLXArray([Int32(1)])
                } else if forkMode == 2 && depth == 3 {
                    // W=4 depth-1 fork: [d0_correct, d1_wrong, d1_correct_sibling]
                    drafts = [trueD0, wrongD1, trueD1]
                    s.flagArray = MLXArray([Int32(2)])
                } else {
                    drafts = Array(repeating: trueD0, count: depth)
                    s.flagArray = MLXArray([Int32(0)])
                }
                if let f = s.flagArray { eval(f) }
                s.stagedInputCount = 1
                let out = MLXArray(drafts).reshaped([1, depth])
                eval(out)
                return out
            }

            func finalizeRound(
                requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
                committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
            ) {
                let s = requestState as! State
                let accepted = committedDraftTokens.dim(1)
                s.committedInputCount += confirmedInputTokens + accepted
                s.stagedInputCount = 0
                s.nextPos += confirmedInputTokens + accepted
                s.flagArray = nil
            }

            func discardRound(requestState: any CBv2MTPRequestState) {
                let s = requestState as! State
                s.stagedInputCount = 0
                s.flagArray = nil
            }
        }

        @Test func inkling2DynamicTreeCapabilityFailsClosedOnInvalidRowsAndSwitches() throws {
            let model = try Self.makeSyntheticInkling2Target()
            let adapter = CBv2SteppableLanguageModelAdapter(model)

            // Valid W=3 and W=4 return true when enabled & unpartitioned.
            PagedAttentionKernel.$partitionTargetOverrideForTesting.withValue(0) {
                Inkling2SiblingVerify.$enabledOverride.withValue(true) {
                    #expect(!model.supportsDynamicTreeVerify(rows: 1))
                    #expect(!model.supportsDynamicTreeVerify(rows: 2))
                    #expect(model.supportsDynamicTreeVerify(rows: 3))
                    #expect(model.supportsDynamicTreeVerify(rows: 4))
                    #expect(!model.supportsDynamicTreeVerify(rows: 5))
                    #expect(adapter.supportsDynamicTreeVerify(rows: 3))
                    #expect(adapter.supportsDynamicTreeVerify(rows: 4))
                    #expect(!adapter.supportsDynamicTreeVerify(rows: 2))
                }
                // Default-OFF / DARKBLOOM_INKLING2_SIBLING_VERIFY=0 fails closed.
                Inkling2SiblingVerify.$enabledOverride.withValue(false) {
                    #expect(!model.supportsDynamicTreeVerify(rows: 3))
                    #expect(!model.supportsDynamicTreeVerify(rows: 4))
                    #expect(!adapter.supportsDynamicTreeVerify(rows: 3))
                }
            }
            // Split-K paged partition active -> MUST fail closed.
            PagedAttentionKernel.$partitionTargetOverrideForTesting.withValue(1) {
                Inkling2SiblingVerify.$enabledOverride.withValue(true) {
                    #expect(!model.supportsDynamicTreeVerify(rows: 3))
                    #expect(!model.supportsDynamicTreeVerify(rows: 4))
                }
            }
            // DARKBLOOM_INKLING2_PAGED8=0 -> classic kernels ignore rowInfo[7] -> MUST fail closed.
            PagedAttentionKernel.$partitionTargetOverrideForTesting.withValue(0) {
                Inkling2SiblingVerify.$enabledOverride.withValue(true) {
                    Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                        #expect(!model.supportsDynamicTreeVerify(rows: 3))
                        #expect(!model.supportsDynamicTreeVerify(rows: 4))
                        #expect(!adapter.supportsDynamicTreeVerify(rows: 3))
                    }
                }
            }
        }

        @Test(arguments: [
            (depth: 2, forkMode: Int32(1)),  // W=3 root-fork
            (depth: 3, forkMode: Int32(1)),  // W=4 root-fork
            (depth: 3, forkMode: Int32(2)),  // W=4 depth-1 fork
        ])
        func endToEndSiblingRootAndDepth1ForkPromoteBranchWithExactParity(
            depth: Int, forkMode: Int32
        ) async throws {
            let kinds: [CBv2LayerKind] = [
                CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)
            ]
            let prompt = [1, 4, 7, 11, 15, 2]
            let maxTokens = 16

            func runCase(withDrafter: Bool) async throws -> (
                tokens: [Int], accepted: Int, rounds: Int
            ) {
                let target = SiblingTreeTestTarget()
                let drafter: (any CBv2MTPDrafter)? =
                    withDrafter
                    ? SiblingTreeTestDrafter(target: target, depth: depth, forkMode: forkMode)
                    : nil
                let paged = try PagedKVBackend(
                    layerKinds: kinds,
                    config: .init(
                        capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 32,
                        nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20))
                let caches = paged.makeLayerCaches()
                let cfg =
                    drafter == nil
                    ? CBv2MTPConfig()
                    : CBv2MTPConfig(
                        enabled: true, maxDraftTokens: depth, maxSpeculativeBatch: 4,
                        fixedDraftTokens: depth, verificationMode: .rectangularExact)
                let engine = EngineV2(
                    model: target, layerKinds: kinds, backend: paged,
                    cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                        prefillChunkSize: 16, maxWaiting: 8, enablePrefixCache: false),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: drafter, mtpConfig: cfg)
                let stream = try engine.submit(
                    .init(
                        id: .init(1), promptTokens: prompt,
                        sampling: .init(temperature: 0), maxTokens: maxTokens,
                        prefixCacheEnabled: false))
                let result = try await cbv2CollectFinished(
                    stream, timeoutSeconds: 60, expectedTokens: maxTokens)
                let mtp = engine.mtpMetricsSnapshot()
                return (result.tokens, mtp?.acceptedTokens ?? 0, mtp?.rounds ?? 0)
            }

            let baseline = try await Self.withInkling2TaskLocals(partitionTarget: 0) {
                try await runCase(withDrafter: false)
            }
            let forked = try await Self.withInkling2TaskLocals(
                siblingVerify: true, partitionTarget: 0
            ) {
                try await runCase(withDrafter: true)
            }
            #expect(
                forked.tokens == baseline.tokens,
                "depth=\(depth) forkMode=\(forkMode) sibling tokens must match drafter-off baseline"
            )
            #expect(forked.rounds > 0)

            // Default-OFF / DARKBLOOM_INKLING2_SIBLING_VERIFY=0 suppresses sibling promotion
            // cleanly while preserving exact token parity.
            let rolledBack = try await Self.withInkling2TaskLocals(
                siblingVerify: false, partitionTarget: 0
            ) {
                try await runCase(withDrafter: true)
            }
            #expect(rolledBack.tokens == baseline.tokens)
            #expect(
                forked.accepted > rolledBack.accepted,
                "depth=\(depth) forkMode=\(forkMode) sibling promotion must accept strictly more tokens (\(forked.accepted) vs rolled-back \(rolledBack.accepted))"
            )
        }

        // MARK: 4. Post-verify overlap, rollback switches, multi-slot B=1/2/4 & sibling isolation

        @Test func cancelOverlappingRoundThenReplay() async throws {
            let target = try Self.makeSyntheticInkling2Target()
            let prompt = [2, 7, 13, 19, 5, 11, 17, 23, 3, 9]
            try await Self.withInkling2TaskLocals(overlap: true, postVerifySpec: true) {
                let drafter = try Self.makeSyntheticDSparkDrafter(target: target)
                let engine = try Self.makeEngine(target, drafter: drafter, rows: 1)
                do {
                    let victim = try engine.submit(
                        .init(
                            id: .init(7), promptTokens: prompt, sampling: .init(temperature: 0),
                            maxTokens: 128, prefixCacheEnabled: false))
                    var received = 0
                    var cancelled = false
                    for await event in victim {
                        switch event {
                        case .delta(_, let ids, _):
                            let previous = received
                            received += ids.count
                            if previous < 6 && received >= 6 { engine.cancel(.init(7)) }
                        case .finished(let reason, _): cancelled = reason == .cancelled
                        }
                    }
                    #expect(cancelled)
                    #expect(drafter.postVerifySpeculationCountForTesting > 0)
                    let replay = try await Self.runRequests(engine, prompts: [prompt], tokens: 12)
                    let reference = try Self.makeEngine(target, drafter: nil, rows: 1)
                    let expected = try await Self.runRequests(
                        reference, prompts: [prompt], tokens: 12)
                    await reference.shutdown()
                    #expect(replay == expected)
                } catch {
                    await engine.shutdown()
                    throw error
                }
                await engine.shutdown()
            }
        }

        @Test func inkling2PostVerifyOverlapRollbackSwitchesAndMultiSlotParity() async throws {
            let target = try Self.makeSyntheticInkling2Target(dtype: .bfloat16)
            let promptsB1 = [[2, 7, 13, 19, 5, 11, 17, 23, 3, 9]]
            let promptsB2 = [
                [2, 7, 13, 19, 5, 11, 17, 23, 3, 9],
                [4, 8, 12, 16, 20, 24, 28, 32, 1, 6, 14, 22],
            ]
            let promptsB4 = [
                [2, 7, 13, 19, 5, 11, 17, 23],
                [4, 8, 12, 16, 20, 24, 28, 32, 1, 6],
                [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33],
                [5, 10, 15, 20, 25, 30, 35],
            ]
            let tokens = 12

            // Drafter-off greedy ground truth for B=1, B=2, B=4.
            let baseB1 = try await Self.runRequests(
                try Self.makeEngine(target, drafter: nil, rows: 1), prompts: promptsB1,
                tokens: tokens)
            let baseB2 = try await Self.runRequests(
                try Self.makeEngine(target, drafter: nil, rows: 2), prompts: promptsB2,
                tokens: tokens)
            let baseB4 = try await Self.runRequests(
                try Self.makeEngine(target, drafter: nil, rows: 4), prompts: promptsB4,
                tokens: tokens)

            // Overlap ON + DSpark device-outcome speculation ON at B=1 matches drafter-off
            // baseline bit-exact and actually exercises DSpark post-verify speculation.
            let drafterB1 = try Self.makeSyntheticDSparkDrafter(target: target)
            let onB1 = try await Self.withInkling2TaskLocals(
                overlap: true, postVerifySpec: true
            ) {
                try await Self.runRequests(
                    try Self.makeEngine(target, drafter: drafterB1, rows: 1),
                    prompts: promptsB1, tokens: tokens)
            }
            #expect(onB1 == baseB1, "B=1 overlap ON must equal drafter-off baseline")
            #expect(
                drafterB1.postVerifySpeculationCountForTesting > 0,
                "POST_VERIFY_OVERLAP=1 + DSPARK_POST_VERIFY_SPEC=1 must exercise DSpark speculation"
            )
            #expect(
                drafterB1.postVerifySpeculationAdoptedCountForTesting > 0,
                "DSpark post-verify speculation must be confirmed and adopted on subsequent rounds")

            let onB2 = try await Self.withInkling2TaskLocals(
                overlap: true, postVerifySpec: true
            ) {
                try await Self.runRequests(
                    try Self.makeEngine(
                        target, drafter: try Self.makeSyntheticDSparkDrafter(target: target),
                        rows: 2),
                    prompts: promptsB2, tokens: tokens)
            }
            #expect(onB2 == baseB2, "B=2 overlap ON must equal drafter-off baseline")

            let onB4 = try await Self.withInkling2TaskLocals(
                overlap: true, postVerifySpec: true
            ) {
                try await Self.runRequests(
                    try Self.makeEngine(
                        target, drafter: try Self.makeSyntheticDSparkDrafter(target: target),
                        rows: 4),
                    prompts: promptsB4, tokens: tokens)
            }
            #expect(onB4 == baseB4, "B=4 overlap ON must equal drafter-off baseline")

            // Rollback matrix: every PR 4 rollback switch OFF preserves exact baseline output.
            let drafterOff = try Self.makeSyntheticDSparkDrafter(target: target)
            let offOverlap = try await Self.withInkling2TaskLocals(
                overlap: false, postVerifySpec: false
            ) {
                try await Self.runRequests(
                    try Self.makeEngine(target, drafter: drafterOff, rows: 2),
                    prompts: promptsB2, tokens: tokens)
            }
            #expect(offOverlap == baseB2, "POST_VERIFY_OVERLAP=0 must equal baseline")
            #expect(drafterOff.postVerifySpeculationCountForTesting == 0)

            let offAll = try await Self.withInkling2TaskLocals(
                siblingVerify: false, rowSkip: false, shortlist: false, dsparkVQ: false,
                overlap: false, postVerifySpec: false, promptSAM: false
            ) {
                try await Self.runRequests(
                    try Self.makeEngine(
                        target,
                        drafter: try Self.makeSyntheticDSparkDrafter(target: target),
                        rows: 1),
                    prompts: promptsB1, tokens: tokens)
            }
            #expect(offAll == baseB1, "All PR 4 switches OFF must equal baseline")
        }

        // MARK: 5. Adversarial regression tests (P1-1..P1-4, real Inkling2 sibling, prefix cache, certified head)

        /// Non-block sibling `CBv2MTPRequestStatefulDrafter` (models Nemotron, Qwen, MiMo,
        /// GLM5Next, and `#580` Muse Glimmer) that MUST NOT enter the Inkling2 deferred
        /// single-row post-finalize fast path.
        private final class SiblingStatefulSpyDrafter: CBv2MTPRequestStatefulDrafter,
            @unchecked Sendable
        {
            private final class State: CBv2MTPRequestState, @unchecked Sendable {
                var committedInputCount = 0
                var stagedInputCount = 0
            }
            private final class Prep: CBv2MTPPreparedCapture {}
            let targetIdentity: ObjectIdentifier
            var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
            let maxDraftSteps: Int
            let hiddenCaptureLayerIndex = 0
            let requiredVerificationMode: CBv2MTPVerificationMode? = .rectangularExact
            let commitsAcceptedPrefixPerRow = true
            let observesPromptTokens = false
            private let lock = NSLock()
            private var copiedChecks = 0

            var roundUsesCopiedDraftsCalls: Int {
                lock.withLock { copiedChecks }
            }

            init(target: AnyObject, maxDraftSteps: Int = 2) {
                self.targetIdentity = ObjectIdentifier(target)
                self.maxDraftSteps = maxDraftSteps
            }

            func makeRequestState() -> any CBv2MTPRequestState { State() }
            func releaseRequestState(_ requestState: any CBv2MTPRequestState) {}
            func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prep() }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
            ) -> (tokens: MLXArray, hidden: MLXArray) {
                (tokens, hidden)
            }
            func observeCommittedTarget(
                _ observation: CBv2MTPCommittedTargetObservation,
                requestState: any CBv2MTPRequestState
            ) {
                let s = requestState as! State
                s.committedInputCount += observation.tokens.dim(1)
            }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
                requestState: any CBv2MTPRequestState
            ) -> (tokens: MLXArray, hidden: MLXArray) {
                let b = tokens.dim(0)
                let next = ((tokens.asType(.int32) + Int32(1)) % Int32(32)).reshaped([b])
                let s = requestState as! State
                s.stagedInputCount += 1
                return (next, hidden)
            }
            func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] { [] }
            func finalizeRound(
                requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
                committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
            ) {
                let s = requestState as! State
                s.committedInputCount += confirmedInputTokens
                s.stagedInputCount = 0
            }
            func discardRound(requestState: any CBv2MTPRequestState) {
                (requestState as! State).stagedInputCount = 0
            }
            func roundUsesCopiedDrafts(_ requestState: any CBv2MTPRequestState) -> Bool {
                lock.withLock { copiedChecks += 1 }
                return false
            }
        }

        /// P1-1: Sibling `CBv2MTPRequestStatefulDrafter` with `fixedDraftTokens != nil` and
        /// `POST_VERIFY_OVERLAP=1` must stay on the standard finalize path (never captured by
        /// Inkling2's single-row deferred fast path).
        @Test func siblingStatefulDrafterIsNeverCapturedByDeferredFastPath() async throws {
            let kinds: [CBv2LayerKind] = [
                CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)
            ]
            let prompt = [1, 4, 7, 11, 15, 2]
            let maxTokens = 10

            func run(withDrafter: Bool) async throws -> ([Int], Int, Int) {
                let target = SiblingTreeTestTarget()
                let spy: SiblingStatefulSpyDrafter? =
                    withDrafter ? SiblingStatefulSpyDrafter(target: target, maxDraftSteps: 2) : nil
                let paged = try PagedKVBackend(
                    layerKinds: kinds,
                    config: .init(
                        capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 32,
                        nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20))
                let caches = paged.makeLayerCaches()
                let cfg =
                    spy == nil
                    ? CBv2MTPConfig()
                    : CBv2MTPConfig(
                        enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 4,
                        fixedDraftTokens: 2, verificationMode: .rectangularExact)
                let engine = EngineV2(
                    model: target, layerKinds: kinds, backend: paged,
                    cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                        prefillChunkSize: 16, maxWaiting: 8, enablePrefixCache: false),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: spy, mtpConfig: cfg)
                let stream = try engine.submit(
                    .init(
                        id: .init(1), promptTokens: prompt, sampling: .init(temperature: 0),
                        maxTokens: maxTokens, prefixCacheEnabled: false))
                let result = try await cbv2CollectFinished(
                    stream, timeoutSeconds: 60, expectedTokens: maxTokens)
                return (
                    result.tokens, spy?.roundUsesCopiedDraftsCalls ?? 0,
                    engine.mtpMetricsSnapshot()?.rounds ?? 0
                )
            }

            let (baseline, _, _) = try await run(withDrafter: false)
            let (siblingTokens, copiedChecks, mtpRounds) =
                try await Self.withInkling2TaskLocals(overlap: true) {
                    try await run(withDrafter: true)
                }
            #expect(siblingTokens == baseline)
            #expect(mtpRounds > 0, "MTP rounds must execute to validate standard finalize")
            #expect(
                copiedChecks > 0,
                "Sibling CBv2MTPRequestStatefulDrafter must run standard finalize (roundUsesCopiedDrafts called)"
            )
        }

        /// Spy target that wraps `SiblingTreeTestTarget` and records every non-nil binding of
        /// `CBv2MTPSiblingVerifyFlag.current` and `CBv2MTPVerificationRowLimit.current`.
        private final class FailClosedSpyTarget: CBv2RecurrentMTPSteppableModel,
            CBv2MTPDynamicTreeVerifying, @unchecked Sendable
        {
            private let inner = SiblingTreeTestTarget()
            private let lock = NSLock()
            private var siblingBindings = 0
            private var rowLimitBindings = 0

            var observedSiblingBindings: Int { lock.withLock { siblingBindings } }
            var observedRowLimitBindings: Int { lock.withLock { rowLimitBindings } }

            var cbv2Capabilities: CBv2ModelCapabilities { inner.cbv2Capabilities }
            var recurrentStateSpec: CBv2RecurrentStateSpec? { inner.recurrentStateSpec }
            var mtpCaptureLayers: CBv2MTPCaptureLayers? { inner.mtpCaptureLayers }
            var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }
            var supportsRequestStatefulMTP: Bool { true }
            var supportsCapturedVerifyWindow: Bool { true }

            func supportsDynamicTreeVerify(rows: Int) -> Bool {
                inner.supportsDynamicTreeVerify(rows: rows)
            }

            private func recordBindings() {
                if CBv2MTPSiblingVerifyFlag.current != nil {
                    lock.withLock { siblingBindings += 1 }
                }
                if CBv2MTPVerificationRowLimit.current != nil {
                    lock.withLock { rowLimitBindings += 1 }
                }
            }

            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                inner.forward(tokens: tokens, caches: caches)
            }

            func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
                -> (logits: MLXArray, lastHidden: MLXArray)
            {
                recordBindings()
                return inner.forwardWithHidden(tokens: tokens, caches: caches)
            }

            func forward(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation]
            ) -> MLXArray {
                recordBindings()
                return inner.forward(tokens: tokens, caches: caches, recurrentState: recurrentState)
            }

            func forwardWithHidden(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
            ) -> (logits: MLXArray, lastHidden: MLXArray) {
                recordBindings()
                return inner.forwardWithHidden(
                    tokens: tokens, caches: caches, recurrentState: recurrentState,
                    positionIds: positionIds)
            }

            func forwardWithHiddenCaptured(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
            ) -> (logits: MLXArray, lastHidden: MLXArray) {
                recordBindings()
                return inner.forwardWithHiddenCaptured(
                    tokens: tokens, caches: caches, recurrentState: recurrentState,
                    positionIds: positionIds)
            }
        }

        /// Block drafter advertising both sibling flag and row-limit providers so we can prove
        /// `EngineLoopV2+MTPExecution` fails closed on penalties, non-greedy, bias, and constraints.
        private final class FailClosedGuardDrafter: CBv2MTPBatchedBlockDrafter,
            CBv2MTPSiblingFlagProvider, CBv2MTPVerificationRowLimitProvider, @unchecked Sendable
        {
            private final class State: CBv2MTPRequestState, @unchecked Sendable {
                var committedInputCount = 0
                var stagedInputCount = 0
                var siblingFlag: MLXArray?
                var rowLimit: MLXArray?
            }
            private final class Prep: CBv2MTPPreparedCapture {}

            let targetIdentity: ObjectIdentifier
            var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
            let maxDraftSteps = 3
            let hiddenCaptureLayerIndex = 0
            let requiredVerificationMode: CBv2MTPVerificationMode? = .rectangularExact
            let commitsAcceptedPrefixPerRow = true
            let observesPromptTokens = false
            var supportsTargetPrefixAcceptance: Bool { true }

            init(target: AnyObject) {
                self.targetIdentity = ObjectIdentifier(target)
            }

            func makeRequestState() -> any CBv2MTPRequestState { State() }
            func releaseRequestState(_ requestState: any CBv2MTPRequestState) {}
            func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prep() }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
            ) -> (tokens: MLXArray, hidden: MLXArray) { preconditionFailure("block drafter") }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
                requestState: any CBv2MTPRequestState
            ) -> (tokens: MLXArray, hidden: MLXArray) { preconditionFailure("block drafter") }
            func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] { [] }
            func observeCommittedTarget(
                _ observation: CBv2MTPCommittedTargetObservation,
                requestState: any CBv2MTPRequestState
            ) {
                (requestState as! State).committedInputCount += observation.tokens.dim(1)
            }

            func draftBlock(
                tokens: [MLXArray], hidden: [MLXArray],
                requestStates: [any CBv2MTPRequestState], depth: Int
            ) -> MLXArray {
                let s = requestStates[0] as! State
                s.siblingFlag = MLXArray([Int32(1)])
                s.rowLimit = MLXArray([Int32(2)])
                s.stagedInputCount = depth
                return MLXArray((0 ..< depth).map { Int32(2 + $0) }, [1, depth])
            }

            func finalizeRound(
                requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
                committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
            ) {
                let s = requestState as! State
                s.committedInputCount += confirmedInputTokens
                s.stagedInputCount = 0
                s.siblingFlag = nil
                s.rowLimit = nil
            }

            func discardRound(requestState: any CBv2MTPRequestState) {
                let s = requestState as! State
                s.stagedInputCount = 0
                s.siblingFlag = nil
                s.rowLimit = nil
            }

            func verificationSiblingFlag(for requestState: any CBv2MTPRequestState) -> MLXArray? {
                (requestState as? State)?.siblingFlag
            }

            func verificationRowLimit(for requestState: any CBv2MTPRequestState) -> MLXArray? {
                (requestState as? State)?.rowLimit
            }
        }

        private final class EvenTokensConstraint: CBv2TokenConstraint, @unchecked Sendable {
            let mode: CBv2TokenConstraintMode = .required
            let initialState = 0
            let maxTokens: Int
            let fallbackTokenID = 0
            private let allowed = stride(from: 0, to: 32, by: 2).map { $0 }

            init(maxTokens: Int) { self.maxTokens = maxTokens }
            func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] { allowed }
            func nextState(state: Int, tokenID: Int) -> Int? {
                (tokenID >= 0 && tokenID < 32 && tokenID % 2 == 0) ? 0 : nil
            }
            func maskCacheKey(state: Int, remainingTokens: Int) -> Int? { 0 }
        }

        /// P1-2 & P1-3: `siblingFlag` and `rowLimit` MUST fail closed on sampling penalties,
        /// non-greedy temperature (`coupledProposals: false`), `logitBias`, and `tokenConstraint`,
        /// while remaining active for clean greedy requests.
        @Test func siblingFlagAndRowLimitFailClosedOnPenaltiesNonGreedyBiasAndConstraints()
            async throws
        {
            let kinds: [CBv2LayerKind] = [
                CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)
            ]
            let prompt = [1, 4, 7, 11, 15, 2]
            let maxTokens = 8

            func run(
                sampling: CBv2SamplingParams, constraint: (any CBv2TokenConstraint)? = nil,
                withDrafter: Bool
            ) async throws -> (
                tokens: [Int], siblingBindings: Int, rowLimitBindings: Int, draftedTokens: Int
            ) {
                let target = FailClosedSpyTarget()
                let drafter: (any CBv2MTPDrafter)? =
                    withDrafter ? FailClosedGuardDrafter(target: target) : nil
                let paged = try PagedKVBackend(
                    layerKinds: kinds,
                    config: .init(
                        capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 32,
                        nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20))
                let caches = paged.makeLayerCaches()
                let cfg =
                    drafter == nil
                    ? CBv2MTPConfig()
                    : CBv2MTPConfig(
                        enabled: true, maxDraftTokens: 3, maxSpeculativeBatch: 4,
                        fixedDraftTokens: 3, verificationMode: .rectangularExact,
                        constrainedSpeculation: true, penaltySpeculation: true,
                        repetitionPenaltySpeculation: true, coupledProposals: false,
                        logitBiasSpeculation: true)
                let engine = EngineV2(
                    model: target, layerKinds: kinds, backend: paged,
                    cacheProvider: CBv2LayerCacheBank(caches: caches),
                    sampler: CBv2DefaultSampler(),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                        prefillChunkSize: 16, maxWaiting: 8, enablePrefixCache: false),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: drafter, mtpConfig: cfg)
                let stream = try engine.submit(
                    .init(
                        id: .init(1), promptTokens: prompt, sampling: sampling,
                        maxTokens: maxTokens, prefixCacheEnabled: false,
                        tokenConstraint: constraint))
                let result = try await cbv2CollectFinished(
                    stream, timeoutSeconds: 60, expectedTokens: maxTokens)
                return (
                    tokens: result.tokens,
                    siblingBindings: target.observedSiblingBindings,
                    rowLimitBindings: target.observedRowLimitBindings,
                    draftedTokens: engine.mtpMetricsSnapshot()?.draftedTokens ?? 0
                )
            }

            try await Self.withInkling2TaskLocals(
                siblingVerify: true, rowSkip: true, partitionTarget: 0
            ) {
                // Positive control: clean greedy request DOES bind both siblingFlag & rowLimit.
                let cleanGreedy = try await run(
                    sampling: .init(temperature: 0), withDrafter: true)
                #expect(cleanGreedy.siblingBindings > 0)
                #expect(cleanGreedy.rowLimitBindings > 0)
                #expect(cleanGreedy.draftedTokens > 0)

                // 1. Greedy + penalties (P1-2 & P1-3).
                let penaltySampling = CBv2SamplingParams(
                    temperature: 0, repetitionPenalty: 1.35, presencePenalty: 0.5)
                let penaltyBase = try await run(sampling: penaltySampling, withDrafter: false)
                let penaltyMTP = try await run(sampling: penaltySampling, withDrafter: true)
                #expect(penaltyMTP.tokens == penaltyBase.tokens)
                #expect(penaltyMTP.draftedTokens > 0)
                #expect(penaltyMTP.siblingBindings == 0)
                #expect(penaltyMTP.rowLimitBindings == 0)

                // 2. Non-greedy temperature with coupledProposals: false (P1-3).
                let stochasticSampling = CBv2SamplingParams(temperature: 0.8, seed: 42)
                let stochasticBase = try await run(
                    sampling: stochasticSampling, withDrafter: false)
                let stochasticMTP = try await run(
                    sampling: stochasticSampling, withDrafter: true)
                #expect(stochasticMTP.tokens == stochasticBase.tokens)
                #expect(stochasticMTP.draftedTokens > 0)
                #expect(stochasticMTP.siblingBindings == 0)
                #expect(stochasticMTP.rowLimitBindings == 0)

                // 3. Greedy + logitBias (P1-2 & P1-3).
                let biasSampling = CBv2SamplingParams(temperature: 0, logitBias: [5: 4.0])
                let biasBase = try await run(sampling: biasSampling, withDrafter: false)
                let biasMTP = try await run(sampling: biasSampling, withDrafter: true)
                #expect(biasMTP.tokens == biasBase.tokens)
                #expect(biasMTP.draftedTokens > 0)
                #expect(biasMTP.siblingBindings == 0)
                #expect(biasMTP.rowLimitBindings == 0)

                // 4. Greedy + tokenConstraint (P1-2 & P1-3).
                let constraintBase = try await run(
                    sampling: .init(temperature: 0),
                    constraint: EvenTokensConstraint(maxTokens: maxTokens),
                    withDrafter: false)
                let constraintMTP = try await run(
                    sampling: .init(temperature: 0),
                    constraint: EvenTokensConstraint(maxTokens: maxTokens),
                    withDrafter: true)
                #expect(constraintMTP.tokens == constraintBase.tokens)
                #expect(constraintMTP.draftedTokens > 0)
                #expect(constraintMTP.siblingBindings == 0)
                #expect(constraintMTP.rowLimitBindings == 0)
            }
        }

        /// Certified-token-capable MTP target that records whether `CBv2CertifiedTokenRequest.current`
        /// was non-nil on prefill.
        private final class CertifiedPrefillSpyTarget: CBv2RecurrentMTPSteppableModel,
            CBv2CertifiedTokenModel, @unchecked Sendable
        {
            private let inner = SiblingTreeTestTarget()
            private let lock = NSLock()
            private var certifiedPrefillCalls = 0

            var observedCertifiedPrefillCalls: Int { lock.withLock { certifiedPrefillCalls } }

            var cbv2Capabilities: CBv2ModelCapabilities { inner.cbv2Capabilities }
            var recurrentStateSpec: CBv2RecurrentStateSpec? { inner.recurrentStateSpec }
            var mtpCaptureLayers: CBv2MTPCaptureLayers? { inner.mtpCaptureLayers }
            var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(self) }
            var supportsRequestStatefulMTP: Bool { true }
            var supportsCapturedVerifyWindow: Bool { true }
            var cbv2SupportsCertifiedTokens: Bool { true }
            var cbv2SupportsPrefillCertifiedTokens: Bool { true }
            var cbv2CertifiedVocabularySize: Int { 32 }

            private func recordPrefillIfNeeded(_ tokens: MLXArray) {
                if tokens.dim(1) > 1, CBv2CertifiedTokenRequest.current != nil {
                    lock.withLock { certifiedPrefillCalls += 1 }
                }
            }

            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                recordPrefillIfNeeded(tokens)
                return inner.forward(tokens: tokens, caches: caches)
            }

            func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
                -> (logits: MLXArray, lastHidden: MLXArray)
            {
                recordPrefillIfNeeded(tokens)
                return inner.forwardWithHidden(tokens: tokens, caches: caches)
            }

            func forward(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation]
            ) -> MLXArray {
                recordPrefillIfNeeded(tokens)
                return inner.forward(tokens: tokens, caches: caches, recurrentState: recurrentState)
            }

            func forwardWithHidden(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
            ) -> (logits: MLXArray, lastHidden: MLXArray) {
                recordPrefillIfNeeded(tokens)
                return inner.forwardWithHidden(
                    tokens: tokens, caches: caches, recurrentState: recurrentState,
                    positionIds: positionIds)
            }

            func forwardWithHiddenCaptured(
                tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
            ) -> (logits: MLXArray, lastHidden: MLXArray) {
                recordPrefillIfNeeded(tokens)
                return inner.forwardWithHiddenCaptured(
                    tokens: tokens, caches: caches, recurrentState: recurrentState,
                    positionIds: positionIds)
            }
        }

        /// P1-4: MTP prefill MUST skip certified-token shortcut when `reasoningBudget != nil`
        /// (matching `EngineLoopV2.prefillCertifiedTokenRequest`).
        @Test func mtpPrefillSkipsCertifiedTokensWhenReasoningBudgetIsActive() async throws {
            let kinds: [CBv2LayerKind] = [
                CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)
            ]
            let prompt = [1, 4, 7, 11, 15, 2]
            let budget = try CBv2ReasoningBudget(
                maximumTokens: 3, openTokenID: 28, closeTokenID: 29, startsInsideThought: true)

            func run(reasoningBudget: CBv2ReasoningBudget?) async throws -> Int {
                let target = CertifiedPrefillSpyTarget()
                let drafter = SiblingStatefulSpyDrafter(target: target, maxDraftSteps: 2)
                let paged = try PagedKVBackend(
                    layerKinds: kinds,
                    config: .init(
                        capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 32,
                        nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20))
                let caches = paged.makeLayerCaches()
                let engine = EngineV2(
                    model: target, layerKinds: kinds, backend: paged,
                    cacheProvider: CBv2LayerCacheBank(caches: caches),
                    sampler: CBv2DefaultSampler(),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                        prefillChunkSize: 16, maxWaiting: 8, enablePrefixCache: false),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: drafter,
                    mtpConfig: CBv2MTPConfig(
                        enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 4,
                        fixedDraftTokens: 2, verificationMode: .rectangularExact),
                    reasoningBudgetsEnabled: true)
                var request = CBv2Request(
                    id: .init(1), promptTokens: prompt, sampling: .init(temperature: 0),
                    maxTokens: 6, prefixCacheEnabled: false)
                request.reasoningBudget = reasoningBudget
                let stream = try engine.submit(request)
                _ = try await cbv2CollectFinished(stream, timeoutSeconds: 60, expectedTokens: 6)
                return target.observedCertifiedPrefillCalls
            }

            let withBudget = try await run(reasoningBudget: budget)
            let withoutBudget = try await run(reasoningBudget: nil)
            #expect(withBudget == 0, "reasoningBudget != nil must disable certified token prefill")
            #expect(
                withoutBudget > 0, "clean greedy MTP prefill should use certified token request")
        }

        /// Scripted drafter for real `Inkling2Model` that forces sibling hits (`flag=1` root-fork
        /// and `flag=2` depth-1 fork) against the target's known greedy baseline sequence.
        private final class ForcedInkling2SiblingDrafter: CBv2MTPBatchedBlockDrafter,
            CBv2MTPSiblingFlagProvider, @unchecked Sendable
        {
            private final class State: CBv2MTPRequestState, @unchecked Sendable {
                var committedInputCount = 0
                var stagedInputCount = 0
                var emittedCount = 1  // prefill emits baseline[0] before first draft round
                var flag: MLXArray?
            }
            private final class Prep: CBv2MTPPreparedCapture {}

            let targetIdentity: ObjectIdentifier
            var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
            let maxDraftSteps: Int
            let hiddenCaptureLayerIndex = 0
            let requiredVerificationMode: CBv2MTPVerificationMode? = .rectangularExact
            let commitsAcceptedPrefixPerRow = true
            let observesPromptTokens = false
            var supportsOrdinaryDecodeHistory: Bool { true }
            private let baseline: [Int]
            private let vocab: Int
            private let forkMode: Int32

            init(target: AnyObject, baseline: [Int], vocab: Int, depth: Int, forkMode: Int32) {
                self.targetIdentity = ObjectIdentifier(target)
                self.baseline = baseline
                self.vocab = vocab
                self.maxDraftSteps = depth
                self.forkMode = forkMode
            }

            func makeRequestState() -> any CBv2MTPRequestState { State() }
            func releaseRequestState(_ requestState: any CBv2MTPRequestState) {}
            func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prep() }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
            ) -> (tokens: MLXArray, hidden: MLXArray) { preconditionFailure("block drafter") }
            func draftStep(
                tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
                requestState: any CBv2MTPRequestState
            ) -> (tokens: MLXArray, hidden: MLXArray) { preconditionFailure("block drafter") }
            func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] { [] }
            func observeCommittedTarget(
                _ observation: CBv2MTPCommittedTargetObservation,
                requestState: any CBv2MTPRequestState
            ) {
                let s = requestState as! State
                s.committedInputCount += observation.tokens.dim(1)
                if s.emittedCount == 0 {
                    s.emittedCount = 1  // prefill sampled token 0
                }
            }

            func draftBlock(
                tokens: [MLXArray], hidden: [MLXArray],
                requestStates: [any CBv2MTPRequestState], depth: Int
            ) -> MLXArray {
                let s = requestStates[0] as! State
                let pos = s.emittedCount
                let t0 = pos < baseline.count ? baseline[pos] : 0
                let t1 = (pos + 1) < baseline.count ? baseline[pos + 1] : 0
                let wrong0 = (t0 + 1) % vocab
                let wrong1 = (t1 + 1) % vocab
                let drafts: [Int32]
                let f: Int32
                if depth == 1 {
                    drafts = [Int32(t0)]
                    f = 0
                } else if depth == 2 {
                    drafts = [Int32(wrong0), Int32(t0)]
                    f = 1
                } else if forkMode == 1 {
                    drafts = [Int32(wrong0), Int32(wrong1), Int32(t0)]
                    f = 1
                } else {
                    drafts = [Int32(t0), Int32(wrong1), Int32(t1)]
                    f = 2
                }
                let flagVal = Inkling2SiblingVerify.enabled ? f : 0
                s.flag = MLXArray([flagVal])
                s.stagedInputCount = depth
                return MLXArray(drafts, [1, depth])
            }

            func finalizeRound(
                requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
                committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
            ) {
                let s = requestState as! State
                s.committedInputCount += confirmedInputTokens
                s.stagedInputCount = 0
                s.emittedCount += confirmedInputTokens
                s.flag = nil
            }

            func discardRound(requestState: any CBv2MTPRequestState) {
                let s = requestState as! State
                s.stagedInputCount = 0
                s.flag = nil
            }

            func verificationSiblingFlag(for requestState: any CBv2MTPRequestState) -> MLXArray? {
                (requestState as? State)?.flag
            }
        }

        /// P2-4.1: End-to-end real `Inkling2Model` (`Inkling2KernelsLayer` + `Inkling2PagedAttention`
        /// + `Inkling2BytesCertified`) with forced sibling `flag=1` (W=3, W=4 root-fork) and
        /// `flag=2` (W=4 depth-1 fork), verifying exact token parity and strictly higher acceptance.
        @Test(arguments: [
            (depth: 2, forkMode: Int32(1)),
            (depth: 3, forkMode: Int32(1)),
            (depth: 3, forkMode: Int32(2)),
        ])
        func realInkling2ModelSiblingVerificationPromotesBranchWithExactParity(
            depth: Int, forkMode: Int32
        ) async throws {
            let target = try Self.makeSyntheticInkling2Target(dtype: .bfloat16)
            let prompt = [2, 7, 13, 19, 5, 11, 17, 23, 3, 9]
            let maxTokens = 12
            let vocab = target.configuration.text.vocabularySize

            let baseline = try await Self.withInkling2TaskLocals(partitionTarget: 0) {
                try await Self.runRequests(
                    try Self.makeEngine(target, drafter: nil, rows: 1),
                    prompts: [prompt], tokens: maxTokens)[0]
            }

            func runForced(enabled: Bool) async throws -> (tokens: [Int], accepted: Int) {
                try await Self.withInkling2TaskLocals(siblingVerify: enabled, partitionTarget: 0) {
                    let adapter = CBv2SteppableLanguageModelAdapter(target)
                    let drafter = ForcedInkling2SiblingDrafter(
                        target: target, baseline: baseline, vocab: vocab,
                        depth: depth, forkMode: forkMode)
                    let kinds = target.cbv2LayerKinds
                    let types = Array(repeating: DType.bfloat16, count: kinds.count)
                    let paged = try PagedKVBackend(
                        layerKinds: kinds,
                        config: .init(
                            capacityBytes: 16 << 20, dtype: .bfloat16, maxPrefillChunk: 64,
                            nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20,
                            layerDTypes: types))
                    let storage = paged.makeLayerCaches()
                    let caches = target.newCacheV2 { index, _ in storage[index] }
                    let engine = EngineV2(
                        model: adapter, layerKinds: kinds, backend: paged,
                        cacheProvider: CBv2LayerCacheBank(caches: caches),
                        sampler: CBv2GreedySampler(),
                        schedulerConfig: .init(
                            maxConcurrentRequests: 2, maxBatchedTokensPerStep: 128,
                            prefillChunkSize: 64, maxWaiting: 4, enablePrefixCache: false),
                        admissionConfig: .init(watermarkFraction: 0),
                        mtpDrafter: drafter,
                        mtpConfig: CBv2MTPConfig(
                            enabled: true, maxDraftTokens: depth, maxSpeculativeBatch: 2,
                            fixedDraftTokens: depth, verificationMode: .rectangularExact))
                    let stream = try engine.submit(
                        .init(
                            id: .init(1), promptTokens: prompt, sampling: .init(temperature: 0),
                            maxTokens: maxTokens, prefixCacheEnabled: false))
                    let result = try await cbv2CollectFinished(
                        stream, timeoutSeconds: 60, expectedTokens: maxTokens)
                    return (result.tokens, engine.mtpMetricsSnapshot()?.acceptedTokens ?? 0)
                }
            }

            let forked = try await runForced(enabled: true)
            let rolledBack = try await runForced(enabled: false)
            #expect(
                forked.tokens == baseline,
                "Real Inkling2Model depth=\(depth) flag=\(forkMode) sibling tokens must equal baseline"
            )
            #expect(rolledBack.tokens == baseline)
            #expect(
                forked.accepted > rolledBack.accepted,
                "Real Inkling2Model depth=\(depth) flag=\(forkMode) must accept more tokens (\(forked.accepted) vs \(rolledBack.accepted))"
            )
        }

        /// P2-4.2: Sibling promotion with terminal truncation (`maxTokens` and `stopTokens`
        /// landing on `siblingAt`) with `enablePrefixCache: true` and follow-up cache-hit request.
        @Test func siblingPromotionWithTruncationAndPrefixCacheMatchesBaseline() async throws {
            let kinds: [CBv2LayerKind] = [
                CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)
            ]
            let prompt = [1, 4, 7, 11, 15, 2, 6, 10, 14, 18, 22, 26, 3, 8, 12, 16]

            func runPair(
                depth: Int, forkMode: Int32, firstMaxTokens: Int, stopTokens: Set<Int>,
                withDrafter: Bool
            ) async throws -> ([Int], [Int]) {
                let target = SiblingTreeTestTarget()
                let drafter: (any CBv2MTPDrafter)? =
                    withDrafter
                    ? SiblingTreeTestDrafter(target: target, depth: depth, forkMode: forkMode)
                    : nil
                let paged = try PagedKVBackend(
                    layerKinds: kinds,
                    config: .init(
                        capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 32,
                        nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20))
                let caches = paged.makeLayerCaches()
                let cfg =
                    drafter == nil
                    ? CBv2MTPConfig()
                    : CBv2MTPConfig(
                        enabled: true, maxDraftTokens: depth, maxSpeculativeBatch: 4,
                        fixedDraftTokens: depth, verificationMode: .rectangularExact)
                let engine = EngineV2(
                    model: target, layerKinds: kinds, backend: paged,
                    cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                        prefillChunkSize: 32, maxWaiting: 8, enablePrefixCache: true),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: drafter, mtpConfig: cfg)

                let s1 = try engine.submit(
                    .init(
                        id: .init(1), promptTokens: prompt, sampling: .init(temperature: 0),
                        maxTokens: firstMaxTokens, stopTokens: stopTokens,
                        prefixCacheEnabled: true))
                let r1 = try await cbv2CollectFinished(s1, timeoutSeconds: 60)

                // Second request shares prompt prefix (hits resident prefix cache after
                // sibling promotion + `synchronizeWriteFences` + terminal rollback).
                let s2 = try engine.submit(
                    .init(
                        id: .init(2), promptTokens: prompt, sampling: .init(temperature: 0),
                        maxTokens: 10, prefixCacheEnabled: true))
                let r2 = try await cbv2CollectFinished(s2, timeoutSeconds: 60, expectedTokens: 10)
                return (r1.tokens, r2.tokens)
            }

            try await Self.withInkling2TaskLocals(siblingVerify: true, partitionTarget: 0) {
                // Case A: `maxTokens = 2` truncates right on `siblingAt = 1` (W=3 root-fork).
                let (baseA1, baseA2) = try await runPair(
                    depth: 2, forkMode: 1, firstMaxTokens: 2, stopTokens: [], withDrafter: false)
                let (forkA1, forkA2) = try await runPair(
                    depth: 2, forkMode: 1, firstMaxTokens: 2, stopTokens: [], withDrafter: true)
                #expect(forkA1 == baseA1)
                #expect(forkA2 == baseA2)

                // Case B: `stopTokens` lands right on the sibling token (W=4 depth-1 fork).
                let siblingStopToken = try #require(baseA2.count > 2 ? baseA2[2] : nil)
                let (baseB1, baseB2) = try await runPair(
                    depth: 3, forkMode: 2, firstMaxTokens: 10, stopTokens: [siblingStopToken],
                    withDrafter: false)
                let (forkB1, forkB2) = try await runPair(
                    depth: 3, forkMode: 2, firstMaxTokens: 10, stopTokens: [siblingStopToken],
                    withDrafter: true)
                #expect(forkB1 == baseB1)
                #expect(forkB2 == baseB2)
            }
        }

        /// P2-4.4: `Inkling2CertifiedHead.greedy` parity with `draftTokens`, `allowL2RAbort`,
        /// `disableL2RFlag`, and `liveRows` vs full FP32 `hidden @ weight^T` argmax.
        @Test func certifiedHeadGreedyDraftL2RDisableFlagAndLiveRowsExactParity() throws {
            let vocab = 256
            let hidden = 256
            let weight = (MLXRandom.normal([vocab, hidden], key: MLXRandom.key(2026)) * 0.2)
                .asType(.bfloat16)
            let h4 = (MLXRandom.normal([4, hidden], key: MLXRandom.key(2027)) * 0.5)
                .asType(.bfloat16)
            eval(weight, h4)

            let exactTokens = matmul(h4.asType(.float32), weight.asType(.float32).transposed())
                .argMax(axis: -1)
                .asType(.int32)
            eval(exactTokens)
            let expected = exactTokens.asArray(Int32.self)

            let head = try Inkling2CertifiedHead(weight: weight, softcap: { $0 })
            let matchingDrafts = MLXArray([expected[0], expected[1], expected[2]])
            let mismatchingDrafts = MLXArray([
                (expected[0] + 1) % Int32(vocab), expected[1], expected[2],
            ])
            let flagOff = MLXArray([Int32(0)])
            let flagOn = MLXArray([Int32(1)])
            let live2 = MLXArray([Int32(2)])
            eval(matchingDrafts, mismatchingDrafts, flagOff, flagOn, live2)

            // 1. Matching drafts + L2R abort enabled (disableL2RFlag = 0): all 4 rows exact.
            let selMatch = head.greedy(
                h4, draftTokens: matchingDrafts, allowL2RAbort: true, disableL2RFlag: flagOff)
            eval(selMatch.tokens)
            #expect(selMatch.tokens.asArray(Int32.self) == expected)

            // 2. Mismatching draft at row 0 + sibling disableL2RFlag = 1: all 4 rows still exact.
            let selSib = head.greedy(
                h4, draftTokens: mismatchingDrafts, allowL2RAbort: true, disableL2RFlag: flagOn)
            eval(selSib.tokens)
            #expect(selSib.tokens.asArray(Int32.self) == expected)

            // 3. Dynamic row-skip (`liveRows = 2`): rows 0..<2 bit-exact, skipped rows do not corrupt.
            let selLive2 = head.greedy(
                h4, liveRows: live2, draftTokens: matchingDrafts, allowL2RAbort: true,
                disableL2RFlag: flagOff)
            eval(selLive2.tokens)
            let gotLive2 = selLive2.tokens.asArray(Int32.self)
            #expect(Array(gotLive2.prefix(2)) == Array(expected.prefix(2)))
        }

        /// P1-4: `Inkling2DSparkModel.update(parameters:)` must invalidate cached derived
        /// quantized weights (`derivedLayers`, `rnnStateQ8`, `rnnContextQ8`, `kvCtxAll*`,
        /// `fuseAlphaRows`, `launchCache`) so re-evaluating after weight mutation serves
        /// updated outputs rather than stale derived tensors.
        @Test func dsparkUpdateParametersInvalidatesDerivedQuantizedWeightsOnGPU() throws {
            let configuration = Inkling2DSparkConfiguration(
                hiddenSize: 256, numHiddenLayers: 2, numAttentionHeads: 4, numKeyValueHeads: 2,
                headDim: 64, intermediateSize: 256, localLayerIds: [0], slidingWindowSize: 16,
                blockSize: 8, markovRank: 32, targetLayerIds: [1, 4], vocabularySize: 60,
                paddedVocabularySize: 64, finalLogitSoftcapping: 30, targetLayerVisits: 4)
            try configuration.validate()
            let model = Inkling2DSparkModel(configuration)
            SyntheticModel.randomize(model, seed: 303)
            _ = model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(model)

            try Inkling2DSparkModel.$dsparkBitsOverride.withValue(4) {
                try Inkling2DSparkModel.$fusedKernelsOverride.withValue(true) {
                    try Inkling2DSparkModel.$contextQ8Override.withValue(true) {
                        try Inkling2DSparkModel.$gruQ8Override.withValue(true) {
                            model.prepareDerivedWeights()
                            #expect(model.fuseAlpha != nil)

                            let features = MLXRandom.normal(
                                [2, configuration.featureCount * 256], key: MLXRandom.key(81)
                            ).asType(.bfloat16)
                            let before = model.mixFeatures(
                                features, row: 0, weight: model.layers[0].featureNorm.weight)
                            eval(before)

                            let flippedFuse = (-model.fuseWeight).asType(.bfloat16)
                            eval(flippedFuse)
                            _ = try model.update(
                                parameters: ModuleParameters.unflattened([
                                    ("fuse_weight", flippedFuse)
                                ]),
                                verify: .none)
                            #expect(model.fuseAlpha == nil)

                            model.prepareDerivedWeights()
                            let after = model.mixFeatures(
                                features, row: 0, weight: model.layers[0].featureNorm.weight)
                            eval(after)
                            let diff = abs(before.asType(.float32) - after.asType(.float32))
                                .max()
                                .item(Float.self)
                            #expect(
                                diff > 1e-3,
                                "Updated fuse_weight must not be served from stale derived fuseAlpha"
                            )
                        }
                    }
                }
            }
        }

        // MARK: 6. PR #600 review regressions (paged8/bucketed fail-closed, gauges, overlap/defer)

        /// Blocker 1: Real `Inkling2Model` sibling verification MUST fail closed cleanly (exact
        /// baseline parity, no wrong-context KV promotion, no attention trap) both when
        /// `DARKBLOOM_INKLING2_PAGED8=0` (`paged8Override = false`) and when a row spans > 16
        /// segments so `PagedLayerCache` dispatches `.segmentBuckets` (classic psub 1/2 kernels).
        @Test func realInkling2ModelSiblingVerificationFailsClosedOnPaged8OffAndForcedBucketing()
            async throws
        {
            let target = try Self.makeSyntheticInkling2Target(dtype: .bfloat16)
            let vocab = target.configuration.text.vocabularySize
            let maxTokens = 8

            // Case A: DARKBLOOM_INKLING2_PAGED8=0 -> classic kernels ignore rowInfo[7] -> sibling
            // gate fails closed cleanly with exact baseline parity.
            let shortPrompt = [2, 7, 13, 19, 5, 11, 17, 23, 3, 9]
            let baselineShort = try await Self.withInkling2TaskLocals(
                paged8: false, partitionTarget: 0
            ) {
                try await Self.runRequests(
                    try Self.makeEngine(target, drafter: nil, rows: 1),
                    prompts: [shortPrompt], tokens: maxTokens)[0]
            }

            for (depth, forkMode) in [(2, Int32(1)), (3, Int32(2))] {
                func runPaged8Off(siblingEnabled: Bool) async throws -> (
                    tokens: [Int], accepted: Int
                ) {
                    try await Self.withInkling2TaskLocals(
                        siblingVerify: siblingEnabled, paged8: false, partitionTarget: 0
                    ) {
                        let adapter = CBv2SteppableLanguageModelAdapter(target)
                        let drafter = ForcedInkling2SiblingDrafter(
                            target: target, baseline: baselineShort, vocab: vocab,
                            depth: depth, forkMode: forkMode)
                        let kinds = target.cbv2LayerKinds
                        let types = Array(repeating: DType.bfloat16, count: kinds.count)
                        let paged = try PagedKVBackend(
                            layerKinds: kinds,
                            config: .init(
                                capacityBytes: 16 << 20, dtype: .bfloat16, maxPrefillChunk: 64,
                                nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20,
                                layerDTypes: types))
                        let storage = paged.makeLayerCaches()
                        let caches = target.newCacheV2 { index, _ in storage[index] }
                        let engine = EngineV2(
                            model: adapter, layerKinds: kinds, backend: paged,
                            cacheProvider: CBv2LayerCacheBank(caches: caches),
                            sampler: CBv2GreedySampler(),
                            schedulerConfig: .init(
                                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 128,
                                prefillChunkSize: 64, maxWaiting: 4, enablePrefixCache: false),
                            admissionConfig: .init(watermarkFraction: 0),
                            mtpDrafter: drafter,
                            mtpConfig: CBv2MTPConfig(
                                enabled: true, maxDraftTokens: depth, maxSpeculativeBatch: 2,
                                fixedDraftTokens: depth, verificationMode: .rectangularExact))
                        let stream = try engine.submit(
                            .init(
                                id: .init(1), promptTokens: shortPrompt,
                                sampling: .init(temperature: 0), maxTokens: maxTokens,
                                prefixCacheEnabled: false))
                        let result = try await cbv2CollectFinished(
                            stream, timeoutSeconds: 60, expectedTokens: maxTokens)
                        return (result.tokens, engine.mtpMetricsSnapshot()?.acceptedTokens ?? 0)
                    }
                }
                let gated = try await runPaged8Off(siblingEnabled: true)
                let control = try await runPaged8Off(siblingEnabled: false)
                #expect(
                    gated.tokens == baselineShort,
                    "paged8=false depth=\(depth) fork=\(forkMode) must match baseline")
                #expect(control.tokens == baselineShort)
                #expect(
                    gated.accepted == control.accepted,
                    "paged8=false must disable sibling verification cleanly (\(gated.accepted) vs \(control.accepted))"
                )
            }

            // Case B: Forced `.segmentBuckets` (> 16 segments).
            // For synthetic target (headDim=64, kvHeads=2, bfloat16, pageSize=16), one page is
            // 2 * 2 * 16 * 64 * 2 = 8,192 B. Using segmentSizeBytes = 8,192 puts 1 page (16 tokens)
            // per segment, so a 272-token prompt spans 17 segments (> modelAttentionMaximumBindings=16),
            // guaranteeing `.segmentBuckets` on full-attention verification steps.
            let longPrompt = (0 ..< 272).map { 1 + (($0 * 7 + 3) % (vocab - 2)) }
            let kinds = target.cbv2LayerKinds
            let types = Array(repeating: DType.bfloat16, count: kinds.count)
            func makeBucketedEngine(drafter: (any CBv2MTPDrafter)?, depth: Int) throws -> EngineV2 {
                let paged = try PagedKVBackend(
                    layerKinds: kinds,
                    config: .init(
                        capacityBytes: 8 << 20, dtype: .bfloat16, maxPrefillChunk: 128,
                        nominalMaxSequenceLength: 512, segmentSizeBytes: 8_192,
                        layerDTypes: types))
                let storage = paged.makeLayerCaches()
                let caches = target.newCacheV2 { index, _ in storage[index] }
                return EngineV2(
                    model: CBv2SteppableLanguageModelAdapter(target), layerKinds: kinds,
                    backend: paged, cacheProvider: CBv2LayerCacheBank(caches: caches),
                    sampler: CBv2GreedySampler(),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 2, maxBatchedTokensPerStep: 256,
                        prefillChunkSize: 128, maxWaiting: 4, enablePrefixCache: false),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: drafter,
                    mtpConfig: drafter == nil
                        ? .init()
                        : CBv2MTPConfig(
                            enabled: true, maxDraftTokens: depth, maxSpeculativeBatch: 2,
                            fixedDraftTokens: depth, verificationMode: .rectangularExact))
            }

            let baselineBucketed = try await Self.withInkling2TaskLocals(
                paged8: true, partitionTarget: 0
            ) {
                try await Self.runRequests(
                    try makeBucketedEngine(drafter: nil, depth: 0),
                    prompts: [longPrompt], tokens: maxTokens)[0]
            }

            func runBucketed(siblingEnabled: Bool) async throws -> (
                tokens: [Int], accepted: Int, buckets: Int
            ) {
                PagedLayerCache.modelAttentionCounters.reset()
                return try await Self.withInkling2TaskLocals(
                    siblingVerify: siblingEnabled, paged8: true, partitionTarget: 0
                ) {
                    let drafter = ForcedInkling2SiblingDrafter(
                        target: target, baseline: baselineBucketed, vocab: vocab,
                        depth: 2, forkMode: 1)
                    let engine = try makeBucketedEngine(drafter: drafter, depth: 2)
                    let stream = try engine.submit(
                        .init(
                            id: .init(1), promptTokens: longPrompt,
                            sampling: .init(temperature: 0), maxTokens: maxTokens,
                            prefixCacheEnabled: false))
                    let result = try await cbv2CollectFinished(
                        stream, timeoutSeconds: 60, expectedTokens: maxTokens)
                    let buckets = PagedLayerCache.modelAttentionCounters.snapshot.buckets
                    return (
                        result.tokens, engine.mtpMetricsSnapshot()?.acceptedTokens ?? 0, buckets
                    )
                }
            }

            let bucketedOn = try await runBucketed(siblingEnabled: true)
            let bucketedOff = try await runBucketed(siblingEnabled: false)
            #expect(
                bucketedOn.buckets > 0,
                "Test must exercise .segmentBuckets on full-attention verification steps")
            #expect(
                bucketedOn.tokens == baselineBucketed,
                "Bucketed sibling-enabled run must match baseline bit-exact")
            #expect(bucketedOff.tokens == baselineBucketed)
            #expect(
                bucketedOn.accepted == bucketedOff.accepted,
                "Bucketed rows (>16 segments) must fail closed for sibling verification (\(bucketedOn.accepted) vs \(bucketedOff.accepted))"
            )
        }

        /// Blocker 2 + NB-3: Single-stream MTP verify steps with default switches MUST publish live
        /// `capacity()` gauges on every step — `stepsExecuted` must strictly advance across
        /// consecutive streamed `.delta` verify events before `.finished` (not only prefill + final).
        @Test func singleStreamMTPVerifyPublishesCapacityGaugesWithDefaultSwitches() async throws {
            let target = try Self.makeSyntheticInkling2Target(dtype: .bfloat16)
            let drafter = try Self.makeSyntheticDSparkDrafter(target: target)
            let prompt = [2, 7, 13, 19, 5, 11, 17, 23, 3, 9]
            let maxTokens = 24

            let deltaSnapshots: [CBv2CapacitySnapshot] = try await Self.withInkling2TaskLocals(
                overlap: false, postVerifySpec: false
            ) {
                let engine = try Self.makeEngine(target, drafter: drafter, rows: 1)
                let stream = try engine.submit(
                    .init(
                        id: .init(1), promptTokens: prompt, sampling: .init(temperature: 0),
                        maxTokens: maxTokens, prefixCacheEnabled: false))
                var deltas: [CBv2CapacitySnapshot] = []
                var generated = 0
                for try await event in stream {
                    switch event {
                    case .delta(_, let tokens, _):
                        generated += tokens.count
                        deltas.append(engine.capacity())
                    case .finished:
                        break
                    }
                }
                #expect(generated == maxTokens)
                return deltas
            }

            let deltaSteps = deltaSnapshots.map(\.stepsExecuted)
            let strictAdvances = zip(deltaSteps, deltaSteps.dropFirst()).filter { $1 > $0 }.count
            #expect(
                deltaSnapshots.count >= 4,
                "Expected >= 4 streamed delta events to observe multiple verify steps (saw \(deltaSnapshots.count))"
            )
            #expect(
                strictAdvances >= 2,
                "capacity().stepsExecuted must strictly advance across consecutive verify deltas (saw \(deltaSteps))"
            )
            #expect(
                deltaSnapshots.contains { $0.kvBytesInUse > 0 && $0.activeTokens > 0 },
                "capacity() must publish live non-zero KV and active-token gauges mid-generation")
        }

        /// Must-fix 1, 2 & 5 (non-tautological):
        /// - On non-native engines (`nativeShutdownState == nil`), step-exit `defer` flush MUST
        ///   execute `pendingMTPPostFinalize` (delivering `emitCommittedTokens` / bookkeeping)
        ///   instead of discarding it via `!nativeCommitHeld`.
        /// - Exercises BOTH production preemption protections directly:
        ///   (a) `makeDeferredMTPPostFinalizeCompletion` skips `refreshProgressLease` once a row
        ///       is preempted / no longer running, and
        ///   (b) `applyPlannedPreemptions` flushes `pendingMTPPostFinalize` BEFORE `handlePreemptions`
        ///       even while the row is still running in `scheduler` + `kvStates`, so `markPreempted`
        ///       is always the final lease write.
        @Test func postVerifyOverlapDeferredFlushSurvivesNonNativeDeferAndPreservesPreemptedLease()
            throws
        {
            final class MinimalSteppableModel: CBv2SteppableModel, @unchecked Sendable {
                func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                    MLXArray.zeros([tokens.dim(0), tokens.dim(1), 8], dtype: .float32)
                }
            }

            let kinds = [CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)]
            let scheduler = SchedulerV2(config: CBv2SchedulerConfig())
            let backend = CBv2SchedMockBackend()
            let loop = EngineLoopV2(
                model: MinimalSteppableModel(),
                layerKinds: kinds,
                backend: backend,
                cacheProvider: CBv2SchedMockCacheProvider(layerKinds: kinds),
                sampler: CBv2GreedySampler(),
                detokenizerFactory: CBv2NullDetokenizerFactory(),
                scheduler: scheduler,
                capacity: nil,
                config: CBv2EngineLoopConfig(),
                gauges: CBv2EngineGauges(kvBytesCapacity: 1 << 20))

            // 1. Non-native step-exit defer executes pending post-finalize work (never discards
            //    `emitCommittedTokens`), while explicit `clearOnly: true` discards cleanly.
            var emitted = 0
            loop.pendingMTPPostFinalize = { emitted += 1 }
            loop.flushPendingMTPPostFinalizeOnStepExit(nativeCommitHeld: false)
            #expect(emitted == 1, "Non-native step defer must run pendingMTPPostFinalize")
            #expect(loop.pendingMTPPostFinalize == nil)

            loop.pendingMTPPostFinalize = { emitted += 1 }
            loop.flushPendingMTPPostFinalize(clearOnly: true)
            #expect(emitted == 1, "Explicit clearOnly: true must discard without running")
            #expect(loop.pendingMTPPostFinalize == nil)

            // 2a. Production `makeDeferredMTPPostFinalizeCompletion` guard: after a row is
            //     preempted (removed from running / kvStates), flushing the REAL production
            //     completion closure must NOT overwrite the rewound 30s prefill lease.
            let id = CBv2RequestID(42)
            let t0 = ContinuousClock().now
            let t6 = t0.advanced(by: .seconds(6))
            let t50 = t0.advanced(by: .seconds(50))
            let t60 = t0.advanced(by: .seconds(60))
            let t85 = t0.advanced(by: .seconds(85))
            func makeDecodedLease() -> CBv2RequestLeaseState {
                var lease = CBv2RequestLeaseState(
                    now: t0,
                    admissionLease: 5,
                    prefillLease: 30,
                    decodeLease: 5,
                    backpressureLease: 5,
                    safety: .seconds(120),
                    computedTokens: 0,
                    generatedTokens: 0)
                lease.markAdmitted(now: t0)
                lease.recordProgress(now: t0, computedTokens: 1000, generatedTokens: 8)
                return lease
            }

            let leaseA = makeDecodedLease()
            #expect(leaseA.expiredCause(now: t6, isRunning: true, isPaused: false) == .decodeStall)
            loop.leasesByID[id] = leaseA
            loop.pendingMTPPostFinalize = loop.makeDeferredMTPPostFinalizeCompletion(
                id: id, promptTokens: 992, confirmedComputed: 1000, confirmedGenerated: 9,
                historyArrays: [], forwardShapes: nil, wallStarted: 0, readbackDone: 0)
            loop.leasesByID[id]?.markPreempted(now: t50)
            loop.flushPendingMTPPostFinalize()

            var finalLeaseA = try #require(loop.leasesByID[id])
            #expect(
                finalLeaseA.expiredCause(now: t60, isRunning: true, isPaused: false) == nil,
                "Production deferred completion must not re-arm a 5s decode lease on a preempted row"
            )
            finalLeaseA.recordProgress(now: t60, computedTokens: 256, generatedTokens: 8)
            #expect(
                finalLeaseA.expiredCause(now: t85, isRunning: true, isPaused: false) == nil,
                "Re-prefill chunk below old watermark must refresh the rewound prefill lease")

            // 2b. Production `applyPlannedPreemptions` ordering: while the row IS still active in
            //     `scheduler.running` and `loop.kvStates`, calling `applyPlannedPreemptions` MUST
            //     flush `pendingMTPPostFinalize` BEFORE `handlePreemptions` so `markPreempted` is
            //     the last write and `pendingMTPPostFinalize` is drained.
            let idB = CBv2RequestID(43)
            try scheduler.enqueue(
                CBv2Request(
                    id: idB, promptTokens: [1, 2, 3, 4], sampling: .init(temperature: 0),
                    maxTokens: 16, prefixCacheEnabled: false))
            _ = scheduler.plan()
            #expect(scheduler.running.contains(where: { $0.id == idB }))
            loop.kvStates[idB] = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: 4, maxLength: 32)
            loop.leasesByID[idB] = makeDecodedLease()
            loop.pendingMTPPostFinalize = loop.makeDeferredMTPPostFinalizeCompletion(
                id: idB, promptTokens: 992, confirmedComputed: 1000, confirmedGenerated: 9,
                historyArrays: [], forwardShapes: nil, wallStarted: 0, readbackDone: 0)

            loop.applyPlannedPreemptions([idB], now: t50)
            #expect(
                loop.pendingMTPPostFinalize == nil,
                "applyPlannedPreemptions must flush pendingMTPPostFinalize before preemption")
            #expect(loop.kvStates[idB] == nil)
            var finalLeaseB = try #require(loop.leasesByID[idB])
            #expect(
                finalLeaseB.expiredCause(now: t60, isRunning: true, isPaused: false) == nil,
                "applyPlannedPreemptions must leave markPreempted (30s prefill) as the final write")
            finalLeaseB.recordProgress(now: t60, computedTokens: 256, generatedTokens: 8)
            #expect(
                finalLeaseB.expiredCause(now: t85, isRunning: true, isPaused: false) == nil,
                "Re-prefill chunk below old watermark must refresh after applyPlannedPreemptions")
        }

        /// B-2: Rectangular MTP verify certified-head offers MUST default OFF (preserving full
        /// logits / `policyTopTwo` out of the box), and when explicitly opted in via
        /// `DARKBLOOM_CBV2_MTP_CERTIFIED_VERIFY=1` (`mtpCertifiedVerifyOverride = true`) MUST offer
        /// and fulfill certified verification with bit-exact greedy parity.
        @Test func mtpRectangularVerifyCertifiedOfferDefaultsOffAndOptInMatchesBaseline()
            async throws
        {
            final class CertifiedVerifySpyTarget: CBv2RecurrentMTPSteppableModel,
                CBv2CertifiedTokenModel, @unchecked Sendable
            {
                let inner: Inkling2Model
                let adapter: CBv2SteppableLanguageModelAdapter
                private let lock = NSLock()
                private var verifyOffers = 0
                private var verifyFulfilled = 0

                var verifyOfferCount: Int { lock.withLock { verifyOffers } }
                var verifyFulfilledCount: Int { lock.withLock { verifyFulfilled } }

                init(_ inner: Inkling2Model) {
                    self.inner = inner
                    self.adapter = CBv2SteppableLanguageModelAdapter(inner)
                }

                var cbv2Capabilities: CBv2ModelCapabilities { adapter.cbv2Capabilities }
                var recurrentStateSpec: CBv2RecurrentStateSpec? { adapter.recurrentStateSpec }
                var mtpCaptureLayers: CBv2MTPCaptureLayers? { adapter.mtpCaptureLayers }
                var mtpTargetIdentity: ObjectIdentifier? { adapter.mtpTargetIdentity }
                var supportsRequestStatefulMTP: Bool { adapter.supportsRequestStatefulMTP }
                var supportsCapturedVerifyWindow: Bool { adapter.supportsCapturedVerifyWindow }
                var cbv2SupportsCertifiedTokens: Bool { true }
                var cbv2SupportsPrefillCertifiedTokens: Bool { false }
                var cbv2CertifiedVocabularySize: Int { inner.cbv2CertifiedVocabularySize }

                func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                    adapter.forward(tokens: tokens, caches: caches)
                }

                func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> (
                    logits: MLXArray, lastHidden: MLXArray
                ) {
                    adapter.forwardWithHidden(tokens: tokens, caches: caches)
                }

                func forward(
                    tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                    recurrentState: [CBv2RecurrentStateEvaluation]
                ) -> MLXArray {
                    adapter.forward(tokens: tokens, caches: caches, recurrentState: recurrentState)
                }

                func forwardWithHiddenForPrefill(
                    tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                    recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
                    requirement: CBv2PrefillRequirement
                ) -> (logits: MLXArray, lastHidden: MLXArray) {
                    adapter.forwardWithHiddenForPrefill(
                        tokens: tokens, caches: caches, recurrentState: recurrentState,
                        positionIds: positionIds, requirement: requirement)
                }

                func forwardWithHidden(
                    tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                    recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
                ) -> (logits: MLXArray, lastHidden: MLXArray) {
                    adapter.forwardWithHidden(
                        tokens: tokens, caches: caches, recurrentState: recurrentState,
                        positionIds: positionIds)
                }

                func forwardWithHiddenCaptured(
                    tokens: MLXArray, caches: [CBv2AttendingLayerCache],
                    recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
                ) -> (logits: MLXArray, lastHidden: MLXArray) {
                    let offered = CBv2CertifiedTokenRequest.current
                    if offered != nil {
                        lock.withLock { verifyOffers += 1 }
                    }
                    let result = CBv2CertifiedTokenRequest.$current.withValue(nil) {
                        adapter.forwardWithHiddenCaptured(
                            tokens: tokens, caches: caches, recurrentState: recurrentState,
                            positionIds: positionIds)
                    }
                    if let offered {
                        let flat = result.logits.reshaped([-1, result.logits.dim(-1)])
                        let ids = argMax(flat, axis: -1).asType(.int32)
                        let flags = CBv2NonFiniteLogits.flags(flat)
                        offered.fulfill(
                            tokens: ids, nonFinite: flags,
                            candidateCounts: MLXArray.ones([ids.dim(0)], dtype: .int32))
                        lock.withLock { verifyFulfilled += 1 }
                        return (
                            MLXArray.zeros([tokens.dim(0), tokens.dim(1), 1], dtype: .bfloat16),
                            result.lastHidden
                        )
                    }
                    return result
                }
            }

            let target = try Self.makeSyntheticInkling2Target(dtype: .bfloat16)
            let prompt = [2, 7, 13, 19, 5, 11, 17, 23, 3, 9]
            let maxTokens = 10

            let baseline = try await Self.runRequests(
                try Self.makeEngine(target, drafter: nil, rows: 1),
                prompts: [prompt], tokens: maxTokens)[0]

            func runVerify(certifiedVerify: Bool?) async throws -> (
                tokens: [Int], offers: Int, fulfilled: Int
            ) {
                try await Self.withInkling2TaskLocals(
                    overlap: false, postVerifySpec: false, certifiedVerify: certifiedVerify
                ) {
                    let spy = CertifiedVerifySpyTarget(target)
                    let drafter = try Self.makeSyntheticDSparkDrafter(target: target)
                    let kinds = target.cbv2LayerKinds
                    let types = Array(repeating: DType.bfloat16, count: kinds.count)
                    let paged = try PagedKVBackend(
                        layerKinds: kinds,
                        config: .init(
                            capacityBytes: Inkling2DSparkDrafter.roomForTests(16 << 20),
                            dtype: .bfloat16, maxPrefillChunk: 32,
                            nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20,
                            layerDTypes: types))
                    let storage = paged.makeLayerCaches()
                    let caches = target.newCacheV2 { index, _ in storage[index] }
                    let engine = EngineV2(
                        model: spy, layerKinds: kinds, backend: paged,
                        cacheProvider: CBv2LayerCacheBank(caches: caches),
                        sampler: CBv2GreedySampler(),
                        schedulerConfig: .init(
                            maxConcurrentRequests: 1, maxBatchedTokensPerStep: 128,
                            prefillChunkSize: 16, maxWaiting: 4, enablePrefixCache: false),
                        admissionConfig: .init(watermarkFraction: 0),
                        mtpDrafter: drafter,
                        mtpConfig: CBv2MTPConfig(
                            enabled: true, maxDraftTokens: 3, maxSpeculativeBatch: 1,
                            fixedDraftTokens: 3, verificationMode: .rectangularExact))
                    let tokens = try await Self.runRequests(
                        engine, prompts: [prompt], tokens: maxTokens)[0]
                    return (tokens, spy.verifyOfferCount, spy.verifyFulfilledCount)
                }
            }

            let defaultOff = try await runVerify(certifiedVerify: false)
            #expect(defaultOff.tokens == baseline)
            #expect(
                defaultOff.offers == 0,
                "Rectangular MTP verify certified offers must default OFF (got \(defaultOff.offers))"
            )

            let optedIn = try await runVerify(certifiedVerify: true)
            #expect(optedIn.tokens == baseline)
            #expect(
                optedIn.offers > 0 && optedIn.fulfilled == optedIn.offers,
                "Opt-in DARKBLOOM_CBV2_MTP_CERTIFIED_VERIFY=1 must offer & fulfill certified verify"
            )
        }

        /// MF-1: A `sibAware == true` device-outcome speculation MUST be dropped (never confirmed)
        /// when the preceding verification step ran linearly (`verify.hasSiblingFlag == false`).
        @Test func siblingAwareSpeculationIsDroppedAfterLinearVerify() async throws {
            final class MismatchedSibSpecSpyDrafter: CBv2MTPBatchedBlockDrafter,
                CBv2MTPDeviceOutcomeSpeculating, CBv2MTPSiblingFlagProvider, @unchecked Sendable
            {
                private final class State: CBv2MTPRequestState, @unchecked Sendable {
                    var committedInputCount = 0
                    var stagedInputCount = 0
                }
                private final class Prep: CBv2MTPPreparedCapture {}
                let targetIdentity: ObjectIdentifier
                var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
                let maxDraftSteps = 2
                let hiddenCaptureLayerIndex = 0
                let requiredVerificationMode: CBv2MTPVerificationMode? = .rectangularExact
                let commitsAcceptedPrefixPerRow = true
                let observesPromptTokens = false
                private let lock = NSLock()
                private var speculated = 0
                private var confirmed = 0
                private var dropped = 0
                private var observedVerifyUsedSibFlag: [Bool] = []

                var stats: (speculated: Int, confirmed: Int, dropped: Int, flags: [Bool]) {
                    lock.withLock { (speculated, confirmed, dropped, observedVerifyUsedSibFlag) }
                }

                init(target: AnyObject) { self.targetIdentity = ObjectIdentifier(target) }
                func makeRequestState() -> any CBv2MTPRequestState { State() }
                func releaseRequestState(_ requestState: any CBv2MTPRequestState) {}
                func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prep() }
                func draftStep(
                    tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
                ) -> (tokens: MLXArray, hidden: MLXArray) { (tokens, hidden) }
                func draftStep(
                    tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
                    requestState: any CBv2MTPRequestState
                ) -> (tokens: MLXArray, hidden: MLXArray) { (tokens, hidden) }
                func observeCommittedTarget(
                    _ observation: CBv2MTPCommittedTargetObservation,
                    requestState: any CBv2MTPRequestState
                ) {
                    (requestState as! State).committedInputCount += observation.tokens.dim(1)
                }
                func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] {
                    []
                }
                func draftBlock(
                    tokens: [MLXArray], hidden: [MLXArray],
                    requestStates: [any CBv2MTPRequestState], depth: Int
                ) -> MLXArray {
                    for st in requestStates { (st as! State).stagedInputCount = depth }
                    return MLXArray(
                        Array(repeating: Int32(1), count: tokens.count * depth),
                        [
                            tokens.count, depth,
                        ])
                }
                func finalizeRound(
                    requestState: any CBv2MTPRequestState,
                    confirmedInputTokens: Int,
                    committedDraftTokens: MLXArray,
                    committedTargetHidden: MLXArray
                ) {
                    let s = requestState as! State
                    s.committedInputCount += confirmedInputTokens
                    s.stagedInputCount = 0
                }
                func discardRound(requestState: any CBv2MTPRequestState) {
                    (requestState as! State).stagedInputCount = 0
                }
                // Linear verify (`verify.hasSiblingFlag == false`), yet speculation claims
                // `sibAware == true` to test finalize's symmetric rejection guard.
                func verificationSiblingFlag(for requestState: any CBv2MTPRequestState) -> MLXArray?
                {
                    nil
                }
                func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool {
                    true
                }
                func speculateNextRound(
                    targetTokens: MLXArray, targetHidden: MLXArray, draftTokens: MLXArray,
                    depth: Int, draftDepth: Int, requestState: any CBv2MTPRequestState
                ) -> [MLXArray] {
                    lock.withLock {
                        speculated += 1
                        observedVerifyUsedSibFlag.append(
                            CBv2MTPSiblingVerifySpeculation.verifyUsedSiblingFlag)
                    }
                    return [MLXArray([Int32(1)], [1])]
                }
                func confirmSpeculation(
                    acceptedDrafts: Int, carryTokenIsTarget: Bool,
                    requestState: any CBv2MTPRequestState
                ) {
                    lock.withLock { confirmed += 1 }
                }
                func dropSpeculation(requestState: any CBv2MTPRequestState) {
                    lock.withLock { dropped += 1 }
                }
            }

            let target = try Self.makeSyntheticInkling2Target(dtype: .bfloat16)
            let adapter = CBv2SteppableLanguageModelAdapter(target)
            let spy = MismatchedSibSpecSpyDrafter(target: target)
            let prompt = [2, 7, 13, 19, 5, 11, 17, 23, 3, 9]
            let maxTokens = 10

            try await Self.withInkling2TaskLocals(
                siblingVerify: false, overlap: true, postVerifySpec: true
            ) {
                let kinds = target.cbv2LayerKinds
                let types = Array(repeating: DType.bfloat16, count: kinds.count)
                let paged = try PagedKVBackend(
                    layerKinds: kinds,
                    config: .init(
                        capacityBytes: 16 << 20, dtype: .bfloat16, maxPrefillChunk: 32,
                        nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20,
                        layerDTypes: types))
                let storage = paged.makeLayerCaches()
                let caches = target.newCacheV2 { index, _ in storage[index] }
                let engine = EngineV2(
                    model: adapter, layerKinds: kinds, backend: paged,
                    cacheProvider: CBv2LayerCacheBank(caches: caches),
                    sampler: CBv2GreedySampler(),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 1, maxBatchedTokensPerStep: 128,
                        prefillChunkSize: 16, maxWaiting: 4, enablePrefixCache: false),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: spy,
                    mtpConfig: CBv2MTPConfig(
                        enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 1,
                        fixedDraftTokens: 2, verificationMode: .rectangularExact))
                _ = try await Self.runRequests(engine, prompts: [prompt], tokens: maxTokens)
            }

            let s = spy.stats
            #expect(s.speculated > 0, "Expected post-verify speculation calls during overlap ON")
            #expect(
                s.flags.allSatisfy { !$0 },
                "Linear verify must propagate verifyUsedSiblingFlag == false to speculateNextRound")
            #expect(
                s.confirmed == 0,
                "Finalize must NEVER confirm a sibAware == true speculation after a linear verify (confirmed=\(s.confirmed))"
            )
            #expect(
                s.dropped >= s.speculated,
                "Finalize must drop every mismatched sibAware speculation (dropped=\(s.dropped), speculated=\(s.speculated))"
            )
        }

        /// MF-2: Sliding-window ring rows MUST stay eligible for sibling verification past 1,000
        /// tokens (`extraPages` clamped to `ringPages`, not growing unbounded with `absoluteOffset`).
        @Test func slidingWindowRingRowSupportsSiblingVerificationPast1000Tokens() throws {
            let kind = CBv2LayerKind(
                attention: .slidingWindow(64), headDim: 64, kvHeads: 2, queryHeads: 4)
            let backend = try PagedKVBackend(
                layerKinds: [kind],
                config: .init(
                    capacityBytes: 8 << 20, dtype: .bfloat16, maxPrefillChunk: 64,
                    nominalMaxSequenceLength: 2048, segmentSizeBytes: 1 << 20))
            let state = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 64, maxLength: 2048)
            defer { backend.release(state) }
            let row = try #require(state[0] as? PagedSequenceKV)

            let kChunk = MLXArray.zeros([2, 32, 64], dtype: .bfloat16)
            let vChunk = MLXArray.zeros([2, 32, 64], dtype: .bfloat16)
            for _ in 0 ..< 36 {
                row.write(keys: kChunk, values: vChunk)
            }
            #expect(row.absoluteOffset == 1152)
            #expect(
                row.supportsSiblingVerification(appending: 4),
                "Sliding-window ring row at 1,152 tokens must remain eligible for sibling verify")
        }

        /// MF-3: Drafter RowSkip sibling fork parameters MUST respect both `paged8Active` and the
        /// per-round `CBv2MTPSiblingVerifySpeculation.roundAllowsSiblingDraft` gate so linear
        /// verify rounds never waste draft slot `k - 1` on an unverified sibling fork.
        @Test func rowSkipSiblingDraftParametersRespectPaged8AndPerRoundGate() throws {
            let visits = [1, 5, 8, 10]
            let targetConfig: [String: Any] = [
                "model_type": "inkling2_loop",
                "text_config": [
                    "hidden_size": 256, "num_hidden_layers": 6, "vocab_size": 64,
                    "unpadded_vocab_size": 60, "num_attention_heads": 4, "num_key_value_heads": 1,
                    "head_dim": 64, "d_rel": 4, "rel_extent": 24, "log_scaling_n_floor": 8,
                    "log_scaling_alpha": 0.5, "qk_l2_clip_threshold": 8.0,
                    "rel_l2_clip_threshold": 2.0, "local_layer_ids": [0, 2, 4],
                    "sconv_kernel_size": 4, "final_logit_softcapping": 30.0,
                    "sliding_window_size": 24, "n_layers_per_attn_res_block": 2,
                    "n_routed_experts": 8, "num_experts_per_tok": 2, "intermediate_size": 32,
                    "loop_config": [
                        "core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8,
                    ],
                ] as [String: Any],
            ]
            let target = Inkling2Model(
                try SyntheticModel.configuration(Inkling2Configuration.self, targetConfig))
            SyntheticModel.randomize(target, seed: 41)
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

            let vocab = target.configuration.text.vocabularySize
            let hidden = MLXArray.zeros([1, 1, 256 * 4], dtype: .bfloat16)
            let seed = MLXArray([Int32(1 % vocab)], [1, 1])

            func makeRowSkipDrafter() throws -> Inkling2DSparkDrafter {
                let configuration = Inkling2DSparkConfiguration(
                    hiddenSize: 256, numHiddenLayers: 3, numAttentionHeads: 4, numKeyValueHeads: 1,
                    headDim: 64, intermediateSize: 64, localLayerIds: [0, 2], slidingWindowSize: 64,
                    blockSize: 8, markovRank: 256, targetLayerIds: visits, vocabularySize: 60,
                    paddedVocabularySize: 64, finalLogitSoftcapping: 30, targetLayerVisits: 10)
                try configuration.validate()
                let model = Inkling2DSparkModel(configuration)
                SyntheticModel.randomize(model, seed: 19)
                _ = model.update(
                    parameters: ModuleParameters.unflattened(
                        model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
                eval(model)
                model.prepareDerivedWeights()
                return Inkling2DSparkDrafter(
                    model: model, target: target, requiredVerificationMode: .rectangularExact,
                    commitsAcceptedPrefixPerRow: true
                ).withServingLimits()
            }

            try Inkling2DSparkDrafter.$certifiedOverride.withValue(false) {
                try Inkling2DSparkModel.$fusedKernelsOverride.withValue(true) {
                    try Inkling2DSparkModel.$dsparkBaseBitsOverride.withValue(4) {
                        try Inkling2RowSkip.$enabledOverride.withValue(true) {
                            try Inkling2SiblingVerify.$enabledOverride.withValue(true) {
                                // 1. paged8=false disables sibling params & flag even when ROW_SKIP=1 & SIBLING_VERIFY=1.
                                try Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                                    let drafter = try makeRowSkipDrafter()
                                    let active = try #require(
                                        drafter.activeRowSkipParameters(allowSibling: true))
                                    #expect(!active.siblingAllowed)
                                    let vals = active.params.asArray(Float.self)
                                    #expect(vals[10] == 2.0 && vals[11] == 2.0)

                                    let st = drafter.makeRequestState()
                                    defer { drafter.releaseRequestState(st) }
                                    try drafter.configureRequestState(st, maximumSequenceLength: 64)
                                    drafter.observeCommittedTarget(
                                        CBv2MTPCommittedTargetObservation(
                                            tokens: seed, hidden: hidden),
                                        requestState: st)
                                    let ids = drafter.draftBlock(
                                        tokens: [seed], hidden: [hidden], requestStates: [st],
                                        depth: 2)
                                    eval(ids)
                                    #expect(
                                        drafter.verificationSiblingFlag(for: st) == nil,
                                        "paged8=false must not emit a RowSkip sibling flag")
                                }

                                // 2. paged8=true: per-round gate (`roundAllowsSiblingDraft`) switches between
                                //    linear (`2.0`) and sibling-enabled RowSkip parameters and flag emission.
                                try Inkling2DecodeSwitches.$paged8Override.withValue(true) {
                                    let drafter = try makeRowSkipDrafter()
                                    let linearActive = try #require(
                                        drafter.activeRowSkipParameters(allowSibling: false))
                                    #expect(!linearActive.siblingAllowed)
                                    let linearVals = linearActive.params.asArray(Float.self)
                                    #expect(linearVals[10] == 2.0 && linearVals[11] == 2.0)

                                    let sibActive = try #require(
                                        drafter.activeRowSkipParameters(allowSibling: true))
                                    #expect(sibActive.siblingAllowed)
                                    let sibVals = sibActive.params.asArray(Float.self)
                                    #expect(
                                        sibVals[10] == Inkling2SiblingVerify.minSecondProb
                                            && sibVals[11] == Inkling2SiblingVerify.upgradeThreshold
                                    )

                                    let stBlocked = drafter.makeRequestState()
                                    defer { drafter.releaseRequestState(stBlocked) }
                                    try drafter.configureRequestState(
                                        stBlocked, maximumSequenceLength: 64)
                                    drafter.observeCommittedTarget(
                                        CBv2MTPCommittedTargetObservation(
                                            tokens: seed, hidden: hidden),
                                        requestState: stBlocked)
                                    CBv2MTPSiblingVerifySpeculation.$roundAllowsSiblingDraft
                                        .withValue(
                                            false
                                        ) {
                                            let ids = drafter.draftBlock(
                                                tokens: [seed], hidden: [hidden],
                                                requestStates: [stBlocked],
                                                depth: 2)
                                            eval(ids)
                                        }
                                    #expect(
                                        drafter.verificationSiblingFlag(for: stBlocked) == nil,
                                        "roundAllowsSiblingDraft=false must suppress RowSkip sibling fork"
                                    )

                                    let stAllowed = drafter.makeRequestState()
                                    defer { drafter.releaseRequestState(stAllowed) }
                                    try drafter.configureRequestState(
                                        stAllowed, maximumSequenceLength: 64)
                                    drafter.observeCommittedTarget(
                                        CBv2MTPCommittedTargetObservation(
                                            tokens: seed, hidden: hidden),
                                        requestState: stAllowed)
                                    CBv2MTPSiblingVerifySpeculation.$roundAllowsSiblingDraft
                                        .withValue(
                                            true
                                        ) {
                                            let ids = drafter.draftBlock(
                                                tokens: [seed], hidden: [hidden],
                                                requestStates: [stAllowed],
                                                depth: 2)
                                            eval(ids)
                                        }
                                    #expect(
                                        drafter.verificationSiblingFlag(for: stAllowed) != nil,
                                        "paged8=true + roundAllowsSiblingDraft=true must arm RowSkip sibling flag"
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
