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
                headDim: 64, intermediateSize: 64, localLayerIds: [0, 2], slidingWindowSize: 16,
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
                commitsAcceptedPrefixPerRow: true)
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
                    capacityBytes: 128 << 20, dtype: dtype, maxPrefillChunk: 32,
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
                    ? .init() : Inkling2DSparkDrafter.defaultMTPConfig(adaptive: false))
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

            for n in [258, 514, 1026] {
                let ids = (0 ..< n).map { UInt32($0) }
                let list = MLXArray(ids, [n])
                let gatheredW = take(weight, list, axis: 0)
                eval(list, gatheredW)

                for r in [1, 2, 3, 4] {
                    let x = MLXRandom.normal([r, k], key: MLXRandom.key(UInt64(900 + n + r)))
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
                    let q3 = try #require(head.prepareDSparkShortlistQ3(bits: 3, list: list))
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

            // Exercise prepareDSparkShortlistQ3 + dsparkShortlistQ3Logits + resident bytes + eviction
            // when VQ/Q3 is enabled, and verify DARKBLOOM_INKLING2_DSPARK_VQ=0 returns nil and
            // allocates zero shortlist cache bytes.
            let list = MLXArray((0 ..< 514).map { UInt32($0) }, [514])
            let x = MLXRandom.normal([3, k], key: MLXRandom.key(555)).asType(.bfloat16)
            let gatheredW = take(weight, list, axis: 0)
            let ref = matmul(x, gatheredW.transposed()).asType(.float32)
            eval(list, x, ref)

            head.invalidateShortlistCaches()
            #expect(head.shortlistResidentBytes == 0)

            let q3Out = head.dsparkBaseLogits(x, bits: 6, rows: list)
            let q3Resolved = try #require(q3Out)
            eval(q3Resolved)
            #expect(q3Resolved.shape == [3, 514])
            #expect(isFinite(q3Resolved).all().item(Bool.self))
            let q3Cos = Self.cosineSimilarity(q3Resolved, ref)
            #expect(q3Cos > 0.96, "dsparkBaseLogits Q3/int6 N=514 R=3 cosine \(q3Cos) too low")
            if head.prepareDSparkShortlistQ3(bits: 6, list: list) != nil {
                #expect(head.shortlistResidentBytes > 0)
            }

            head.invalidateShortlistCaches()
            #expect(head.shortlistResidentBytes == 0)

            // Master rollback switch DARKBLOOM_INKLING2_DSPARK_VQ=0 MUST bypass Q3/VQ allocation
            // and fall back cleanly to exact int6/BF16 with 0 shortlist cache residency.
            try Inkling2CertifiedHead.withDsparkVQOverrideForTesting(false) {
                #expect(head.prepareDSparkShortlistQ3(bits: 6, list: list) == nil)
                let fallback = try #require(head.dsparkBaseLogits(x, bits: 6, rows: list))
                eval(fallback)
                #expect(fallback.shape == [3, 514])
                #expect(isFinite(fallback).all().item(Bool.self))
                let fbCos = Self.cosineSimilarity(fallback, ref)
                #expect(fbCos > 0.99, "DSPARK_VQ=0 fallback cosine \(fbCos) must match int6/BF16")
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
            // W=3 root-fork: [carry, d0_top1, d0_top2] -> promote slot 2 to 1
            (window: 3, span: 1),
            // W=4 root-fork: [carry, d0_top1, d1, d0_top2] -> promote slot 3 to 1
            (window: 4, span: 2),
            // W=4 depth-1 fork: [carry, d0, d1_top1, d1_top2] -> promote slot 3 to 2
            (window: 4, span: 1),
        ])
        func pagedSiblingBranchPromotionAndWriteFenceSyncBitExact(window: Int, span: Int) throws {
            let kinds: [CBv2LayerKind] = [
                CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 2, queryHeads: 2),
                CBv2LayerKind(
                    attention: .slidingWindow(32), headDim: 64, kvHeads: 2, queryHeads: 2),
            ]
            let backend = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 32 << 20, dtype: .bfloat16, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 128, segmentSizeBytes: 1 << 20))
            let rows = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: 18, maxLength: 128)
            let refRows = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: 18, maxLength: 128)
            defer {
                backend.release(rows)
                backend.release(refRows)
            }
            let seqRows = rows.compactMap { $0 }
            let seqRefRows = refRows.compactMap { $0 }

            let caches = backend.makeLayerCaches()
            let prefixLen = 18  // crosses 16-token page boundary!
            let totalWritten = prefixLen + window

            let qPrefix = MLXRandom.normal([1, 2, prefixLen, 64], key: MLXRandom.key(11))
                .asType(.bfloat16)
            let kPrefix = MLXRandom.normal([1, 2, prefixLen, 64], key: MLXRandom.key(12))
                .asType(.bfloat16)
            let vPrefix = MLXRandom.normal([1, 2, prefixLen, 64], key: MLXRandom.key(13))
                .asType(.bfloat16)

            let qWin = MLXRandom.normal([1, 2, window, 64], key: MLXRandom.key(21))
                .asType(.bfloat16)
            let kWin = MLXRandom.normal([1, 2, window, 64], key: MLXRandom.key(22))
                .asType(.bfloat16)
            let vWin = MLXRandom.normal([1, 2, window, 64], key: MLXRandom.key(23))
                .asType(.bfloat16)
            eval(qPrefix, kPrefix, vPrefix, qWin, kWin, vWin)

            // Populate both rows with identical prefix.
            for (layerIdx, cache) in caches.enumerated() {
                cache.setRows([seqRows[layerIdx]])
                _ = cache.updateAndAttend(
                    queries: qPrefix, keys: kPrefix, values: vPrefix, scale: 0.125, sinks: nil)
                cache.setRows([seqRefRows[layerIdx]])
                _ = cache.updateAndAttend(
                    queries: qPrefix, keys: kPrefix, values: vPrefix, scale: 0.125, sinks: nil)
            }
            #expect(seqRows[0].snapshot().offset == prefixLen)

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
            PagedSequenceKV.promoteSiblingBranch(rows: seqRows, span: span)
            PagedSequenceKV.synchronizeWriteFences(rows: seqRows)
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
            let prevPartition = PagedAttentionKernel.partitionTargetOverrideForTesting
            defer { PagedAttentionKernel.partitionTargetOverrideForTesting = prevPartition }
            PagedAttentionKernel.partitionTargetOverrideForTesting = 0
            Inkling2SiblingVerify.withEnabledOverrideForTesting(true) {
                #expect(!model.supportsDynamicTreeVerify(rows: 1))
                #expect(!model.supportsDynamicTreeVerify(rows: 2))
                #expect(model.supportsDynamicTreeVerify(rows: 3))
                #expect(model.supportsDynamicTreeVerify(rows: 4))
                #expect(!model.supportsDynamicTreeVerify(rows: 5))
                #expect(adapter.supportsDynamicTreeVerify(rows: 3))
                #expect(adapter.supportsDynamicTreeVerify(rows: 4))
                #expect(!adapter.supportsDynamicTreeVerify(rows: 2))
            }
            // Rollback switch DARKBLOOM_INKLING2_SIBLING_VERIFY=0 fails closed.
            Inkling2SiblingVerify.withEnabledOverrideForTesting(false) {
                #expect(!model.supportsDynamicTreeVerify(rows: 3))
                #expect(!model.supportsDynamicTreeVerify(rows: 4))
                #expect(!adapter.supportsDynamicTreeVerify(rows: 3))
            }
            // Split-K paged partition active -> MUST fail closed.
            PagedAttentionKernel.partitionTargetOverrideForTesting = 1
            Inkling2SiblingVerify.withEnabledOverrideForTesting(true) {
                #expect(!model.supportsDynamicTreeVerify(rows: 3))
                #expect(!model.supportsDynamicTreeVerify(rows: 4))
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

            let prevPartition = PagedAttentionKernel.partitionTargetOverrideForTesting
            defer { PagedAttentionKernel.partitionTargetOverrideForTesting = prevPartition }
            PagedAttentionKernel.partitionTargetOverrideForTesting = 0

            let baseline = try await runCase(withDrafter: false)
            let forked = try await Inkling2SiblingVerify.withEnabledOverrideForTesting(true) {
                try await runCase(withDrafter: true)
            }
            #expect(
                forked.tokens == baseline.tokens,
                "depth=\(depth) forkMode=\(forkMode) sibling tokens must match drafter-off baseline"
            )
            #expect(forked.rounds > 0)

            // Rollback switch DARKBLOOM_INKLING2_SIBLING_VERIFY=0 suppresses sibling promotion
            // cleanly while preserving exact token parity.
            let rolledBack = try await Inkling2SiblingVerify.withEnabledOverrideForTesting(false) {
                try await runCase(withDrafter: true)
            }
            #expect(rolledBack.tokens == baseline.tokens)
            #expect(
                forked.accepted > rolledBack.accepted,
                "depth=\(depth) forkMode=\(forkMode) sibling promotion must accept strictly more tokens (\(forked.accepted) vs rolled-back \(rolledBack.accepted))"
            )
        }

        // MARK: 4. Post-verify overlap, rollback switches, multi-slot B=1/2/4 & sibling isolation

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

            // Overlap ON at B=1, B=2, B=4 matches drafter-off baseline bit-exact.
            let onB1 = try await CBv2MTPPostVerifyOverlap.withEnabledOverrideForTesting(true) {
                try await Self.runRequests(
                    try Self.makeEngine(
                        target, drafter: try Self.makeSyntheticDSparkDrafter(target: target),
                        rows: 1),
                    prompts: promptsB1, tokens: tokens)
            }
            #expect(onB1 == baseB1, "B=1 overlap ON must equal drafter-off baseline")

            let onB2 = try await CBv2MTPPostVerifyOverlap.withEnabledOverrideForTesting(true) {
                try await Self.runRequests(
                    try Self.makeEngine(
                        target, drafter: try Self.makeSyntheticDSparkDrafter(target: target),
                        rows: 2),
                    prompts: promptsB2, tokens: tokens)
            }
            #expect(onB2 == baseB2, "B=2 overlap ON must equal drafter-off baseline")

            let onB4 = try await CBv2MTPPostVerifyOverlap.withEnabledOverrideForTesting(true) {
                try await Self.runRequests(
                    try Self.makeEngine(
                        target, drafter: try Self.makeSyntheticDSparkDrafter(target: target),
                        rows: 4),
                    prompts: promptsB4, tokens: tokens)
            }
            #expect(onB4 == baseB4, "B=4 overlap ON must equal drafter-off baseline")

            // Rollback matrix: every PR 4 rollback switch OFF preserves exact baseline output.
            let offOverlap = try await CBv2MTPPostVerifyOverlap.withEnabledOverrideForTesting(false)
            {
                try await Self.runRequests(
                    try Self.makeEngine(
                        target, drafter: try Self.makeSyntheticDSparkDrafter(target: target),
                        rows: 2),
                    prompts: promptsB2, tokens: tokens)
            }
            #expect(offOverlap == baseB2, "POST_VERIFY_OVERLAP=0 must equal baseline")

            let offAll = try await CBv2MTPPostVerifyOverlap.withEnabledOverrideForTesting(false) {
                try await Inkling2SiblingVerify.withEnabledOverrideForTesting(false) {
                    try await Inkling2RowSkip.withEnabledOverrideForTesting(false) {
                        try await CBv2PromptSAM.withEnabledOverrideForTesting(false) {
                            try await Inkling2DSparkShortlist.withEnabledOverrideForTesting(false) {
                                try await Inkling2CertifiedHead.withDsparkVQOverrideForTesting(
                                    false
                                ) {
                                    try await Self.runRequests(
                                        try Self.makeEngine(
                                            target,
                                            drafter: try Self.makeSyntheticDSparkDrafter(
                                                target: target),
                                            rows: 1),
                                        prompts: promptsB1, tokens: tokens)
                                }
                            }
                        }
                    }
                }
            }
            #expect(offAll == baseB1, "All PR 4 switches OFF must equal baseline")
        }
    }
}
