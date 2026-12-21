// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// PR 3 Metal GPU verification suite:
    /// 1. Exact BF16 tie-break, near-tie, and B=1...8 argmax parity for `Inkling2CertifiedHead`
    ///    vs full BF16 `lmHead` (`softcap(rowProduct)`), covering `naxOverride = false` (always)
    ///    and `naxOverride = true` (when NAX is available), unaligned `N % 32 != 0`, default-OFF
    ///    NAX residency (`nax4dPack == nil`), the decode-step and verify-window offer guard,
    ///    and `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0` bypass.
    /// 2. Default-OFF (`0 B`) + opt-in `>= 96 GiB` RAM gate, GPU `0-ULP` parity at production
    ///    width `H = 2304` (exercising `Inkling2StageFusion.rmsNormCast` fused kernel via
    ///    `target.dsparkNormedEmbedding`), and `100%` eviction on `invalidateDecodeProjections()`,
    ///    `invalidateSeedTable()`, and `deinit`.
    /// 3. NAX exact stage `SK == splitK(K) == 2` parity at `K = 2304`.
    @Suite(.serialized)
    struct Inkling2CertifiedHeadPR3Tests {

        private static func makeSyntheticInkling2Model(
            vocabSize: Int = 256, hiddenSize: Int = 256,
            attentionHeads: Int = 8, kvHeads: Int = 2, headDim: Int = 32
        ) throws -> Inkling2Model {
            let json = """
                {
                  "model_type": "inkling2_loop_text",
                  "hidden_size": \(hiddenSize),
                  "num_hidden_layers": 6,
                  "vocab_size": \(vocabSize),
                  "unpadded_vocab_size": \(vocabSize),
                  "num_attention_heads": \(attentionHeads),
                  "num_key_value_heads": \(kvHeads),
                  "head_dim": \(headDim),
                  "d_rel": 16,
                  "rel_extent": 64,
                  "rms_norm_eps": 1e-6,
                  "local_layer_ids": [0, 1, 2, 4, 5],
                  "sconv_kernel_size": 4,
                  "final_logit_softcapping": 30.0,
                  "sliding_window_size": 64,
                  "n_layers_per_attn_res_block": 2,
                  "n_routed_experts": 4,
                  "num_experts_per_tok": 2,
                  "intermediate_size": 128,
                  "mlp_gate_softcap": 8.0,
                  "mlp_up_softcap": 8.0,
                  "route_scale": 1.0,
                  "loop_config": {
                    "core_start": 2,
                    "core_end": 4,
                    "num_passes": 2,
                    "gate_rank": 32
                  }
                }
                """
            let text = try JSONDecoder().decode(
                Inkling2TextConfiguration.self, from: Data(json.utf8))
            let model = try Inkling2Model(text: text)
            let flat = model.parameters().flattened()
            var casted: [String: MLXArray] = [:]
            casted.reserveCapacity(flat.count)
            for (k, v) in flat {
                if Inkling2Checkpoint.keepsFP32(k) {
                    casted[k] = v.asType(.float32)
                } else {
                    casted[k] = v.asType(.bfloat16)
                }
            }
            _ = try model.update(parameters: ModuleParameters.unflattened(casted), verify: .none)
            eval(model)
            try model.prepare()
            return model
        }

        private static func makeSyntheticDSparkModel(
            vocabSize: Int = 256, hiddenSize: Int = 256
        ) throws -> Inkling2DSparkModel {
            let root: [String: Any] = [
                "model_type": "inkling2_loop",
                "text_config": [
                    "hidden_size": hiddenSize,
                    "num_hidden_layers": 6,
                    "vocab_size": vocabSize,
                    "unpadded_vocab_size": vocabSize,
                    "final_logit_softcapping": 30.0,
                    "loop_config": ["core_start": 2, "core_end": 4, "num_passes": 2],
                ],
                "mtp_config": [
                    "hidden_size": hiddenSize,
                    "intermediate_size": 512,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0,
                    "sliding_window_size": 64,
                    "local_layer_ids": [0],
                    "block_size": 4,
                    "markov_rank": 32,
                    "markov_head_type": "rnn_hidden",
                    "target_layer_ids": [0, 2, 4, 8],
                ],
            ]
            let config = try Inkling2DSparkConfiguration.parse(
                rootConfig: JSONSerialization.data(withJSONObject: root))
            let dspark = Inkling2DSparkModel(config)
            let flat = dspark.parameters().flattened()
            var casted: [String: MLXArray] = [:]
            casted.reserveCapacity(flat.count)
            for (k, v) in flat {
                casted[k] = v.asType(.bfloat16)
            }
            _ = try dspark.update(parameters: ModuleParameters.unflattened(casted), verify: .none)
            eval(dspark)
            dspark.prepareDerivedWeights()
            return dspark
        }

        /// Exhaustive BF16 exact-tie, 1-ULP near-tie, and B=1/B=2/B=4/B=8 argmax parity between
        /// `Inkling2CertifiedHead` (across fused tail-opt and warp-block modes) and full
        /// BF16 `lmHead` (`softcap(rowProduct)`), plus default-OFF NAX residency check.
        @Test func certifiedHeadBF16TieBreakAndBatchParity() throws {
            let n = 4096
            let k = 512
            let cap: Float = 30

            // Build weight with exact ties (rows 5 == 10 == 3000 == 4095) and 1-ULP near-ties (row 200 vs 201).
            let base = (MLXRandom.normal([n, k], key: MLXRandom.key(42)) * Float(0.05)).asType(
                .bfloat16)
            var wBits = base.view(dtype: .uint16).asArray(UInt16.self)
            for dup in [10, 3000, n - 1] {
                for j in 0 ..< k { wBits[dup * k + j] = wBits[5 * k + j] }
            }
            for j in 0 ..< k { wBits[201 * k + j] = wBits[200 * k + j] }
            let baseVal = Float(bitPattern: UInt32(wBits[200 * k]) << 16)
            let posVal: Float = abs(baseVal) + 0.125
            let posBits = UInt16(posVal.bitPattern >> 16)
            wBits[200 * k] = posBits
            wBits[201 * k] = posBits &+ 1  // +1 BF16 ULP strictly larger
            let weight = MLXArray(wBits, [n, k]).view(dtype: .bfloat16)
            eval(weight)

            let head = try Inkling2CertifiedHead.$naxOverride.withValue(false) {
                try Inkling2CertifiedHead(weight: weight) { Inkling2Math.softcap($0, cap) }
            }
            #expect(!Inkling2CertifiedHead.parseNaxEnabled(environment: [:]))
            #expect(head.nax4dPack == nil, "NAX sidecar must default OFF (0 B)")

            // Verify softcap envelope matches CPU FP32 reference across BF16 bit patterns
            // (explicit regression guard against #580's BF16 constant-buffer compiler bug).
            let envTable = head.softcapEnvelope.table.asArray(Float.self)
            #expect(envTable.count == 65536)
            for sampleBits in [
                UInt16(0x0000), 0x8000, 0x3F80, 0xBF80, 0x41F0, 0xC1F0, 0x7F80, 0xFF80,
            ] {
                let f = Float(bitPattern: UInt32(sampleBits) << 16)
                let expected = Inkling2Math.softcap(MLXArray(f), cap).item(Float.self)
                #expect(
                    envTable[Int(sampleBits)].bitPattern == expected.bitPattern,
                    "softcap table mismatch at bf16 bits 0x\(String(sampleBits, radix: 16))")
            }

            let tieRow = (weight[5].asType(.float32) * Float(32)).reshaped(1, k).asType(.bfloat16)
            var nearVec = weight[200].asType(.float32).asArray(Float.self)
            nearVec[0] = 4.0
            let nearRow = MLXArray(nearVec, [1, k]).asType(.bfloat16)
            let randRows = MLXRandom.normal([6, k], key: MLXRandom.key(99)).asType(.bfloat16)
            let allRows = concatenated([tieRow, nearRow, randRows], axis: 0)
            eval(allRows)

            func fullReference(_ h: MLXArray) -> [Int32] {
                let exact =
                    Inkling2Kernels.rowProduct(h, transposedWeight: weight)
                    ?? MLX.matmul(h, weight.transposed())
                let logits = Inkling2Math.softcap(exact.asType(.float32), cap)
                return argMax(logits, axis: -1).asType(.int32).asArray(Int32.self)
            }

            let tieRef = fullReference(tieRow)
            #expect(tieRef == [5])
            let nearRef = fullReference(nearRow)
            #expect(nearRef == [201])

            for tailOpt in [6, 0] {
                Inkling2CertifiedHead.$certTailOptOverride.withValue(tailOpt) {
                    for batch in [1, 2, 4, 8] {
                        for start in stride(from: 0, through: allRows.dim(0) - batch, by: batch) {
                            let slice = allRows[start ..< (start + batch)]
                            let ref = fullReference(slice)
                            let got = head.greedy(slice).tokens.asArray(Int32.self)
                            #expect(
                                got == ref,
                                "mismatch at tailOpt=\(tailOpt) B=\(batch) start=\(start): got=\(got) ref=\(ref)"
                            )
                        }
                    }
                }
            }

            // Boundary non-4-aligned and non-8-aligned vocab sizes (N % 4 != 0, N % 8 in 1...4)
            // with R >= 2 exercising proxyGemvMultiKernel's scalar store path and aligned row strides.
            for unalignedN in [4097, 4099, 4100] {
                let uWeight =
                    (MLXRandom.normal(
                        [unalignedN, k], key: MLXRandom.key(UInt64(unalignedN))) * Float(0.05))
                    .asType(.bfloat16)
                eval(uWeight)
                let uHead = try Inkling2CertifiedHead(weight: uWeight) {
                    Inkling2Math.softcap($0, cap)
                }
                let uRows = MLXRandom.normal([3, k], key: MLXRandom.key(UInt64(unalignedN + 1)))
                    .asType(.bfloat16)
                eval(uRows)
                let refExact =
                    Inkling2Kernels.rowProduct(uRows, transposedWeight: uWeight)
                    ?? MLX.matmul(uRows, uWeight.transposed())
                let refTokens = argMax(
                    Inkling2Math.softcap(refExact.asType(.float32), cap), axis: -1
                ).asType(.int32).asArray(Int32.self)
                for warpBlk in [false, true] {
                    Inkling2CertifiedHead.$lm16WarpBlkOverride.withValue(warpBlk) {
                        for tailOpt in [6, 0] {
                            Inkling2CertifiedHead.$certTailOptOverride.withValue(tailOpt) {
                                for batch in [2, 3] {
                                    let got = uHead.greedy(uRows[0 ..< batch]).tokens.asArray(
                                        Int32.self)
                                    #expect(
                                        got == Array(refTokens.prefix(batch)),
                                        "unaligned N=\(unalignedN) R=\(batch) warpBlk=\(warpBlk) tailOpt=\(tailOpt)"
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        /// Tests `greedy()` against full `softcap(rowProduct)` with `naxOverride = false` (always)
        /// and `naxOverride = true` (when `neuralAcceleratorsAvailable`, skipped off NAX), covering
        /// exact-tie and 1-BF16-ULP near-tie rows, every batch size `R = 1...8`, and unaligned
        /// vocabulary sizes `N % 32 != 0`.
        @Test func greedyParityWithNaxOverrideFalseAndTrueOnNAX() throws {
            let n = 517  // N % 32 == 5 != 0
            let k = 256  // K % 256 == 0 (NAX-eligible width)
            let cap: Float = 30

            let base = (MLXRandom.normal([n, k], key: MLXRandom.key(777)) * Float(0.05)).asType(
                .bfloat16)
            var wBits = base.view(dtype: .uint16).asArray(UInt16.self)
            // Exact tie between rows 7, 131, and n - 1 (516) -> lowest index 7 must win.
            for dup in [131, n - 1] {
                for j in 0 ..< k { wBits[dup * k + j] = wBits[7 * k + j] }
            }
            // 1-BF16-ULP near-tie between rows 200 and 201 -> row 201 must win.
            for j in 0 ..< k { wBits[201 * k + j] = wBits[200 * k + j] }
            let baseVal = Float(bitPattern: UInt32(wBits[200 * k]) << 16)
            let posVal: Float = abs(baseVal) + 0.125
            let posBits = UInt16(posVal.bitPattern >> 16)
            wBits[200 * k] = posBits
            wBits[201 * k] = posBits &+ 1
            let weight = MLXArray(wBits, [n, k]).view(dtype: .bfloat16)
            eval(weight)

            let tieRow = (weight[7].asType(.float32) * Float(32)).reshaped(1, k).asType(.bfloat16)
            var nearVec = weight[200].asType(.float32).asArray(Float.self)
            nearVec[0] = 4.0
            let nearRow = MLXArray(nearVec, [1, k]).asType(.bfloat16)
            let randRows = MLXRandom.normal([6, k], key: MLXRandom.key(778)).asType(.bfloat16)
            let allRows = concatenated([tieRow, nearRow, randRows], axis: 0)
            eval(allRows)

            let refExact = try #require(
                Inkling2Kernels.rowProduct(allRows, transposedWeight: weight))
            let refTokens = argMax(
                Inkling2Math.softcap(refExact.asType(.float32), cap), axis: -1
            ).asType(.int32).asArray(Int32.self)
            #expect(refTokens[0] == 7, "exact tie must pick lowest index 7")
            #expect(refTokens[1] == 201, "1-ULP near tie must pick row 201")

            var modes: [Bool] = [false]
            if Inkling2PagedAttention.neuralAcceleratorsAvailable {
                modes.append(true)
            }
            for useNax in modes {
                let head = try Inkling2CertifiedHead.$naxOverride.withValue(useNax) {
                    try Inkling2CertifiedHead(weight: weight) { Inkling2Math.softcap($0, cap) }
                }
                if useNax {
                    #expect(
                        head.nax4dPack != nil,
                        "NAX sidecar expected when naxOverride=true on M5")
                } else {
                    #expect(head.nax4dPack == nil, "NAX sidecar must be nil when naxOverride=false")
                }
                for r in 1 ... 8 {
                    let slice = allRows[0 ..< r]
                    let sel = head.greedy(slice)
                    eval(sel.tokens, sel.nonFinite)
                    #expect(
                        sel.tokens.asArray(Int32.self) == Array(refTokens.prefix(r)),
                        "greedy mismatch for useNax=\(useNax) R=\(r) N=\(n)")
                    #expect(sel.nonFinite.asArray(Int32.self) == Array(repeating: 0, count: r))
                }
            }
        }

        /// Proves `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0` bypasses the certified head completely
        /// (0 B sidecar built, full finite logits returned) AND the shape guard of
        /// `certifiedLogits(_:)`: a `[B, 1, K]` decode step always takes the offer; a
        /// `[B, L > 1, K]` MTP verify window takes it only while certified verify is on
        /// (`DARKBLOOM_INKLING2_CERTIFIED_VERIFY`, default on) and every row is greedy, and then
        /// returns the full product's tokens in row-major order.
        @Test func certifiedHeadKillSwitchAndDecodeShapeGuard() throws {
            let model = try Self.makeSyntheticInkling2Model(vocabSize: 256, hiddenSize: 256)
            let hidden = MLXRandom.normal([1, 1, 256], key: MLXRandom.key(11)).asType(.bfloat16)
            eval(hidden)

            Inkling2Model.$certifiedHeadOverride.withValue(false) {
                #expect(!model.cbv2SupportsCertifiedTokens)
                #expect(model.certifiedHeadIfSupported() == nil)

                let request = CBv2CertifiedTokenRequest(
                    vocabularySize: 256, greedy: [true], temperature: nil, noise: nil)
                let out = CBv2CertifiedTokenRequest.$current.withValue(request) {
                    Inkling2RowExact.$active.withValue(true) {
                        model.logits(hidden)
                    }
                }
                eval(out)
                #expect(!request.isFulfilled)
                #expect(!model.certifiedHead.isPopulated)
                #expect(out.shape == [1, 1, 256])
                let vals = out.asArray(Float.self)
                #expect(vals.allSatisfy { $0.isFinite })
            }

            // A [1, 2, K] window under a rows == 2 offer, and a [2, 1, K] decode step.
            let windowHidden = MLXRandom.normal([1, 2, 256], key: MLXRandom.key(12)).asType(
                .bfloat16)
            let decodeHidden = MLXRandom.normal([2, 1, 256], key: MLXRandom.key(13)).asType(
                .bfloat16)
            eval(windowHidden, decodeHidden)

            Inkling2Model.$certifiedHeadOverride.withValue(true) {
                let offer = { (request: CBv2CertifiedTokenRequest, verify: Bool) -> MLXArray in
                    Inkling2Model.$certifiedVerifyOverride.withValue(verify) {
                        CBv2CertifiedTokenRequest.$current.withValue(request) {
                            Inkling2RowExact.$active.withValue(true) {
                                model.logits(windowHidden)
                            }
                        }
                    }
                }

                // Certified verify off: only decode steps take the offer.
                let rejectedReq = CBv2CertifiedTokenRequest(
                    vocabularySize: 256, greedy: [true, true], temperature: nil, noise: nil)
                let fullOut = offer(rejectedReq, false)
                eval(fullOut)
                #expect(!rejectedReq.isFulfilled, "[1, 2, K] must not fulfill with verify off")
                #expect(fullOut.shape == [1, 2, 256])

                // Certified verify on: an all-greedy window takes the offer, with the tokens of
                // the full product it replaces.
                let fullTokens = argMax(fullOut, axis: -1).asType(.int32).reshaped([2])
                let windowReq = CBv2CertifiedTokenRequest(
                    vocabularySize: 256, greedy: [true, true], temperature: nil, noise: nil)
                let windowOut = offer(windowReq, true)
                eval(windowOut, fullTokens)
                #expect(windowReq.isFulfilled, "greedy [1, 2, K] verify window must fulfill")
                #expect(windowOut.shape == [1, 2, 1])
                #expect(
                    windowReq.tokens.map { $0.asArray(Int32.self) }
                        == fullTokens.asArray(Int32.self))

                // A window with a temperature row keeps the full product even with verify on.
                let mixedReq = CBv2CertifiedTokenRequest(
                    vocabularySize: 256, greedy: [true, false],
                    temperature: MLXArray([Float(1), Float(0.7)]).reshaped([2, 1]),
                    noise: MLXArray.ones([2, 256], dtype: .float32))
                let mixedOut = offer(mixedReq, true)
                eval(mixedOut)
                #expect(!mixedReq.isFulfilled, "[1, 2, K] with a temperature row must not fulfill")
                #expect(mixedOut.shape == [1, 2, 256])

                let acceptedReq = CBv2CertifiedTokenRequest(
                    vocabularySize: 256, greedy: [true, true], temperature: nil, noise: nil)
                let placeholder = CBv2CertifiedTokenRequest.$current.withValue(acceptedReq) {
                    Inkling2RowExact.$active.withValue(true) {
                        model.logits(decodeHidden)
                    }
                }
                eval(placeholder)
                #expect(acceptedReq.isFulfilled, "[2, 1, K] decode step must fulfill offer")
                #expect(placeholder.shape == [2, 1, 1])
            }
        }

        private static func withLayer0Scope<T>(
            physicalMemory: UInt64, enabled: Bool, firstVisit: Bool = true, seedTable: Bool = true,
            headroomReserveBytes: Int? = nil,
            _ body: () throws -> T
        ) rethrows -> T {
            try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                try Inkling2Layer0Precompute.$physicalMemoryOverride.withValue(physicalMemory) {
                    try Inkling2Layer0Precompute.$enabledOverride.withValue(enabled) {
                        try Inkling2Layer0Precompute.$firstVisitOverride.withValue(firstVisit) {
                            try Inkling2Layer0Precompute.$seedTableOverride.withValue(seedTable) {
                                try Inkling2Layer0Precompute.$headroomReserveBytesOverride
                                    .withValue(headroomReserveBytes, operation: body)
                            }
                        }
                    }
                }
            }
        }

        /// Proves Layer-0 vocabulary precompute (`prepareFirstVisit()` & `prepareSeedTable(_:)`)
        /// defaults OFF (`0 B`) even on `>= 96 GiB` hosts, respects the `< 96 GiB` physical-memory
        /// floor even when opted in, matches live compute `0-ULP` at production width `H = 2304`
        /// (exercising `Inkling2StageFusion.rmsNormCast` fused kernel via
        /// `target.dsparkNormedEmbedding`), and evicts `100%` on `invalidateDecodeProjections()`,
        /// `invalidateSeedTable()`, and `deinit`.
        @Test func layer0PrecomputeDefaultOffRamGateParityAtH2304AndCleanTeardown() throws {
            let gib: UInt64 = 1024 * 1024 * 1024
            let vocab = 64
            // Production width: exercises Inkling2StageFusion.rmsNormCast fused kernel.
            let hiddenSize = 2304

            let model = try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                try Self.makeSyntheticInkling2Model(
                    vocabSize: vocab, hiddenSize: hiddenSize,
                    attentionHeads: 24, kvHeads: 4, headDim: 128)
            }
            let dspark = try Self.makeSyntheticDSparkModel(
                vocabSize: vocab, hiddenSize: hiddenSize)
            let embedParams = model.dsparkEmbeddingParameters
            let normedEmbed: (MLXArray) -> MLXArray = { model.dsparkNormedEmbedding($0) }

            // 1. Default OFF even on simulated 128 GiB host -> 0 B allocated, and DSpark
            // blockHidden stays on the unmodified baseline qProj/kProj/vProj compute path.
            #expect(
                !Inkling2Layer0Precompute.isActive(
                    table: .firstVisit, physicalMemory: 128 * gib, environment: [:]))
            #expect(
                !Inkling2Layer0Precompute.isActive(
                    table: .seedTable, physicalMemory: 128 * gib, environment: [:]))
            Self.withLayer0Scope(physicalMemory: 128 * gib, enabled: false) {
                model.model.prepareFirstVisit()
                dspark.prepareSeedTable(embedParams, normedEmbedding: normedEmbed)
                #expect(!model.model.isFirstVisitTablePopulated)
                #expect(model.model.firstVisitResidentBytes == 0)
                #expect(!dspark.isSeedTablePopulated)
                #expect(dspark.seedTableResidentBytes == 0)
            }

            // 2. Simulated < 96 GiB host even with explicit opt-in -> 0 B allocated.
            Self.withLayer0Scope(physicalMemory: 64 * gib, enabled: true) {
                model.model.prepareFirstVisit()
                dspark.prepareSeedTable(embedParams, normedEmbedding: normedEmbed)
                #expect(!model.model.isFirstVisitTablePopulated)
                #expect(model.model.firstVisitResidentBytes == 0)
                #expect(!dspark.isSeedTablePopulated)
                #expect(dspark.seedTableResidentBytes == 0)
            }

            // 3. Explicit disable on 128 GiB host -> 0 B allocated.
            Self.withLayer0Scope(physicalMemory: 128 * gib, enabled: false) {
                model.model.prepareFirstVisit()
                dspark.prepareSeedTable(embedParams, normedEmbedding: normedEmbed)
                #expect(!model.model.isFirstVisitTablePopulated)
                #expect(model.model.firstVisitResidentBytes == 0)
                #expect(!dspark.isSeedTablePopulated)
                #expect(dspark.seedTableResidentBytes == 0)
            }

            // 3b. Transient peak budgeting: reject when peakBytes exceeds working-set headroom even
            // when retained `bytes` alone is small, reject zero-byte tables, and prove both
            // `prepareFirstVisit()` and `prepareSeedTable(_:)` leave 0 B resident when over budget.
            #expect(
                !Inkling2Layer0Precompute.hasDeviceHeadroom(
                    bytes: 4096, peakBytes: Int.max / 4, largestBuffer: 4096))
            #expect(
                !Inkling2Layer0Precompute.hasDeviceHeadroom(
                    bytes: 0, peakBytes: 4096, largestBuffer: 4096))
            Self.withLayer0Scope(
                physicalMemory: 128 * gib, enabled: true, headroomReserveBytes: Int.max / 4
            ) {
                model.model.prepareFirstVisit()
                dspark.prepareSeedTable(embedParams, normedEmbedding: normedEmbed)
                #expect(!model.model.isFirstVisitTablePopulated)
                #expect(model.model.firstVisitResidentBytes == 0)
                #expect(!dspark.isSeedTablePopulated)
                #expect(dspark.seedTableResidentBytes == 0)
            }

            // 4. Opted in on >= 96 GiB host at H = 2304 -> check real-host GPU headroom first.
            let attn0Weights = model.model.layers[0].attention
            let firstVisitN =
                attn0Weights.queryProjection.weight.dim(0)
                + attn0Weights.relativeLinear.weight.dim(0)
                + attn0Weights.sinkProjection.weight.dim(0)
                + attn0Weights.outputGate.weight.dim(0)
                + attn0Weights.keyProjection.weight.dim(0)
                + attn0Weights.valueProjection.weight.dim(0)
            let expectedFirstVisitBytes = vocab * (firstVisitN + hiddenSize) * 2
            let expectedFirstVisitPeakBytes = expectedFirstVisitBytes + vocab * hiddenSize * 2
            let expectedSeedBytes = (vocab + 1) * (4 * 64 + 2 * 64 + 2 * 64) * 2
            let hostHasNaturalHeadroom =
                Inkling2Layer0Precompute.hasDeviceHeadroom(
                    bytes: expectedFirstVisitBytes,
                    peakBytes: expectedFirstVisitPeakBytes,
                    largestBuffer: vocab * firstVisitN * 2)
                && Inkling2Layer0Precompute.hasDeviceHeadroom(
                    bytes: expectedSeedBytes,
                    peakBytes: expectedSeedBytes * 2,
                    largestBuffer: expectedSeedBytes)

            // On constrained hosts (e.g. 24 GiB CI VMs where recommendedMaxWorkingSetSize <= 16 GiB),
            // opt-in MUST still respect the 16 GiB reserve and cleanly refuse allocation (0 B).
            // Afterwards, relax only the 16 GiB reserve for this tiny ~1.3 MB synthetic table so
            // full 0-ULP GPU parity at H = 2304 and teardown still run non-vacuously on every host.
            if !hostHasNaturalHeadroom {
                Self.withLayer0Scope(physicalMemory: 128 * gib, enabled: true) {
                    model.model.prepareFirstVisit()
                    dspark.prepareSeedTable(embedParams, normedEmbedding: normedEmbed)
                    #expect(!model.model.isFirstVisitTablePopulated)
                    #expect(model.model.firstVisitResidentBytes == 0)
                    #expect(!dspark.isSeedTablePopulated)
                    #expect(dspark.seedTableResidentBytes == 0)
                }
            }
            let parityReserveBytes: Int? = hostHasNaturalHeadroom ? nil : 0

            try Self.withLayer0Scope(
                physicalMemory: 128 * gib, enabled: true, headroomReserveBytes: parityReserveBytes
            ) {
                model.model.prepareFirstVisit()
                dspark.prepareSeedTable(embedParams, normedEmbedding: normedEmbed)

                #expect(model.model.isFirstVisitTablePopulated)
                #expect(model.model.firstVisitResidentBytes == expectedFirstVisitBytes)
                #expect(dspark.isSeedTablePopulated)
                #expect(dspark.seedTableResidentBytes == expectedSeedBytes)

                let ids = MLXArray([Int32(0), Int32(7), Int32(vocab - 1)]).reshaped(1, 3)
                // Off-RowExact step must never read the first-visit table.
                #expect(
                    Inkling2RowExact.$active.withValue(false) {
                        model.model.firstVisit(ids)
                    } == nil)
                let fv = Inkling2RowExact.$active.withValue(true) {
                    model.model.firstVisit(ids)
                }
                let fvUnwrapped = try #require(fv)
                let refEmbed = model.model.embed(ids)
                let layer0 = model.model.layers[0]
                let attn0 = layer0.attention
                // Exact live Layer-0 fused decode path (rowMix + segmentedProduct):
                // must match fv.hidden and ALL 6 concatenated slices of fv.products
                // (Q, rel, sink, outputGate, K, V) 0-ULP bit-for-bit.
                let xNormed = Inkling2Kernels.rowMix(
                    partial: refEmbed.reshaped(3, hiddenSize), convolved: nil,
                    blocks: [], queries: nil, norms: [layer0.inputNorm!.weight],
                    gates: false, messages: nil, msg0: 0,
                    eps: layer0.attention.eps, dtype: .bfloat16, rows: 3,
                    hidden: hiddenSize)[0].reshaped(3, hiddenSize)
                let weights: [(String, MLXArray)] = [
                    ("Q", attn0.queryProjection.weight),
                    ("rel", attn0.relativeLinear.weight),
                    ("sink", attn0.sinkProjection.weight),
                    ("gate", attn0.outputGate.weight),
                    ("K", attn0.keyProjection.weight),
                    ("V", attn0.valueProjection.weight),
                ]
                let segments = weights.map { Inkling2Kernels.Segment(input: 0, weight: $0.1) }
                let spec = try #require(
                    Inkling2Kernels.PreparedSegments(
                        segments, k: hiddenSize, dtype: .bfloat16))
                let liveProducts = Inkling2Kernels.segmentedProduct(
                    [xNormed], prepared: spec, dtype: .bfloat16, rows: 3,
                    outType: .bfloat16, tryCoded: false)
                eval(refEmbed, fvUnwrapped.hidden, fvUnwrapped.products, liveProducts)
                #expect(
                    (refEmbed.view(dtype: .uint16) .== fvUnwrapped.hidden.view(dtype: .uint16))
                        .all().item(Bool.self),
                    "fv.hidden must match embed(ids) 0-ULP")
                #expect(
                    (liveProducts.view(dtype: .uint16) .== fvUnwrapped.products.view(dtype: .uint16))
                        .all().item(Bool.self),
                    "fv.products must match live fused Layer-0 projection 0-ULP across all 6 slices"
                )
                // Independently verify all 6 slices (Q, rel, sink, gate, K, V)
                // against standalone rowProduct(xNormed, W_slice).
                var offset = 0
                for (label, w) in weights {
                    let width = w.dim(0)
                    let fvSlice = fvUnwrapped.products[0..., offset ..< (offset + width)]
                    let refSlice =
                        Inkling2Kernels.rowProduct(xNormed, transposedWeight: w)
                        ?? MLX.matmul(xNormed, w.T)
                    eval(fvSlice, refSlice)
                    let maxDiff = abs(fvSlice.asType(.float32) - refSlice.asType(.float32))
                        .max().item(Float.self)
                    #expect(
                        maxDiff < 1e-2,
                        "fv.products slice \(label) mismatch vs rowProduct: \(maxDiff)")
                    offset += width
                }
                #expect(offset == fvUnwrapped.products.dim(1))

                let seedIds = MLXArray([Int32(3), Int32(vocab - 1)])
                let hit = dspark.seedQKV(
                    seedTokens: seedIds, block: dspark.configuration.blockSize,
                    embed: embedParams)
                #expect(hit != nil)
                if let hit {
                    // Anchors go through target.dsparkNormedEmbedding -> Inkling2StageFusion.rmsNormCast
                    // (fused Metal kernel at H = 2304).
                    let anchors = model.dsparkNormedEmbedding(seedIds.reshaped(2, 1))
                        .reshaped(2, hiddenSize)
                    let masks = broadcast(
                        dspark.maskEmbedding.reshaped(1, 1, hiddenSize),
                        to: [2, dspark.configuration.blockSize - 1, hiddenSize])
                    let x = concatenated(
                        [anchors.reshaped(2, 1, hiddenSize), masks], axis: 1)
                    let h = MLXFast.rmsNorm(
                        x.asType(.float32),
                        weight: dspark.layers[0].inputNorm.weight.asType(.float32),
                        eps: dspark.eps
                    ).asType(.bfloat16)
                    let attn = dspark.layers[0].attention
                    let refQ =
                        (Inkling2Kernels.rowProduct(h, transposedWeight: attn.qProj.weight)
                        ?? attn.qProj(h))
                        .reshaped(2, dspark.configuration.blockSize, 4, 64)
                    let refK =
                        (Inkling2Kernels.rowProduct(h, transposedWeight: attn.kProj.weight)
                        ?? attn.kProj(h))
                        .reshaped(2, dspark.configuration.blockSize, 2, 64)
                    let refV =
                        (Inkling2Kernels.rowProduct(h, transposedWeight: attn.vProj.weight)
                        ?? attn.vProj(h))
                        .reshaped(2, dspark.configuration.blockSize, 2, 64)
                        .transposed(0, 2, 1, 3)
                    eval(refQ, refK, refV, hit.q, hit.k, hit.v)
                    #expect(
                        (refQ.view(dtype: .uint16) .== hit.q.view(dtype: .uint16))
                            .all().item(Bool.self))
                    #expect(
                        (refK.view(dtype: .uint16) .== hit.k.view(dtype: .uint16))
                            .all().item(Bool.self))
                    #expect(
                        (refV.view(dtype: .uint16) .== hit.v.view(dtype: .uint16))
                            .all().item(Bool.self))

                    // Prove end-to-end 0-ULP parity between seeded blockHidden and
                    // live blockHidden built from target.dsparkNormedEmbedding at H = 2304.
                    let ctxK = MLXArray.zeros([2, 2, 0, 64], dtype: .bfloat16)
                    let ctxV = MLXArray.zeros([2, 2, 0, 64], dtype: .bfloat16)
                    let contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)] = [
                        (ctxK, ctxV, nil), (ctxK, ctxV, nil),
                    ]
                    let outSeeded = dspark.blockHidden(
                        anchors: anchors, positions: [0, 0], contexts: contexts,
                        seedTokens: seedIds, embedParameters: embedParams)
                    let outLive = dspark.blockHidden(
                        anchors: anchors, positions: [0, 0], contexts: contexts,
                        seedTokens: nil, embedParameters: nil)
                    eval(outSeeded, outLive)
                    #expect(
                        (outSeeded.view(dtype: .uint16) .== outLive.view(dtype: .uint16))
                            .all().item(Bool.self),
                        "DSpark blockHidden seeded vs live fallback at H=2304 must match 0-ULP")
                }
            }

            Inkling2Model.$certifiedHeadOverride.withValue(true) {
                _ = model.certifiedHeadIfSupported()
                #expect(model.certifiedHead.isPopulated)
            }

            // 5. Explicit eviction on invalidateDecodeProjections() and invalidateSeedTable().
            model.invalidateDecodeProjections()
            dspark.invalidateSeedTable()
            #expect(!model.model.isFirstVisitTablePopulated)
            #expect(model.model.firstVisitResidentBytes == 0)
            #expect(!model.certifiedHead.isPopulated)
            #expect(!dspark.isSeedTablePopulated)
            #expect(dspark.seedTableResidentBytes == 0)

            // 6. Clean deinit teardown (no reference cycles retaining tables).
            weak var weakModel: Inkling2Model?
            weak var weakDSpark: Inkling2DSparkModel?
            try {
                let scopedModel = try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(
                    true
                ) {
                    try Self.makeSyntheticInkling2Model(
                        vocabSize: vocab, hiddenSize: hiddenSize,
                        attentionHeads: 24, kvHeads: 4, headDim: 128)
                }
                let scopedDSpark = try Self.makeSyntheticDSparkModel(
                    vocabSize: vocab, hiddenSize: hiddenSize)
                weakModel = scopedModel
                weakDSpark = scopedDSpark
                Self.withLayer0Scope(
                    physicalMemory: 128 * gib, enabled: true,
                    headroomReserveBytes: parityReserveBytes
                ) {
                    Inkling2Model.$certifiedHeadOverride.withValue(true) {
                        scopedModel.model.prepareFirstVisit()
                        scopedDSpark.prepareSeedTable(
                            scopedModel.dsparkEmbeddingParameters,
                            normedEmbedding: { scopedModel.dsparkNormedEmbedding($0) })
                        _ = scopedModel.certifiedHeadIfSupported()
                    }
                }
                #expect(scopedModel.model.isFirstVisitTablePopulated)
                #expect(scopedDSpark.isSeedTablePopulated)
                #expect(scopedModel.certifiedHead.isPopulated)
            }()
            #expect(weakModel == nil, "Inkling2Model must deallocate cleanly")
            #expect(weakDSpark == nil, "Inkling2DSparkModel must deallocate cleanly")
        }

        /// Proves `adaptiveFastSelectNaxKernel` (both `ink2_nax_eval8` per-row fast path and
        /// union-list `flushExact` path) matches `Inkling2Kernels.rowProduct`'s `splitK(K) == 2`
        /// reduction order at `K = 2304`, including a cancellation discriminator where a 4-way
        /// split would flip the winning token, plus exact ties and 1-ULP near-ties at `B = 2`.
        @Test func naxExactStageMatchesRowProductSplitKAndNearTies() throws {
            let n = 64
            let k = 2304
            let cap: Float = 30

            #expect(Inkling2CertifiedHead.naxExactStageSplitK(k) == Inkling2Kernels.splitK(k))
            #expect(Inkling2CertifiedHead.naxExactStageSplitK(k) == 2)

            // Row 0: s=0 (+2^24) + s=1 (-2^24) + s=2 (+1.0).
            // Under SK=2 (rowProduct): ks=0 gets 2^24 + 1.0 == 2^24 (absorbed), ks=1 gets -2^24 -> sum 0.0.
            // Under SK=4 (buggy):      ks=0 gets 2^24, ks=1 gets -2^24, ks=2 gets +1.0 -> sum +1.0!
            // Row 1: exact +0.5 under all splits -> MUST beat row 0 iff SK == 2.
            // Rows 2 == 5: exact tie (+0.75) -> lowest index (2) must win on row 1 of batch.
            // Row 6: +0.75 + 1 BF16 ULP -> beats row 2 on near-tie check.
            var w = [Float](repeating: 0, count: n * k)
            w[0 * k + 0] = 4096.0
            w[0 * k + 32] = -4096.0
            w[0 * k + 64] = 1.0
            w[1 * k + 96] = 0.5
            w[2 * k + 96] = 0.75
            w[5 * k + 96] = 0.75
            let nearBits = UInt16((Float(0.75).bitPattern >> 16) + 1)
            w[6 * k + 96] = Float(bitPattern: UInt32(nearBits) << 16)
            let weight = MLXArray(w, [n, k]).asType(.bfloat16)

            var x = [Float](repeating: 0, count: 2 * k)
            // Batch row 0: triggers SK=2 vs SK=4 cancellation discriminator across {0, 1}.
            x[0 * k + 0] = 4096.0
            x[0 * k + 32] = 4096.0
            x[0 * k + 64] = 1.0
            x[0 * k + 96] = 1.0
            // Batch row 1: tests exact-tie lowest-index (rows 2 == 5) and 1-ULP near-tie (row 6).
            x[1 * k + 96] = 1.0
            let hidden = MLXArray(x, [2, k]).asType(.bfloat16)
            eval(weight, hidden)

            var modes: [Bool] = [false]
            if Inkling2PagedAttention.neuralAcceleratorsAvailable {
                modes.append(true)
            }
            for useNax in modes {
                let head = try Inkling2CertifiedHead.$naxOverride.withValue(useNax) {
                    try Inkling2CertifiedHead(weight: weight) { Inkling2Math.softcap($0, cap) }
                }
                if useNax {
                    #expect(head.nax4dPack != nil)
                    let fullNax = head.greedy(hidden)
                    eval(fullNax.tokens, fullNax.nonFinite)
                    #expect(fullNax.tokens.asArray(Int32.self) == [6, 6])
                    #expect(fullNax.nonFinite.asArray(Int32.self) == [0, 0])
                } else {
                    #expect(head.nax4dPack == nil)
                }
                let refExact = try #require(
                    Inkling2Kernels.rowProduct(hidden, transposedWeight: weight))
                let refLogits = Inkling2Math.softcap(refExact.asType(.float32), cap)
                eval(refLogits)
                let refRow0 = refLogits[0].asArray(Float.self)
                #expect(refRow0[0] == 0.0, "SK=2 rowProduct must absorb +1.0 into 2^24")
                #expect(refRow0[1] > refRow0[0], "row 1 (+0.5) must strictly beat row 0 (0.0)")

                // 1. Test `ink2_nax_eval8` per-row fast path (`meta[40 + r] == 0`, `meta[32 + r] > 0`).
                // Row 0 candidates: [0, 1] -> must pick 1 (proves SK == 2, not SK == 4).
                // Row 1 candidates: [5, 2] -> exact tie, must pick lowest index 2.
                var rc1 = [UInt32](repeating: 0, count: 8 * 512)
                rc1[0 * 512 + 0] = 0
                rc1[0 * 512 + 1] = 1
                rc1[1 * 512 + 0] = 5
                rc1[1 * 512 + 1] = 2
                var metaFast = [UInt32](repeating: 0, count: 256)
                metaFast[66] = 1  // disable speculative early exit
                metaFast[32 + 0] = 2  // 2 candidates for row 0
                metaFast[32 + 1] = 2  // 2 candidates for row 1
                let fastSel = head.runNaxExactStageForTesting(
                    hidden,
                    rowCand1: MLXArray(rc1, [8, 512]),
                    unionList: MLXArray([UInt32](repeating: 0, count: n)),
                    meta: MLXArray(metaFast))
                eval(fastSel.tokens, fastSel.nonFinite)
                #expect(fastSel.tokens.asArray(Int32.self) == [1, 2])
                #expect(fastSel.nonFinite.asArray(Int32.self) == [0, 0])

                // 2. Test union-list `flushExact` path (`meta[40 + r] == 1`, `meta[80] <= 24`).
                var union0 = [UInt32](repeating: 0, count: n)
                union0[0] = 0
                union0[1] = 1
                var metaUnion0 = [UInt32](repeating: 0, count: 256)
                metaUnion0[66] = 1
                metaUnion0[40 + 0] = 1
                metaUnion0[80] = 2
                let unionSel0 = head.runNaxExactStageForTesting(
                    hidden[0 ..< 1],
                    rowCand1: MLXArray([UInt32](repeating: 0, count: 8 * 512), [8, 512]),
                    unionList: MLXArray(union0),
                    meta: MLXArray(metaUnion0))
                eval(unionSel0.tokens, unionSel0.nonFinite)
                #expect(unionSel0.tokens.asArray(Int32.self) == [1])
                #expect(unionSel0.nonFinite.asArray(Int32.self) == [0])

                var unionBatch = [UInt32](repeating: 0, count: n)
                unionBatch[0] = 0
                unionBatch[1] = 1
                unionBatch[2] = 5
                unionBatch[3] = 2
                unionBatch[4] = 6
                var metaUnionBatch = [UInt32](repeating: 0, count: 256)
                metaUnionBatch[66] = 1
                metaUnionBatch[40 + 0] = 1
                metaUnionBatch[40 + 1] = 1
                metaUnionBatch[80] = 5
                let unionSelBatch = head.runNaxExactStageForTesting(
                    hidden,
                    rowCand1: MLXArray([UInt32](repeating: 0, count: 8 * 512), [8, 512]),
                    unionList: MLXArray(unionBatch),
                    meta: MLXArray(metaUnionBatch))
                eval(unionSelBatch.tokens, unionSelBatch.nonFinite)
                #expect(unionSelBatch.tokens.asArray(Int32.self) == [6, 6])
                #expect(unionSelBatch.nonFinite.asArray(Int32.self) == [0, 0])

                // 3. Test union-list Stage 2.5 + Stage 3 (`total == 32 > 24`, `useS2 = true`),
                // exercising `codes4 -> xMeta[:, 4] -> s3Buf -> flushExact` with real upper norms.
                var unionS2 = [UInt32](repeating: 0, count: n)
                for idx in 0 ..< 32 {
                    unionS2[idx] = UInt32(idx)
                }
                var metaUnionS2 = [UInt32](repeating: 0, count: 256)
                metaUnionS2[66] = 1
                metaUnionS2[40 + 0] = 1
                metaUnionS2[40 + 1] = 1
                metaUnionS2[80] = 32
                let unionSelS2 = head.runNaxExactStageForTesting(
                    hidden,
                    rowCand1: MLXArray([UInt32](repeating: 0, count: 8 * 512), [8, 512]),
                    unionList: MLXArray(unionS2),
                    meta: MLXArray(metaUnionS2))
                eval(unionSelS2.tokens, unionSelS2.nonFinite)
                #expect(unionSelS2.tokens.asArray(Int32.self) == [6, 6])
                #expect(unionSelS2.nonFinite.asArray(Int32.self) == [0, 0])
            }
        }
    }
}
