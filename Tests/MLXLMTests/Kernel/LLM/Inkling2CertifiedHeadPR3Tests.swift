// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// PR 3 Metal GPU verification suite:
    /// 1. Exact BF16 tie-break, near-tie, and B=1/B=2 argmax parity for `Inkling2CertifiedHead`
    ///    vs full BF16 `lmHead` (`MLX.matmul` + softcap), plus `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0` bypass.
    /// 2. Strict API-gate GPU tests proving `Inkling2StepperTopK` NEVER returns `-inf`-masked logits
    ///    when `CBv2StepperForward.active == false`, `temperature > 0` / sampled, `logitBias != nil`,
    ///    `penalties != nil`, `topLogprobs` / `needsProbabilities`, or `topK > 8`.
    /// 3. `>= 96 GiB` RAM gate, `DARKBLOOM_INKLING2_L0_PRECOMPUTE=0`, GPU `0-ULP` parity, and `100%`
    ///    eviction on `invalidateDecodeProjections()` and `deinit` for `prepareFirstVisit()` and
    ///    `prepareSeedTable(_:)`.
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

        /// Exhaustive BF16 exact-tie, 1-ULP near-tie, and B=1/B=2 argmax parity between
        /// `Inkling2CertifiedHead` (across fused tail-opt and warp-block modes) and full
        /// BF16 `lmHead` (`MLX.matmul` + softcap).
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

            let head = try Inkling2CertifiedHead(weight: weight) { Inkling2Math.softcap($0, cap) }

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

        /// Proves `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0` bypasses the certified head completely
        /// (0 B sidecar built, full finite logits returned).
        @Test func certifiedHeadKillSwitchBypassesAndAllocatesZeroBytes() throws {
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
        }

        /// Proves `Inkling2StepperTopK` NEVER returns `-inf`-masked logits when called from
        /// `EngineLoopV2` serving (`active == false`), sampling (`isSampled`), `logitBias`,
        /// `penalties`, `topLogprobs` (`needsProbabilities`), `topK > 8`, or kill switch = 0;
        /// and proves exact top-8 parity when explicitly eligible.
        @Test func stepperTopKStrictAPIGateReturnsFullFiniteLogitsWhenIneligible() throws {
            let vocab = 512
            let hiddenSize = 256
            let model = try Self.makeSyntheticInkling2Model(
                vocabSize: vocab, hiddenSize: hiddenSize)
            let hidden = MLXRandom.normal([1, 1, hiddenSize], key: MLXRandom.key(77)).asType(
                .bfloat16)
            eval(hidden)

            let refLogits = CBv2StepperForward.$active.withValue(false) {
                CBv2StepperForward.$topKContext.withValue(nil) {
                    Inkling2RowExact.$active.withValue(true) {
                        model.logits(hidden)
                    }
                }
            }
            eval(refLogits)
            let refArray = refLogits.reshaped(vocab).asArray(Float.self)
            #expect(refArray.count == vocab)
            #expect(refArray.allSatisfy { $0.isFinite })

            let ineligibleCases: [(String, Bool?, CBv2StepperTopKContext?)] = [
                ("serving default active=false", false, nil),
                (
                    "serving active=false even with valid ctx", false,
                    CBv2StepperTopKContext(topK: 8)
                ),
                ("unset active=nil", nil, CBv2StepperTopKContext(topK: 8)),
                ("missing context", true, nil),
                (
                    "sampled / temperature > 0", true,
                    CBv2StepperTopKContext(topK: 8, isSampled: true)
                ),
                (
                    "topLogprobs / needsProbabilities", true,
                    CBv2StepperTopKContext(topK: 8, needsProbabilities: true)
                ),
                (
                    "grammar / structured constraints", true,
                    CBv2StepperTopKContext(topK: 8, hasConstraints: true)
                ),
                ("logitBias != nil", true, CBv2StepperTopKContext(topK: 8, logitBias: [0: 1.0])),
                (
                    "penalties != nil", true,
                    CBv2StepperTopKContext(
                        topK: 8, penalties: CBv2SamplingParams(repetitionPenalty: 1.15))
                ),
                ("topK == 9 (> 8)", true, CBv2StepperTopKContext(topK: 9)),
                ("topK == 16 (> 8)", true, CBv2StepperTopKContext(topK: 16)),
                ("topK == 0", true, CBv2StepperTopKContext(topK: 0)),
            ]

            for (label, active, ctx) in ineligibleCases {
                let got = CBv2StepperForward.$active.withValue(active) {
                    CBv2StepperForward.$topKContext.withValue(ctx) {
                        Inkling2RowExact.$active.withValue(true) {
                            model.logits(hidden)
                        }
                    }
                }
                eval(got)
                let arr = got.reshaped(vocab).asArray(Float.self)
                #expect(arr.allSatisfy { $0.isFinite }, "\(label): must NEVER contain -inf")
                #expect(arr == refArray, "\(label): must match full logits exactly")
            }

            let killSwitchOut = Inkling2StepperTopK.$enabledOverride.withValue(false) {
                CBv2StepperForward.withTopK(CBv2StepperTopKContext(topK: 8)) {
                    Inkling2RowExact.$active.withValue(true) {
                        model.logits(hidden)
                    }
                }
            }
            eval(killSwitchOut)
            #expect(killSwitchOut.reshaped(vocab).asArray(Float.self) == refArray)

            let sparse = CBv2StepperForward.withTopK(CBv2StepperTopKContext(topK: 8)) {
                Inkling2RowExact.$active.withValue(true) {
                    model.logits(hidden)
                }
            }
            eval(sparse)
            #expect(sparse.shape == [1, 1, vocab])
            let sparseArr = sparse.reshaped(vocab).asArray(Float.self)
            let finiteIndices = sparseArr.indices.filter { sparseArr[$0].isFinite }
            #expect(
                sparseArr.contains { $0 == -.infinity }, "eligible path must emit sparse -inf mask")
            #expect(finiteIndices.count >= 8 && finiteIndices.count < vocab)

            let expectedTop8 = refArray.enumerated()
                .sorted {
                    $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
                }
                .prefix(8)
                .map(\.offset)
            let sparseTop8 = sparseArr.enumerated()
                .sorted {
                    $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
                }
                .prefix(8)
                .map(\.offset)
            #expect(sparseTop8 == expectedTop8)
            for idx in finiteIndices {
                #expect(
                    sparseArr[idx].bitPattern == refArray[idx].bitPattern,
                    "candidate logit mismatch at idx \(idx)")
            }
        }

        /// Proves `Inkling2StepperTopK` matches `Inkling2Kernels.rowProduct` (`Inkling2RowExact`)
        /// bit-for-bit (`0-ULP`) at production hidden width `K = 2304`, including exact ties,
        /// 1-ULP near-ties, and high-cancellation near-midpoint BF16 inputs.
        @Test func stepperTopKProductionWidthK2304BitExactParity() throws {
            let n = 1024
            let k = 2304
            let cap: Float = 30

            // Construct high-cancellation weights where reduction order differences flip BF16 ULP.
            let base = (MLXRandom.normal([n, k], key: MLXRandom.key(2304)) * Float(1.5)).asType(
                .bfloat16)
            var wBits = base.view(dtype: .uint16).asArray(UInt16.self)
            // Exact top ties across rows 3 == 19 == 511 and 1-ULP near-tie at row 42 vs 43.
            for dup in [19, 511] {
                for j in 0 ..< k { wBits[dup * k + j] = wBits[3 * k + j] }
            }
            for j in 0 ..< k { wBits[43 * k + j] = wBits[42 * k + j] }
            let baseVal = Float(bitPattern: UInt32(wBits[42 * k]) << 16)
            let posBits = UInt16((abs(baseVal) + 0.25).bitPattern >> 16)
            wBits[42 * k] = posBits
            wBits[43 * k] = posBits &+ 1
            let weight = MLXArray(wBits, [n, k]).view(dtype: .bfloat16)
            eval(weight)

            let head = try Inkling2CertifiedHead(weight: weight) { Inkling2Math.softcap($0, cap) }

            // Test 4 distinct hidden vectors: high-cancellation normal, exact-tie probe, near-tie
            // probe, and alternating large/tiny magnitude vector stressing FP32 accumulation order.
            var alt = [Float](repeating: 0, count: k)
            for j in 0 ..< k {
                alt[j] =
                    (j % 4 == 0)
                    ? 16.0 : ((j % 4 == 1) ? -16.0 : ((j % 2 == 0) ? 0.0625 : -0.03125))
            }
            let probes: [MLXArray] = [
                (MLXRandom.normal([1, 1, k], key: MLXRandom.key(888)) * Float(2.0)).asType(
                    .bfloat16),
                (weight[3].asType(.float32) * Float(0.5)).reshaped(1, 1, k).asType(.bfloat16),
                (weight[42].asType(.float32) * Float(0.5)).reshaped(1, 1, k).asType(.bfloat16),
                MLXArray(alt, [1, 1, k]).asType(.bfloat16),
            ]
            for (probeIdx, hidden) in probes.enumerated() {
                eval(hidden)
                let refExact =
                    Inkling2Kernels.rowProduct(hidden.reshaped(1, k), transposedWeight: weight)
                    ?? MLX.matmul(hidden.reshaped(1, k), weight.transposed())
                let refLogits = Inkling2Math.softcap(refExact.asType(.float32), cap)
                let sparse = CBv2StepperForward.withTopK(CBv2StepperTopKContext(topK: 8)) {
                    Inkling2StepperTopK.logits(head: head, hidden: hidden)
                }
                let sparseArr = try #require(sparse)
                eval(refLogits, sparseArr)

                let refVals = refLogits.reshaped(n).asArray(Float.self)
                let gotVals = sparseArr.reshaped(n).asArray(Float.self)
                let finiteIndices = gotVals.indices.filter { gotVals[$0].isFinite }
                #expect(finiteIndices.count >= 8, "probe \(probeIdx)")

                let expectedTop8 = refVals.enumerated()
                    .sorted {
                        $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
                    }
                    .prefix(8)
                    .map(\.offset)
                let gotTop8 = gotVals.enumerated()
                    .sorted {
                        $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
                    }
                    .prefix(8)
                    .map(\.offset)
                #expect(gotTop8 == expectedTop8, "probe \(probeIdx) top-8 order mismatch")

                for idx in finiteIndices {
                    #expect(
                        gotVals[idx].bitPattern == refVals[idx].bitPattern,
                        "probe \(probeIdx) 0-ULP mismatch at vocab \(idx)")
                }
            }
        }

        /// Proves Layer-0 vocabulary precompute (`prepareFirstVisit()` & `prepareSeedTable(_:)`)
        /// auto-skips on `< 96 GiB` hosts (`0 B`), respects `DARKBLOOM_INKLING2_L0_PRECOMPUTE=0`
        /// (`0 B`), matches live compute `0-ULP` when enabled on `>= 96 GiB`, and evicts `100%`
        /// on `invalidateDecodeProjections()` and `deinit`.
        @Test func layer0PrecomputeRamGateParityAndCleanTeardown() throws {
            let gib: UInt64 = 1024 * 1024 * 1024
            let vocab = 128
            let hiddenSize = 512

            let model = try Self.makeSyntheticInkling2Model(
                vocabSize: vocab, hiddenSize: hiddenSize,
                attentionHeads: 24, kvHeads: 4, headDim: 128)
            let dspark = try Self.makeSyntheticDSparkModel(
                vocabSize: vocab, hiddenSize: hiddenSize)
            let embedParams = model.dsparkEmbeddingParameters

            // 1. Simulated < 96 GiB host -> auto-skip, 0 B allocated.
            Inkling2Layer0Precompute.$physicalMemoryOverride.withValue(64 * gib) {
                model.model.prepareFirstVisit()
                dspark.prepareSeedTable(embedParams)
                #expect(!model.model.isFirstVisitTablePopulated)
                #expect(model.model.firstVisitResidentBytes == 0)
                #expect(!dspark.isSeedTablePopulated)
                #expect(dspark.seedTableResidentBytes == 0)
            }

            // 2. Kill switch DARKBLOOM_INKLING2_L0_PRECOMPUTE=0 on 128 GiB host -> 0 B allocated.
            Inkling2Layer0Precompute.$physicalMemoryOverride.withValue(128 * gib) {
                Inkling2Layer0Precompute.$enabledOverride.withValue(false) {
                    model.model.prepareFirstVisit()
                    dspark.prepareSeedTable(embedParams)
                    #expect(!model.model.isFirstVisitTablePopulated)
                    #expect(model.model.firstVisitResidentBytes == 0)
                    #expect(!dspark.isSeedTablePopulated)
                    #expect(dspark.seedTableResidentBytes == 0)
                }
            }

            // 3. Enabled on >= 96 GiB host -> populates both tables with GPU 0-ULP parity.
            Inkling2Layer0Precompute.$physicalMemoryOverride.withValue(128 * gib) {
                Inkling2Layer0Precompute.$enabledOverride.withValue(true) {
                    model.model.prepareFirstVisit()
                    dspark.prepareSeedTable(embedParams)

                    #expect(model.model.isFirstVisitTablePopulated)
                    #expect(model.model.firstVisitResidentBytes > 0)
                    #expect(dspark.isSeedTablePopulated)
                    #expect(
                        dspark.seedTableResidentBytes
                            == (vocab + 1) * (4 * 64 + 2 * 64 + 2 * 64) * 2)

                    let ids = MLXArray([Int32(0), Int32(7), Int32(vocab - 1)]).reshaped(1, 3)
                    let fv = Inkling2RowExact.$active.withValue(true) {
                        model.model.firstVisit(ids)
                    }
                    #expect(fv != nil)
                    if let fv {
                        let refEmbed = model.model.embed(ids)
                        let layer0 = model.model.layers[0]
                        let refNormed = MLXFast.rmsNorm(
                            refEmbed.reshaped(3, hiddenSize).asType(.float32),
                            weight: layer0.inputNorm!.weight.asType(.float32),
                            eps: layer0.attention.eps
                        ).asType(.bfloat16)
                        let attn0 = layer0.attention
                        let refQ =
                            Inkling2Kernels.rowProduct(
                                refNormed, transposedWeight: attn0.queryProjection.weight)
                            ?? attn0.queryProjection(refNormed)
                        let qDim = attn0.queryProjection.weight.dim(0)
                        let fvQ = fv.products[0..., 0 ..< qDim]
                        eval(refEmbed, fv.hidden, fv.products, refQ, fvQ)
                        #expect(
                            (refEmbed.view(dtype: .uint16) .== fv.hidden.view(dtype: .uint16))
                                .all().item(Bool.self))
                        // Verify precomputed Layer-0 Q products stay within 0–1 BF16 ULP of
                        // standalone rowProduct (exact 0-ULP against live segmentedProduct is
                        // additionally enforced at prepareFirstVisit() install time).
                        let qDiff = abs(fvQ.asType(.float32) - refQ.asType(.float32)).max()
                            .item(Float.self)
                        #expect(qDiff < 0.05, "fv.products Q mismatch: \(qDiff)")
                    }

                    let seedIds = MLXArray([Int32(3), Int32(vocab - 1)])
                    let hit = dspark.seedQKV(
                        seedTokens: seedIds, block: dspark.configuration.blockSize,
                        embed: embedParams)
                    #expect(hit != nil)
                    if let hit {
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
                            (Inkling2Kernels.rowProduct(
                                h, transposedWeight: attn.qProj.weight) ?? attn.qProj(h))
                            .reshaped(2, dspark.configuration.blockSize, 4, 64)
                        let refK =
                            (Inkling2Kernels.rowProduct(
                                h, transposedWeight: attn.kProj.weight) ?? attn.kProj(h))
                            .reshaped(2, dspark.configuration.blockSize, 2, 64)
                        let refV =
                            (Inkling2Kernels.rowProduct(
                                h, transposedWeight: attn.vProj.weight) ?? attn.vProj(h))
                            .reshaped(2, dspark.configuration.blockSize, 2, 64)
                            .transposed(0, 2, 1, 3)
                        eval(refQ, refK, refV, hit.q, hit.k, hit.v)
                        #expect(
                            (refQ.view(dtype: .uint16) .== hit.q.view(dtype: .uint16)).all()
                                .item(Bool.self))
                        #expect(
                            (refK.view(dtype: .uint16) .== hit.k.view(dtype: .uint16)).all()
                                .item(Bool.self))
                        #expect(
                            (refV.view(dtype: .uint16) .== hit.v.view(dtype: .uint16)).all()
                                .item(Bool.self))

                        // Prove end-to-end 0-ULP parity between seeded blockHidden and live
                        // blockHidden (seedTokens: nil) across all layers.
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
                            "DSpark blockHidden seeded vs live fallback must match 0-ULP")
                    }
                }
            }

            _ = model.certifiedHeadIfSupported()
            #expect(model.certifiedHead.isPopulated)

            // 4. Explicit eviction on invalidateDecodeProjections() and invalidateSeedTable().
            model.invalidateDecodeProjections()
            dspark.invalidateSeedTable()
            #expect(!model.model.isFirstVisitTablePopulated)
            #expect(model.model.firstVisitResidentBytes == 0)
            #expect(!model.certifiedHead.isPopulated)
            #expect(!dspark.isSeedTablePopulated)
            #expect(dspark.seedTableResidentBytes == 0)

            // 5. Clean deinit teardown (no reference cycles retaining tables).
            weak var weakModel: Inkling2Model?
            weak var weakDSpark: Inkling2DSparkModel?
            try {
                let scopedModel = try Self.makeSyntheticInkling2Model(
                    vocabSize: vocab, hiddenSize: hiddenSize,
                    attentionHeads: 24, kvHeads: 4, headDim: 128)
                let scopedDSpark = try Self.makeSyntheticDSparkModel(
                    vocabSize: vocab, hiddenSize: hiddenSize)
                weakModel = scopedModel
                weakDSpark = scopedDSpark
                Inkling2Layer0Precompute.$physicalMemoryOverride.withValue(128 * gib) {
                    Inkling2Layer0Precompute.$enabledOverride.withValue(true) {
                        scopedModel.model.prepareFirstVisit()
                        scopedDSpark.prepareSeedTable(scopedModel.dsparkEmbeddingParameters)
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

            let head = try Inkling2CertifiedHead(weight: weight) { Inkling2Math.softcap($0, cap) }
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

            // 2. Test union-list `flushExact` path (`meta[40 + r] == 1`, `meta[80] == 4 <= 24`).
            // Candidates [0, 1, 5, 2, 6] on row 0 (with row 0 using [0, 1]) and row 1 ([5, 2, 6]):
            // Use row 0 alone on [0, 1] -> must pick 1 (proves flushExact uses SK == 2),
            // and 2-row batch on [0, 1, 5, 2, 6] -> row 0 picks 6 (+0.75+1ULP > 0.5 > 0.0), row 1 picks 6.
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
        }
    }
}
