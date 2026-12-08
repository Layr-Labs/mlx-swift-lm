import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// `Qwen4ExpNarrowQMV` (`qwen4_moe`, `DARKBLOOM_QWEN4_QMV_NARROW_TILE`):
    /// one-row calls of the GDN in-projection and out-projection on 1, 2 or 4
    /// output rows per SIMD group keep the bits of today's one-row route (the
    /// one-token QMV and the K-split kernel), and only `qwen4_moe` GDN mixers
    /// take it.
    @Suite(.serialized)
    struct Qwen4ExpNarrowQMVTests {
        typealias Support = Qwen4ExpKernelSupport

        static func bits(_ a: MLXArray) -> [UInt16] {
            eval(a)
            return a.view(dtype: .uint16).asArray(UInt16.self)
        }

        /// The A3B GDN banks (fused in-projection 12,352 x 2,048 and
        /// out-projection 2,048 x 4,096) at 8 and 4 bits, groups of 64 and
        /// 128, against the one-row route (`Qwen4ExpAffineQMV.tryMatmul`) and,
        /// for each, the dense one-token and K-split kernels themselves.
        @Test(arguments: [8, 4])
        func narrowTileKeepsTheOneRowRouteBits(bits: Int) throws {
            for (inputs, outputs) in [(2048, 12_352), (4096, 2048)] {
                for groupSize in [64, 128] {
                    let bank = Support.packed(
                        [outputs, inputs], bits: bits, groupSize: groupSize,
                        seed: UInt64(inputs + outputs + bits + groupSize))
                    for (seed, magnitude) in [(UInt64(3), Float(0.5)), (UInt64(5), Float(16))] {
                        let x = withRandomState(MLXRandom.RandomState(seed: seed)) {
                            (MLXRandom.normal([1, 1, inputs]) * magnitude).asType(.bfloat16)
                        }
                        let reference = try #require(
                            Qwen4ExpAffineQMV.tryMatmul(
                                x: x, weight: bank.weight, scales: bank.scales,
                                biases: bank.biases, bits: bits, groupSize: groupSize))
                        let want = Self.bits(reference)
                        for rps in [1, 2, 4] {
                            let narrow = try #require(
                                Qwen4ExpNarrowQMV.launchForTesting(
                                    x: x, weight: bank.weight, scales: bank.scales,
                                    biases: bank.biases, bits: bits, groupSize: groupSize,
                                    rps: rps))
                            #expect(narrow.shape == reference.shape)
                            #expect(
                                Self.bits(narrow) == want,
                                "K=\(inputs) N=\(outputs) bits=\(bits) gs=\(groupSize) rps=\(rps)")
                        }
                    }
                }
            }
        }

        /// The out-projection's K-split kernel and the dense one-token kernel
        /// agree with the tile at every RPS on the 8-bit bank (the route
        /// `tryMatmul` takes is the K-split one).
        @Test func narrowTileMatchesTheDenseAndKSplitKernels() throws {
            let (inputs, outputs, bits) = (4096, 2048, 8)
            #expect(Qwen4ExpAffineQMV.splitsRows(inputDim: inputs, outputDim: outputs, bits: bits))
            let bank = Support.packed([outputs, inputs], bits: bits, groupSize: 64, seed: 41)
            let x = withRandomState(MLXRandom.RandomState(seed: 43)) {
                (MLXRandom.normal([1, 1, inputs]) * 2).asType(.bfloat16)
            }
            let template: [(String, any KernelTemplateArg)] = [
                ("T", MLX.DType.bfloat16), ("BITS", bits), ("GS", 64), ("K_SIZE", inputs),
                ("N_SIZE", outputs), ("PACKS_PER_THREAD", 2),
            ]
            let tiles = outputs / 8
            let denseKernel = try #require(Qwen4ExpAffineQMVKernels.dense)
            let splitKernel = try #require(Qwen4ExpAffineQMVKernels.split)
            let dense = denseKernel(
                [x, bank.weight, bank.scales, bank.biases], template: template,
                grid: (32, 2 * tiles, 1), threadGroup: (32, 2, 1),
                outputShapes: [[1, 1, outputs]], outputDTypes: [.bfloat16])[0]
            let split = splitKernel(
                [x, bank.weight, bank.scales, bank.biases], template: template,
                grid: (32, 8 * tiles, 1), threadGroup: (32, 8, 1),
                outputShapes: [[1, 1, outputs]], outputDTypes: [.bfloat16])[0]
            #expect(Self.bits(split) == Self.bits(dense))
            for rps in [1, 2, 4] {
                let narrow = try #require(
                    Qwen4ExpNarrowQMV.launchForTesting(
                        x: x, weight: bank.weight, scales: bank.scales, biases: bank.biases,
                        bits: bits, groupSize: 64, rps: rps))
                #expect(Self.bits(narrow) == Self.bits(dense), "rps=\(rps)")
            }
        }

        /// The load-time check passes on the real banks, `tryApply` takes only
        /// one row of a covered bank, and the switch and model gate parse.
        @Test func selfCheckCoverageAndSwitches() throws {
            Qwen4ExpNarrowQMV.resetVerdictsForTesting()
            let inBank = Support.packed([12_352, 2048], bits: 8, groupSize: 64, seed: 51)
            let outBank = Support.packed([2048, 4096], bits: 8, groupSize: 64, seed: 53)
            let pre = Qwen4ExpNarrowQMV.$enabledOverride.withValue(true) {
                [
                    Qwen4ExpNarrowQMV.preCheck(
                        weight: inBank.weight, scales: inBank.scales, biases: inBank.biases,
                        bits: 8, groupSize: 64, role: .inProjection),
                    Qwen4ExpNarrowQMV.preCheck(
                        weight: outBank.weight, scales: outBank.scales, biases: outBank.biases,
                        bits: 8, groupSize: 64, role: .outProjection),
                ]
            }
            #expect(pre.map { $0.checked } == [1, 1])
            #expect(pre.map { $0.failed } == [0, 0])
            let one = MLXRandom.normal([1, 1, 2048]).asType(.bfloat16)
            let two = MLXRandom.normal([2, 1, 2048]).asType(.bfloat16)
            let window = MLXRandom.normal([1, 3, 2048]).asType(.bfloat16)
            Qwen4ExpNarrowQMV.$enabledOverride.withValue(true) {
                func apply(_ x: MLXArray, _ role: Qwen4ExpNarrowQMV.Role) -> MLXArray? {
                    let bank = role == .inProjection ? inBank : outBank
                    return Qwen4ExpNarrowQMV.tryApply(
                        x: x, weight: bank.weight, scales: bank.scales, biases: bank.biases,
                        bits: 8, groupSize: 64, role: role)
                }
                #expect(apply(one, .inProjection) != nil)
                #expect(apply(two, .inProjection) == nil, "multirow rows keep their route")
                #expect(apply(window, .inProjection) == nil, "verify windows keep their route")
                // The in-projection's input is not the out-projection's bank.
                #expect(apply(one, .outProjection) == nil)
            }
            Qwen4ExpNarrowQMV.$enabledOverride.withValue(false) {
                #expect(
                    Qwen4ExpNarrowQMV.tryApply(
                        x: one, weight: inBank.weight, scales: inBank.scales,
                        biases: inBank.biases, bits: 8, groupSize: 64, role: .inProjection)
                        == nil)
            }
            #expect(Qwen4ExpNarrowQMV.environmentKey == "DARKBLOOM_QWEN4_QMV_NARROW_TILE")
            #expect(Qwen4ExpNarrowQMV.enabled(environment: [:]))
            for value in ["0", "false", "no", "off", " OFF "] {
                #expect(
                    !Qwen4ExpNarrowQMV.enabled(
                        environment: [Qwen4ExpNarrowQMV.environmentKey: value]))
            }
            // Unset: A3B only. An on word: every Qwen4 family (Flash-Next
            // too). An off word: none. Never a non-Qwen4 model.
            let key = Qwen4ExpNarrowQMV.environmentKey
            for a3b in ["qwen4_moe", "qwen4_moe_text"] {
                #expect(Qwen4ExpNarrowQMV.applies(modelType: a3b, environment: [:]))
                #expect(Qwen4ExpNarrowQMV.applies(modelType: a3b, environment: [key: "on"]))
                #expect(!Qwen4ExpNarrowQMV.applies(modelType: a3b, environment: [key: "0"]))
            }
            for flashNext in ["qwen4_exp", "qwen4_exp_text"] {
                #expect(!Qwen4ExpNarrowQMV.applies(modelType: flashNext, environment: [:]))
                for on in ["1", "true", "yes", " On "] {
                    #expect(Qwen4ExpNarrowQMV.applies(modelType: flashNext, environment: [key: on]))
                }
                #expect(!Qwen4ExpNarrowQMV.applies(modelType: flashNext, environment: [key: "off"]))
            }
            for other in ["qwen3_5", "qwen3_5_moe", "qwen3_next"] {
                #expect(!Qwen4ExpNarrowQMV.applies(modelType: other, environment: [:]), "\(other)")
                #expect(
                    !Qwen4ExpNarrowQMV.applies(modelType: other, environment: [key: "1"]),
                    "\(other)")
            }
            #expect(!Qwen4ExpNarrowQMV.applies(modelType: nil, environment: [key: "1"]))
        }

        /// Only `qwen4_moe` GDN mixers set `qwen4NarrowTile`: Flash-Next
        /// (`qwen4_exp`) decoder layers and Qwen 3.5/3.6 mixers never do,
        /// even when asked without the Qwen4 L2 normalization.
        @Test func onlyQwen4MoEMixersSetTheNarrowTile() throws {
            func layer(_ modelType: String) throws -> Qwen35GatedDeltaNet? {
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
                c.indexerBudget = 64
                c.indexerCompressRatio = 4
                c.mropeSection = [2, 1, 1]
                c.partialRotaryFactor = 0.25
                c.numExperts = 4
                c.numExpertsPerTok = 2
                c.sharedExpertIntermediateSize = 32
                c.moeIntermediateSize = 32
                return try Qwen4ExpDecoderLayer(c, layerIdx: 0, mmapPLE: false).linearAttn
            }
            let moe = try #require(try layer("qwen4_moe_text"))
            #expect(moe.qwen4NarrowTile == Qwen4ExpNarrowQMV.applies(modelType: "qwen4_moe_text"))
            let flashNext = try #require(try layer("qwen4_exp_text"))
            #expect(
                flashNext.qwen4NarrowTile == Qwen4ExpNarrowQMV.applies(modelType: "qwen4_exp_text"))
            let json = """
                {
                    "model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 2,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                    "linear_num_value_heads": 2, "linear_num_key_heads": 1,
                    "linear_key_head_dim": 32, "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4, "vocab_size": 32, "full_attention_interval": 2,
                    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32
                }
                """
            let config = try JSONDecoder().decode(
                Qwen35TextConfiguration.self, from: Data(json.utf8))
            #expect(!Qwen35GatedDeltaNet(config).qwen4NarrowTile)
            #expect(!Qwen35GatedDeltaNet(config, qwen4NarrowTile: true).qwen4NarrowTile)
            #expect(
                Qwen35GatedDeltaNet(config, qkNormalization: .qwen4L2, qwen4NarrowTile: true)
                    .qwen4NarrowTile)
        }

        /// A `qwen4_moe` GDN mixer at the A3B geometry (hidden 2,048; 16 key
        /// and 32 value heads of 128; 8-bit projections) decodes chained steps
        /// with the narrow tile on both banks and with it off: the same output,
        /// conv and recurrent bytes, and the tile computed both projections of
        /// every step.
        @Test func a3bGDNDecodeStepsKeepTheirBytesOnTheNarrowTile() throws {
            let json = """
                {
                    "model_type": "qwen3_5_text", "hidden_size": 2048, "num_hidden_layers": 2,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                    "linear_num_value_heads": 32, "linear_num_key_heads": 16,
                    "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4, "vocab_size": 32, "full_attention_interval": 2,
                    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32
                }
                """
            let config = try JSONDecoder().decode(
                Qwen35TextConfiguration.self, from: Data(json.utf8))
            let gdn = withRandomState(MLXRandom.RandomState(seed: 61)) {
                let gdn = Qwen35GatedDeltaNet(
                    config, qkNormalization: .qwen4L2, outputGate: .sigmoid,
                    qwen4NarrowTile: true)
                gdn.update(
                    parameters: ModuleParameters.unflattened(
                        gdn.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
                return gdn
            }
            quantize(model: gdn, groupSize: 64, bits: 8)
            eval(gdn)
            let initial: [CBv2RecurrentLayerState?] = withRandomState(
                MLXRandom.RandomState(seed: 63)
            ) {
                [
                    CBv2RecurrentLayerState(
                        conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                            .asType(.bfloat16),
                        ssm: (MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim])
                            * 0.1).asType(.float32))
                ]
            }
            var onStates = initial
            var offStates = initial
            for step in 0 ..< 4 {
                let input = withRandomState(MLXRandom.RandomState(seed: UInt64(700 + step))) {
                    (MLXRandom.normal([1, 1, 2048]) * 0.5).asType(.bfloat16)
                }
                let before = Qwen4ExpNarrowQMVInvocation.snapshot()
                let on = Qwen4ExpNarrowQMV.$enabledOverride.withValue(true) {
                    gdn.cbv2Recurrent(input, states: onStates)
                }
                eval(on.output, on.states[0].conv!, on.states[0].ssm!)
                let after = Qwen4ExpNarrowQMVInvocation.snapshot()
                #expect(after.inProjection == before.inProjection + 1, "step \(step)")
                #expect(after.outProjection == before.outProjection + 1, "step \(step)")
                let off = Qwen4ExpNarrowQMV.$enabledOverride.withValue(false) {
                    gdn.cbv2Recurrent(input, states: offStates)
                }
                eval(off.output, off.states[0].conv!, off.states[0].ssm!)
                let offCounts = Qwen4ExpNarrowQMVInvocation.snapshot()
                #expect(offCounts.inProjection == after.inProjection, "off takes no tile")
                #expect(offCounts.outProjection == after.outProjection, "off takes no tile")
                #expect(Self.bits(on.output) == Self.bits(off.output), "output step \(step)")
                #expect(
                    Self.bits(on.states[0].conv!) == Self.bits(off.states[0].conv!),
                    "conv step \(step)")
                #expect(
                    on.states[0].ssm!.view(dtype: .uint32).asArray(UInt32.self)
                        == off.states[0].ssm!.view(dtype: .uint32).asArray(UInt32.self),
                    "ssm step \(step)")
                onStates = [on.states[0]]
                offStates = [off.states[0]]
            }
        }
    }
}
