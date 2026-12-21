import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// P1.4 Flash-Next routed+shared MoE folds (`DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS`).
///
/// The opt-in is default off and exact-`1`; when off, every fold keeps the
/// parent launches (including for Flash-Next-shaped inputs). When on (with the
/// Flash-Next geometry, `qwen4_exp*` model type and GPU family 17), the same
/// folds must reproduce the composed parent path bit for bit at T=1...5.
/// A3B shapes never enter the Flash-Next branch.
final class Qwen4FlashNextFoldParityTests: XCTestCase {
    private func assertBitIdentical(
        _ got: MLXArray, _ want: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(got.dtype, want.dtype, "\(label): dtype", file: file, line: line)
        XCTAssertEqual(got.shape, want.shape, "\(label): shape", file: file, line: line)
        let a = got.asType(.float32).asArray(Float.self)
        let b = want.asType(.float32).asArray(Float.self)
        let mismatches = zip(a, b).lazy.filter { $0.bitPattern != $1.bitPattern }.count
        XCTAssertEqual(
            mismatches, 0, "\(label): \(mismatches)/\(a.count) elements differ bitwise",
            file: file, line: line)
    }

    // MARK: Fixtures

    private func moeBlock(
        json: String, seed: UInt64, modelType: String?
    ) throws -> Qwen35SparseMoeBlock {
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let block = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let block = Qwen35SparseMoeBlock(
                config, fuseGateUp: true, weightedReductionProfile: .qwen4ProductionSwiGLU,
                qwen4ModelType: modelType)
            block.update(
                parameters: ModuleParameters.unflattened(
                    block.parameters().flattened().map {
                        ($0.0, ($0.1 * 0.5).asType(.bfloat16))
                    }))
            return block
        }
        quantize(model: block) { path, _ -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            if path == "gate" { return nil }
            if path.hasPrefix("switch_mlp") { return (64, 4, .affine) }
            if path.hasPrefix("shared_expert.") { return (128, 8, .affine) }
            return (64, 8, .affine)
        }
        eval(block)
        return block
    }

    /// A small Flash-Next-shaped sparse MoE block (hidden 2560, intermediate
    /// 640, top-10) with 16 experts so direct fold parity runs cheaply. The
    /// production 512-expert qualification is checked through
    /// `flashNextQualified` (block-level qualification requires all 512).
    private func flashNextBlock(
        seed: UInt64, modelType: String? = nil
    ) throws -> Qwen35SparseMoeBlock {
        let json = """
            {
                "model_type": "qwen3_5_text", "hidden_size": 2560, "num_hidden_layers": 2,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
                "linear_num_value_heads": 8, "linear_num_key_heads": 4,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": 64, "full_attention_interval": 2,
                "num_experts": 16, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640, "norm_topk_prob": true
            }
            """
        return try moeBlock(json: json, seed: seed, modelType: modelType)
    }

    /// The production Qwen4 A3B sparse MoE block (hidden 2048, intermediate
    /// 512, 256 experts, top-8), with an injected `qwen4ModelType`.
    private func a3bBlock(seed: UInt64, modelType: String) throws -> Qwen35SparseMoeBlock {
        let json = """
            {
                "model_type": "qwen3_5_text", "hidden_size": 2048, "num_hidden_layers": 4,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "linear_num_value_heads": 32, "linear_num_key_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": 64, "full_attention_interval": 4,
                "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512, "norm_topk_prob": true
            }
            """
        return try moeBlock(json: json, seed: seed, modelType: modelType)
    }

    // MARK: Flag / qualification gate

    func testFlashNextFlagIsDefaultOffAndOnlyExactOneEnables() {
        let flag = Qwen4ExpMoEDecodeFolds.flashNextFlag
        XCTAssertEqual(flag, "DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS")
        XCTAssertFalse(Qwen4ExpMoEDecodeFolds.flashNextEnabled(environment: [:]))
        XCTAssertTrue(Qwen4ExpMoEDecodeFolds.flashNextEnabled(environment: [flag: "1"]))
        for value in [
            "", "0", "false", "FALSE", "true", "TRUE", "on", "ON", "yes", "YES",
            "01", "1.0", "2", " 1", "1 ", " 1 ",
        ] {
            XCTAssertFalse(
                Qwen4ExpMoEDecodeFolds.flashNextEnabled(environment: [flag: value]),
                "\(value) must not enable \(flag)")
        }
        if ProcessInfo.processInfo.environment[flag] == nil {
            XCTAssertFalse(Qwen4ExpMoEDecodeFolds.flashNextEnabledByEnvironment)
            XCTAssertFalse(
                Qwen4ExpMoEDecodeFolds.flashNextQualified(
                    modelType: "qwen4_exp", hidden: 2_560, intermediate: 640, experts: 512,
                    topK: 10, family: 17))
        } else {
            let expected = ProcessInfo.processInfo.environment[flag] == "1"
            XCTAssertEqual(Qwen4ExpMoEDecodeFolds.flashNextEnabledByEnvironment, expected)
            XCTAssertEqual(
                Qwen4ExpMoEDecodeFolds.flashNextEnabled(
                    environment: ProcessInfo.processInfo.environment), expected)
            XCTAssertEqual(
                Qwen4ExpMoEDecodeFolds.flashNextQualified(
                    modelType: "qwen4_exp", hidden: 2_560, intermediate: 640, experts: 512,
                    topK: 10, family: 17), expected)
        }
        // TaskLocal override drives tests without touching the process env.
        XCTAssertTrue(
            Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                Qwen4ExpMoEDecodeFolds.flashNextQualified(
                    modelType: "qwen4_exp", hidden: 2_560, intermediate: 640, experts: 512,
                    topK: 10, family: 17)
            })
        XCTAssertFalse(
            Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(false) {
                Qwen4ExpMoEDecodeFolds.flashNextQualified(
                    modelType: "qwen4_exp", hidden: 2_560, intermediate: 640, experts: 512,
                    topK: 10, family: 17)
            })
    }

    func testFlashNextQualificationRequiresModelGeometryAndFamily17() {
        let qualified: (String?, Int, Int, Int, Int, Int) -> Bool = {
            modelType, hidden, intermediate, experts, topK, family in
            Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                Qwen4ExpMoEDecodeFolds.flashNextQualified(
                    modelType: modelType, hidden: hidden, intermediate: intermediate,
                    experts: experts, topK: topK, family: family)
            }
        }
        XCTAssertTrue(qualified("qwen4_exp", 2_560, 640, 512, 10, 17))
        XCTAssertTrue(qualified("qwen4_exp_text", 2_560, 640, 512, 10, 17))
        // Model type must be qwen4_exp*.
        for model in ["qwen4_moe", "qwen4_moe_text", "qwen3_5_moe", "qwen4", nil] as [String?] {
            XCTAssertFalse(
                qualified(model, 2_560, 640, 512, 10, 17), "model \(String(describing: model))")
        }
        // Every Flash-Next geometry parameter is required.
        XCTAssertFalse(qualified("qwen4_exp", 2_048, 640, 512, 10, 17))
        XCTAssertFalse(qualified("qwen4_exp", 2_560, 512, 512, 10, 17))
        XCTAssertFalse(qualified("qwen4_exp", 2_560, 640, 256, 10, 17))
        XCTAssertFalse(qualified("qwen4_exp", 2_560, 640, 512, 8, 17))
        // Shared expert intermediate width is part of the geometry guard.
        XCTAssertFalse(
            Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                Qwen4ExpMoEDecodeFolds.flashNextQualified(
                    modelType: "qwen4_exp", hidden: 2_560, intermediate: 640, experts: 512,
                    topK: 10, sharedIntermediate: 512, family: 17)
            })
        // A3B geometry with qwen4_exp model type is still not Flash-Next geometry.
        XCTAssertFalse(qualified("qwen4_exp", 2_048, 512, 256, 8, 17))
        // Family 17 only.
        for family in [0, 15, 16, 18] {
            XCTAssertFalse(qualified("qwen4_exp", 2_560, 640, 512, 10, family), "family \(family)")
        }
        // TaskLocal family override replaces the passed/default family.
        Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
            Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                XCTAssertTrue(
                    Qwen4ExpMoEDecodeFolds.flashNextQualified(
                        modelType: "qwen4_exp", hidden: 2_560, intermediate: 640, experts: 512,
                        topK: 10, family: 15))
            }
            Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(15) {
                XCTAssertFalse(
                    Qwen4ExpMoEDecodeFolds.flashNextQualified(
                        modelType: "qwen4_exp", hidden: 2_560, intermediate: 640, experts: 512,
                        topK: 10, family: 17))
            }
        }
    }

    func testFlashNextFamilyLookupRunsOnlyWhenOptInIsOn() {
        final class LookupBox: @unchecked Sendable { var count = 0 }
        let box = LookupBox()
        let probe: @Sendable () -> Int = {
            box.count += 1
            return 17
        }
        Qwen4ExpMoEDecodeFolds.$familyLookupProbe.withValue(probe) {
            Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(false) {
                XCTAssertFalse(
                    Qwen4ExpMoEDecodeFolds.flashNextQualified(
                        modelType: "qwen4_exp", hidden: 2_560, intermediate: 640,
                        experts: 512, topK: 10))
                XCTAssertEqual(box.count, 0, "off path must not look up the GPU family")
            }
            Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                XCTAssertTrue(
                    Qwen4ExpMoEDecodeFolds.flashNextQualified(
                        modelType: "qwen4_exp", hidden: 2_560, intermediate: 640,
                        experts: 512, topK: 10))
                XCTAssertEqual(box.count, 1, "on path resolves the family once")
                XCTAssertTrue(
                    Qwen4ExpMoEDecodeFolds.flashNextQualified(
                        modelType: "qwen4_exp", hidden: 2_560, intermediate: 640,
                        experts: 512, topK: 10, family: 17))
                XCTAssertEqual(box.count, 1, "explicit family bypasses the hardware probe")
            }
        }
    }

    // MARK: Direct kernel parity (T = 1...5)

    func testFlashNextCombineMatchesWeightedSumAtT1Through5() throws {
        for rows in 1 ... 5 {
            let (routed, scoresLogits, gate, shared) = withRandomState(
                MLXRandom.RandomState(seed: UInt64(61_000 + rows))
            ) {
                (
                    (MLXRandom.normal([rows, 10, 2_560]) * 2).asType(.bfloat16),
                    MLXRandom.normal([rows, 10]),
                    (MLXRandom.normal([rows, 1]) * 3).asType(.bfloat16),
                    MLXRandom.normal([rows, 2_560]).asType(.bfloat16)
                )
            }
            let scores = softmax(scoresLogits, axis: -1).asType(.bfloat16)
            eval(routed, scores, gate, shared)
            Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
            let folded = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                        Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                            Qwen4ExpMoEDecodeFolds.combine(
                                routed: routed, scores: scores, sharedGate: gate, shared: shared,
                                outputShape: [1, rows, 2_560], allowFlashNext: true)
                        }
                    }
                })
            let reference = Qwen4ExpFusions.sharedExpertCombine(
                weightedExpertSum(routed, scores).reshaped(1, rows, 2_560),
                gate.reshaped(1, rows, 1), shared.reshaped(1, rows, 2_560))
            eval(folded, reference)
            assertBitIdentical(folded, reference, "Flash-Next combine rows=\(rows)")
            let counts = Qwen4ExpMoEDecodeFolds.flashNextInvocationCounts()
            XCTAssertEqual(counts.combine, 1, "rows=\(rows)")
            XCTAssertEqual(counts.front, 0, "rows=\(rows)")
            XCTAssertEqual(counts.tail, 0, "rows=\(rows)")
        }
    }

    func testFlashNextFrontTailAndCombineMatchComposedParentAtT1Through5() throws {
        let block = try flashNextBlock(seed: 61_101)
        let gateUp = try XCTUnwrap(block.switchMLP.gateUpProj as? QuantizedSwitchLinear)
        let biases = try XCTUnwrap(gateUp.biases)
        for rows in 1 ... 5 {
            let seed = UInt64(61_200 + rows)
            let (x, indicesInt32, weights) = withRandomState(
                MLXRandom.RandomState(seed: seed)
            ) {
                (
                    (MLXRandom.normal([1, rows, 2_560]) * 0.8).asType(.bfloat16),
                    MLXRandom.randInt(0 ..< Int32(16), [rows, 10]).asType(.int32),
                    softmax(MLXRandom.normal([rows, 10]), axis: -1).asType(.bfloat16)
                )
            }
            eval(x, indicesInt32, weights)
            let indices = indicesInt32.asType(.uint32)
            eval(indices)
            let outputShape = [1, rows, 2_560]

            // The composed parent launches (shared front QMV + SwiGLU, routed
            // stock gather + SwiGLU, shared/routed downs, MLX BF16 weighted
            // sum and gated shared combine).
            let parentGate = Qwen4ExpAffineQMM.apply(block.sharedExpert.gateProj, x)
            let parentUp = Qwen4ExpAffineQMM.apply(block.sharedExpert.upProj, x)
            let parentSwiGLU = Qwen35DecodeFusions.siluMultiply(parentGate, parentUp)
            let parentGateLogit = Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
            let parentSharedY = Qwen4ExpAffineQMM.apply(
                block.sharedExpert.downProj, parentSwiGLU)
            let parentRoutedRows = block.switchMLP(x.reshaped(-1, 2_560), indices)
            let parentCombined = weightedExpertSum(parentRoutedRows, weights)
                .reshaped(outputShape)
            let parent = Qwen4ExpFusions.sharedExpertCombine(
                parentCombined, parentGateLogit, parentSharedY)

            let stock = gatherQuantizedMM(
                x.reshaped(rows, 1, 1, 2_560), gateUp.weight, scales: gateUp.scales,
                biases: biases, rhsIndices: indices, transpose: true,
                groupSize: gateUp.groupSize, bits: gateUp.bits)
            let stockGate = stock[.ellipsis, ..<640]
            let stockUp = stock[.ellipsis, 640...]
            let parentRouted = compiledSiluProduct(stockGate, stockUp)
                .reshaped(rows * 10, 640)

            Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
            let (folded, front) =
                try Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                    try Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                        try Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                            let front = try XCTUnwrap(
                                Qwen4ExpMoEDecodeFolds.moeFront(
                                    x, gate: block.sharedExpert.gateProj,
                                    up: block.sharedExpert.upProj,
                                    sharedGate: block.sharedExpertGate, switchMLP: block.switchMLP,
                                    flatIndices: indicesInt32, allowFlashNext: true),
                                "Flash-Next moeFront declined T=\(rows)")
                            let tail = try XCTUnwrap(
                                Qwen4ExpMoEDecodeFolds.tail(
                                    swiglu: front.swiglu, sharedDown: block.sharedExpert.downProj,
                                    routed: front.routed, down: front.down,
                                    flatIndices: indicesInt32, weights: weights,
                                    gateLogit: front.gateLogit, outputShape: outputShape,
                                    allowFlashNext: true),
                                "Flash-Next tail declined T=\(rows)")
                            return (tail, front)
                        }
                    }
                }
            eval(
                folded, front.swiglu, front.gateLogit, front.routed, parent,
                parentSwiGLU, parentGateLogit, parentRouted)
            assertBitIdentical(front.swiglu, parentSwiGLU, "flashnext swiglu T=\(rows)")
            assertBitIdentical(front.gateLogit, parentGateLogit, "flashnext gateLogit T=\(rows)")
            assertBitIdentical(front.routed, parentRouted, "flashnext routed T=\(rows)")
            assertBitIdentical(folded, parent, "flashnext front/tail/combine T=\(rows)")
            let counts = Qwen4ExpMoEDecodeFolds.flashNextInvocationCounts()
            XCTAssertEqual(counts.front, 1, "T=\(rows)")
            XCTAssertEqual(counts.tail, 1, "T=\(rows)")
            XCTAssertEqual(counts.combine, 0, "tail fuses combine; T=\(rows)")

            // UInt32 flat indices take the same path (the fold converts int32
            // only when the opt-in is on).
            Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
            let frontUInt = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                        Qwen4ExpMoEDecodeFolds.moeFront(
                            x, gate: block.sharedExpert.gateProj, up: block.sharedExpert.upProj,
                            sharedGate: block.sharedExpertGate, switchMLP: block.switchMLP,
                            flatIndices: indices, allowFlashNext: true)
                    }
                })
            eval(frontUInt.swiglu, frontUInt.gateLogit, frontUInt.routed)
            assertBitIdentical(frontUInt.swiglu, parentSwiGLU, "uint32 swiglu T=\(rows)")
            assertBitIdentical(frontUInt.gateLogit, parentGateLogit, "uint32 gateLogit T=\(rows)")
            assertBitIdentical(frontUInt.routed, parentRouted, "uint32 routed T=\(rows)")
        }
    }

    // MARK: Gate / rollback

    func testFlashNextOffRunsNoFlashNextFoldAndParentMatches() throws {
        let block = try flashNextBlock(seed: 62_001)
        let rows = 3
        let (x, indicesInt32, weights) = withRandomState(MLXRandom.RandomState(seed: 62_100)) {
            (
                (MLXRandom.normal([1, rows, 2_560]) * 0.8).asType(.bfloat16),
                MLXRandom.randInt(0 ..< Int32(16), [rows, 10]).asType(.int32),
                softmax(MLXRandom.normal([rows, 10]), axis: -1).asType(.bfloat16)
            )
        }
        let indicesUInt = indicesInt32.asType(.uint32)
        eval(x, indicesInt32, indicesUInt, weights)
        let outputShape = [1, rows, 2_560]

        // With the opt-in off, none of the new Flash-Next folds run. The parent
        // front path only takes uint32 indices (its pre-existing behavior), and
        // no Flash-Next invocation is recorded for either dtype.
        for indices in [indicesInt32, indicesUInt] {
            Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
            let front = Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(false) {
                    Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                        Qwen4ExpMoEDecodeFolds.moeFront(
                            x, gate: block.sharedExpert.gateProj,
                            up: block.sharedExpert.upProj,
                            sharedGate: block.sharedExpertGate, switchMLP: block.switchMLP,
                            flatIndices: indices, allowFlashNext: false)
                    }
                }
            }
            if indices.dtype == .int32 {
                XCTAssertNil(front, "int32 indices require the Flash-Next opt-in")
            }
            XCTAssertEqual(Qwen4ExpMoEDecodeFolds.flashNextInvocationCount, 0)
        }

        let scoresLogits = withRandomState(MLXRandom.RandomState(seed: 62_200)) {
            MLXRandom.normal([rows, 10])
        }
        let scores = softmax(scoresLogits, axis: -1).asType(.bfloat16)
        let gateLogit = withRandomState(MLXRandom.RandomState(seed: 62_201)) {
            (MLXRandom.normal([1, rows, 1]) * 3).asType(.bfloat16)
        }
        let shared = withRandomState(MLXRandom.RandomState(seed: 62_202)) {
            MLXRandom.normal([1, rows, 2_560]).asType(.bfloat16)
        }
        let swiglu = withRandomState(MLXRandom.RandomState(seed: 62_203)) {
            MLXRandom.normal([1, rows, 640]).asType(.bfloat16)
        }
        let routed = withRandomState(MLXRandom.RandomState(seed: 62_204)) {
            (MLXRandom.normal([rows * 10, 640]) * 0.8).asType(.bfloat16)
        }
        let flashRouted = withRandomState(MLXRandom.RandomState(seed: 62_205)) {
            (MLXRandom.normal([rows, 10, 2_560]) * 0.8).asType(.bfloat16)
        }
        let flashShared = withRandomState(MLXRandom.RandomState(seed: 62_206)) {
            MLXRandom.normal([rows, 2_560]).asType(.bfloat16)
        }
        eval(scores, gateLogit, shared, swiglu, routed, flashRouted, flashShared)
        Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
        let folded = Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
            Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(false) {
                Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                    let tail = Qwen4ExpMoEDecodeFolds.tail(
                        swiglu: swiglu, sharedDown: block.sharedExpert.downProj,
                        switchMLP: block.switchMLP, flatX: x.reshaped(-1, 2_560),
                        flatIndices: indicesUInt, weights: weights, gateLogit: gateLogit,
                        outputShape: outputShape, allowFlashNext: false)
                    let combine = Qwen4ExpMoEDecodeFolds.combine(
                        routed: flashRouted, scores: scores,
                        sharedGate: gateLogit.reshaped(rows), shared: flashShared,
                        outputShape: outputShape, allowFlashNext: false)
                    return (tail, combine)
                }
            }
        }
        XCTAssertNil(folded.0, "tail ran with Flash-Next folds off")
        XCTAssertNil(folded.1, "combine ran with Flash-Next folds off")
        XCTAssertEqual(Qwen4ExpMoEDecodeFolds.flashNextInvocationCount, 0)

        // The explicit Qwen4ExpAffineQMV geometry guard rejects topK 10 unless
        // allowFlashNextGeometry is passed.
        let sharedPackedRaw = Qwen4ExpKernelSupport.packed(
            [2_560, 640], bits: 8, groupSize: 128, seed: 62_300)
        let sharedPacked = (
            weight: sharedPackedRaw.weight, scales: sharedPackedRaw.scales,
            biases: sharedPackedRaw.biases, bits: 8, groupSize: 128
        )
        let routedPackedRaw = Qwen4ExpKernelSupport.packed(
            [4, 2_560, 640], bits: 4, groupSize: 64, seed: 62_301)
        let routedPacked = (
            weight: routedPackedRaw.weight, scales: routedPackedRaw.scales,
            biases: routedPackedRaw.biases, bits: 4, groupSize: 64
        )
        let downIndices = withRandomState(MLXRandom.RandomState(seed: 62_302)) {
            MLXRandom.randInt(0 ..< Int32(4), [rows, 10]).asType(.uint32)
        }
        let downScores = withRandomState(MLXRandom.RandomState(seed: 62_303)) {
            (MLXRandom.normal([rows, 10]) * 0.1).asType(.bfloat16)
        }
        let downGate = withRandomState(MLXRandom.RandomState(seed: 62_304)) {
            (MLXRandom.normal([rows, 1]) * 0.5).asType(.bfloat16)
        }
        eval(downIndices, downScores, downGate, swiglu, routed)
        let rejected = Qwen4ExpAffineQMV.tryMoETail(
            sharedX: swiglu.reshaped(rows, 640), shared: sharedPacked, routedX: routed,
            indices: downIndices, routed: routedPacked, scores: downScores.reshaped(rows * 10),
            gate: downGate.reshaped(rows), rows: rows, topK: 10,
            allowFlashNextGeometry: false)
        XCTAssertNil(rejected, "tryMoETail accepted Flash-Next topK 10 without its geometry gate")
        let accepted = Qwen4ExpAffineQMV.tryMoETail(
            sharedX: swiglu.reshaped(rows, 640), shared: sharedPacked, routedX: routed,
            indices: downIndices, routed: routedPacked, scores: downScores.reshaped(rows * 10),
            gate: downGate.reshaped(rows), rows: rows, topK: 10,
            allowFlashNextGeometry: true)
        XCTAssertNotNil(accepted, "tryMoETail declined Flash-Next geometry with its gate")
        if let accepted {
            eval(accepted)
            XCTAssertEqual(accepted.shape, [rows, 2_560])
            XCTAssertFalse(
                accepted.asType(.float32).sum().item(Float.self).isNaN)
            // Exercise every Flash-Next tail kernel variant: parallel vs
            // sequential, lane-combine vs quad-combine, and rows-adjacent.
            let variants: [(name: String, parallel: Bool, lane: Bool, adjacent: Bool)] = [
                ("parallel-lane", true, true, false),
                ("parallel-quad", true, false, false),
                ("sequential", false, true, false),
                ("parallel-rows-lane", true, true, true),
                ("sequential-rows", false, true, true),
            ]
            for variant in variants {
                let output = Qwen4ExpAffineQMV.$tailParallelOverride.withValue(variant.parallel) {
                    Qwen4ExpAffineQMV.$tailLaneCombineOverride.withValue(variant.lane) {
                        Qwen4ExpAffineQMV.tryMoETail(
                            sharedX: swiglu.reshaped(rows, 640), shared: sharedPacked,
                            routedX: routed, indices: downIndices, routed: routedPacked,
                            scores: downScores.reshaped(rows * 10),
                            gate: downGate.reshaped(rows), rows: rows, topK: 10,
                            rowsAdjacent: variant.adjacent,
                            allowFlashNextGeometry: true)
                    }
                }
                let value = try XCTUnwrap(
                    output, "Flash-Next tail variant \(variant.name) declined")
                eval(value)
                assertBitIdentical(value, accepted, "Flash-Next tail variant \(variant.name)")
            }
        }
    }

    // MARK: Block forward wiring and row boundary

    /// Production `Qwen35SparseMoeBlock.forwardBody` qualification wiring,
    /// exercised with an injected qualification (the 16-expert fixture is not
    /// a production-qualified 512-expert block): rows 1 and 6 fold, rows 7
    /// (70 assignments >= 64) stay on the parent path, and with the switch
    /// off no fold runs even if qualification is injected.
    func testFlashNextBlockForwardWiringRows6And7Boundaries() throws {
        let block = try flashNextBlock(seed: 64_001, modelType: "qwen4_exp_text")
        func run(_ x: MLXArray, qualified: Bool, flag: Bool) -> MLXArray {
            Qwen4ExpCompiledMoE.$enabledOverride.withValue(false) {
                Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(flag) {
                        Qwen4ExpMoEDecodeFolds.$flashNextQualificationOverride.withValue(qualified)
                        {
                            block(x)
                        }
                    }
                }
            }
        }
        for rows in [1, 6, 7] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(64_100 + rows))) {
                (MLXRandom.normal([1, rows, 2_560]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            let parent = run(x, qualified: false, flag: true)
            eval(parent)
            Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
            let folded = run(x, qualified: true, flag: true)
            eval(folded)
            let counts = Qwen4ExpMoEDecodeFolds.flashNextInvocationCounts()
            assertBitIdentical(folded, parent, "Flash-Next block rows=\(rows)")
            if rows <= 6 {
                XCTAssertGreaterThan(counts.front, 0, "rows=\(rows) must fold the front")
                XCTAssertGreaterThan(
                    counts.tail + counts.combine, 0, "rows=\(rows) must fold tail/combine")
            } else {
                XCTAssertEqual(counts.front, 0, "rows=7 must stay on the parent path")
                XCTAssertEqual(counts.tail, 0, "rows=7 must stay on the parent path")
                XCTAssertEqual(counts.combine, 0, "rows=7 must stay on the parent path")
            }
            Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
            let off = run(x, qualified: true, flag: false)
            eval(off)
            assertBitIdentical(off, parent, "Flash-Next block off rows=\(rows)")
            XCTAssertEqual(Qwen4ExpMoEDecodeFolds.flashNextInvocationCount, 0)
        }
    }

    // MARK: A3B shapes stay unchanged

    func testA3BShapesNeverEnterFlashNextBranch() throws {
        let block = try a3bBlock(seed: 63_001, modelType: "qwen4_exp")
        for rows in [1, 5] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(63_100 + rows))) {
                (MLXRandom.normal([1, rows, 2_048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
            let foldsOn = Qwen4ExpCompiledMoE.$enabledOverride.withValue(false) {
                Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                        Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) { block(x) }
                    }
                }
            }
            let parent = Qwen4ExpCompiledMoE.$enabledOverride.withValue(false) {
                Qwen4ExpMoEDecodeFolds.$flashNextOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.$flashNextFamilyOverride.withValue(17) {
                        Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(false) { block(x) }
                    }
                }
            }
            eval(foldsOn, parent)
            assertBitIdentical(foldsOn, parent, "A3B T=\(rows)")
            XCTAssertEqual(Qwen4ExpMoEDecodeFolds.flashNextInvocationCount, 0, "A3B T=\(rows)")
            let counts = Qwen4ExpMoEDecodeFolds.flashNextInvocationCounts()
            XCTAssertEqual(counts.front, 0, "A3B T=\(rows)")
            XCTAssertEqual(counts.tail, 0, "A3B T=\(rows)")
            XCTAssertEqual(counts.combine, 0, "A3B T=\(rows)")
        }

        // The combine dispatch keys on shape: an A3B [rows, 8, 2048] bank
        // takes the A3B kernel even when allowFlashNext is true.
        let rows = 3
        let (routed, scoresLogits, gate, shared) = withRandomState(
            MLXRandom.RandomState(seed: 63_200)
        ) {
            (
                (MLXRandom.normal([rows, 8, 2_048]) * 2).asType(.bfloat16),
                MLXRandom.normal([rows, 8]),
                (MLXRandom.normal([rows, 1]) * 3).asType(.bfloat16),
                MLXRandom.normal([rows, 2_048]).asType(.bfloat16)
            )
        }
        let scores = softmax(scoresLogits, axis: -1).asType(.bfloat16)
        eval(routed, scores, gate, shared)
        Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()
        let folded = try XCTUnwrap(
            Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                Qwen4ExpMoEDecodeFolds.combine(
                    routed: routed, scores: scores, sharedGate: gate, shared: shared,
                    outputShape: [1, rows, 2_048], allowFlashNext: true)
            })
        let reference = Qwen4ExpFusions.sharedExpertCombine(
            weightedExpertSum(routed, scores).reshaped(1, rows, 2_048),
            gate.reshaped(1, rows, 1), shared.reshaped(1, rows, 2_048))
        eval(folded, reference)
        assertBitIdentical(folded, reference, "A3B combine with allowFlashNext")
        XCTAssertEqual(Qwen4ExpMoEDecodeFolds.flashNextInvocationCount, 0)
    }
}
