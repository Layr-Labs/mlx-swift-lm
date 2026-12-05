// Copyright © 2026 Eigen Labs.
//
// The Qwen 3.5 A3B decode lanes engaged for the native Qwen4 stack at the
// 35B-A3B geometry: the row-owned E256/K8 router finalizer and the fused
// Gated DeltaNet convolution step. Each lane must write the unfused path's
// bytes (ids, order and scores; conv state, recurrent state and output).

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4DecodeMoEGDNTests: XCTestCase {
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

    // MARK: Row-owned router finalizer

    func testSwitchesParse() {
        for on in [nil, "", "1", "on", "yes"] as [String?] {
            let environment = on.map { [Qwen4ExpRowOwnedRouter.flag: $0] } ?? [:]
            XCTAssertTrue(Qwen4ExpRowOwnedRouter.enabled(environment: environment))
            let conv = on.map { [Qwen4ExpGDNFusedConvolution.flag: $0] } ?? [:]
            XCTAssertTrue(Qwen4ExpGDNFusedConvolution.enabled(environment: conv))
        }
        for off in ["0", "false", "OFF", " no "] {
            XCTAssertFalse(
                Qwen4ExpRowOwnedRouter.enabled(environment: [Qwen4ExpRowOwnedRouter.flag: off]))
            XCTAssertFalse(
                Qwen4ExpGDNFusedConvolution.enabled(environment: [
                    Qwen4ExpGDNFusedConvolution.flag: off
                ]))
        }
    }

    /// BF16 probability rows with many exact ties (logits on a quarter grid),
    /// as a [1, S, 256] verify column or a [B, 1, 256] batched decode.
    private func tiedProbabilities(shape: [Int], seed: UInt64) -> MLXArray {
        let logits = withRandomState(MLXRandom.RandomState(seed: seed)) {
            floor(MLXRandom.normal(shape) * 4) / 4
        }
        let probabilities = softmax(logits.asType(.bfloat16), axis: -1, precise: true)
        eval(probabilities)
        return probabilities
    }

    func testQwen4RowOwnedFinalizerMatchesStockRouteWithTies() throws {
        let stock = qwen4ExpRouterFinalizer(
            hidden: 2_048, experts: 256, topK: 8, normalize: true, rowOwned: false)
        let rowOwned = qwen4ExpRouterFinalizer(
            hidden: 2_048, experts: 256, topK: 8, normalize: true, rowOwned: true)
        var seed: UInt64 = 40
        for shape in [
            [1, 1, 256], [1, 2, 256], [1, 6, 256], [1, 16, 256], [4, 1, 256], [16, 256],
        ] {
            for _ in 0 ..< 4 {
                seed += 1
                let probabilities = tiedProbabilities(shape: shape, seed: seed)
                let (expectedIDs, expectedScores) = stock(probabilities)
                let (actualIDs, actualScores) = rowOwned(probabilities)
                eval(expectedIDs, expectedScores, actualIDs, actualScores)
                XCTAssertEqual(actualIDs.dtype, expectedIDs.dtype, "\(shape)")
                XCTAssertEqual(actualIDs.shape, expectedIDs.shape, "\(shape)")
                XCTAssertEqual(
                    actualIDs.asType(.int32).asArray(Int32.self),
                    expectedIDs.asType(.int32).asArray(Int32.self), "ids \(shape) seed \(seed)")
                assertBitIdentical(actualScores, expectedScores, "scores \(shape) seed \(seed)")
            }
        }
    }

    func testQwen4RowOwnedFinalizerKeepsStockOutsideItsLane() throws {
        let rowOwned = qwen4ExpRouterFinalizer(
            hidden: 2_048, experts: 256, topK: 8, normalize: true, rowOwned: true)
        let stock = qwen4ExpRouterFinalizer(
            hidden: 2_048, experts: 256, topK: 8, normalize: true, rowOwned: false)
        // Float32 rows and prefill widths (more than 16 rows) keep the stock ops.
        for probabilities in [
            tiedProbabilities(shape: [1, 3, 256], seed: 7).asType(.float32),
            tiedProbabilities(shape: [1, 17, 256], seed: 8),
        ] {
            let (expectedIDs, expectedScores) = stock(probabilities)
            let (actualIDs, actualScores) = rowOwned(probabilities)
            eval(expectedIDs, expectedScores, actualIDs, actualScores)
            XCTAssertEqual(
                actualIDs.asType(.int32).asArray(Int32.self),
                expectedIDs.asType(.int32).asArray(Int32.self))
            assertBitIdentical(actualScores, expectedScores, "scores \(probabilities.shape)")
        }
    }

    func testQwen4FusedRouterMatchesSoftmaxAndRowOwnedRoute() throws {
        let finalizer = qwen4ExpRouterFinalizer(
            hidden: 2_048, experts: 256, topK: 8, normalize: true, rowOwned: true)
        var seed: UInt64 = 2_000
        for shape in [[1, 1, 256], [1, 2, 256], [1, 6, 256], [1, 16, 256], [4, 1, 256]] {
            for magnitude in [0.05, 1.0, 4.0, 30.0] as [Float] {
                seed += 1
                // Quarter-grid logits: many exact probability ties.
                let logits = withRandomState(MLXRandom.RandomState(seed: seed)) {
                    (floor(MLXRandom.normal(shape) * magnitude * 4) / 4).asType(.bfloat16)
                }
                eval(logits)
                let fused = try XCTUnwrap(
                    Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                        Qwen4ExpFusedRouter.apply(logits)
                    })
                let probabilities = MLX.softmax(logits, axis: -1, precise: true)
                let (ids, scores) = finalizer(probabilities)
                eval(fused.expertIDs, fused.routeScores, ids, scores)
                XCTAssertEqual(
                    fused.expertIDs.asType(.int32).asArray(Int32.self),
                    ids.asType(.int32).asArray(Int32.self), "ids \(shape) x\(magnitude)")
                assertBitIdentical(fused.routeScores, scores, "scores \(shape) x\(magnitude)")
            }
        }
    }

    func testMultiQMVMatchesSeparateProjections() throws {
        // Four 8-bit g64 projections of one input (the QSA layout's widths).
        let linears: [Linear] = withRandomState(MLXRandom.RandomState(seed: 75)) {
            [8_192, 512, 512, 640].map { Linear(2_048, $0, bias: false) }
        }
        for linear in linears {
            linear.update(
                parameters: linear.parameters().mapValues { ($0 * 0.5).asType(.bfloat16) })
        }
        let quantized = linears.map {
            QuantizedLinear($0, groupSize: 64, bits: 8) as Linear
        }
        for projection in quantized { eval(projection) }
        for rows in [1, 2, 6] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(1_700 + rows))) {
                MLXRandom.normal([1, rows, 2_048]).asType(.bfloat16)
            }
            eval(x)
            let fused = try XCTUnwrap(Qwen4ExpQSAProjectionFold.project(x, quantized))
            XCTAssertEqual(fused.count, 4)
            for (index, linear) in quantized.enumerated() {
                let reference = Qwen4ExpAffineQMM.apply(linear, x)
                eval(fused[index], reference)
                assertBitIdentical(fused[index], reference, "projection \(index) rows=\(rows)")
            }
        }
    }

    /// The routed experts' gate/up and SwiGLU from the MoE front launch
    /// against the stock gather (`gather_qmv_fast`) and the compiled SwiGLU.
    func testQwen4MoEFrontRoutedRowsMatchStockGather() throws {
        let block = try qwen4A3BMoE(seed: 83)
        let gateUp = try XCTUnwrap(block.switchMLP.gateUpProj as? QuantizedSwitchLinear)
        let biases = try XCTUnwrap(gateUp.biases)
        for rows in [1, 2] {
            let (x, idx) = withRandomState(MLXRandom.RandomState(seed: UInt64(2_100 + rows))) {
                (
                    (MLXRandom.normal([1, rows, 2_048]) * 0.8).asType(.bfloat16),
                    MLXRandom.randInt(0 ..< 256, [rows, 8]).asType(.uint32)
                )
            }
            eval(x, idx)
            let front = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.$routedOverride.withValue(true) {
                        Qwen4ExpMoEDecodeFolds.moeFront(
                            x, gate: block.sharedExpert.gateProj, up: block.sharedExpert.upProj,
                            sharedGate: block.sharedExpertGate, switchMLP: block.switchMLP,
                            flatIndices: idx)
                    }
                })
            let stock = gatherQuantizedMM(
                x.reshaped(rows, 1, 1, 2_048), gateUp.weight, scales: gateUp.scales,
                biases: biases, rhsIndices: idx, transpose: true,
                groupSize: gateUp.groupSize, bits: gateUp.bits)
            let gate = stock[.ellipsis, ..<512]
            let up = stock[.ellipsis, 512...]
            let reference = compiledSiluProduct(gate, up).reshaped(rows * 8, 512)
            eval(front.routed, reference)
            assertBitIdentical(front.routed, reference, "routed rows=\(rows)")
            let g = Qwen4ExpAffineQMM.apply(block.sharedExpert.gateProj, x)
            let u = Qwen4ExpAffineQMM.apply(block.sharedExpert.upProj, x)
            let swiglu = Qwen35DecodeFusions.siluMultiply(g, u)
            let logit = Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
            eval(front.swiglu, front.gateLogit, swiglu, logit)
            assertBitIdentical(front.swiglu, swiglu, "shared rows=\(rows)")
            assertBitIdentical(front.gateLogit, logit, "gate logit rows=\(rows)")
        }
    }

    /// The two-launch block (router folded into the front) against the
    /// four-launch block (router launch, front, tail), with the fused router's
    /// ids and scores checked directly.
    /// The front with gate and up rows in separate SIMD groups and the tail
    /// with its experts in parallel SIMD groups, against the layouts that run
    /// them one after another, through the whole block (S = 1...7), and the
    /// block against the unfolded ops.
    func testQwen4MoEParallelTailKeepsBytes() throws {
        let block = try qwen4A3BMoE(seed: 99)
        for steps in [1, 2, 4, 7] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(2_600 + steps))) {
                (MLXRandom.normal([1, steps, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            let (serial, parallel, unfolded) = Qwen4ExpCompiledMoE.$enabledOverride.withValue(false)
            {
                (
                    Qwen4ExpAffineQMV.$tailParallelOverride.withValue(false) {
                        Qwen4ExpAffineQMV.$frontSplitOverride.withValue(false) { block(x) }
                    },
                    Qwen4ExpAffineQMV.$tailParallelOverride.withValue(true) {
                        Qwen4ExpAffineQMV.$frontSplitOverride.withValue(true) { block(x) }
                    },
                    Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(false) { block(x) }
                )
            }
            eval(serial, parallel, unfolded)
            assertBitIdentical(parallel, serial, "S=\(steps) parallel vs serial front/tail")
            assertBitIdentical(parallel, unfolded, "S=\(steps) parallel front/tail vs unfolded")
        }
    }

    func testQwen4MoERouterFoldKeepsBytes() throws {
        let block = try qwen4A3BMoE(seed: 97)
        for steps in [1, 2, 5, 7] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(2_500 + steps))) {
                (MLXRandom.normal([1, steps, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            let (reference, folded) = Qwen4ExpCompiledMoE.$enabledOverride.withValue(false) {
                (
                    Qwen4ExpMoEDecodeFolds.$routerFoldOverride.withValue(false) { block(x) },
                    Qwen4ExpMoEDecodeFolds.$routerFoldOverride.withValue(true) { block(x) }
                )
            }
            eval(reference, folded)
            assertBitIdentical(folded, reference, "S=\(steps)")
            // The folded launch ran, with the fused router's selection.
            let logits = block.gate(x)
            let packed = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: steps))
            let upPacked = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: steps))
            let logitPacked = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpertGate, rows: steps))
            let banks = try XCTUnwrap(
                block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([steps, 8], dtype: .uint32)))
            let front = try XCTUnwrap(
                Qwen4ExpAffineQMV.tryMoEFrontRouted(
                    x: x, gate: packed, up: upPacked, gateLogit: logitPacked,
                    routedGateUp: banks.gateUp, routerLogits: logits.reshaped(steps, 256)))
            let router = try XCTUnwrap(Qwen4ExpFusedRouter.apply(logits))
            eval(front.ids, front.scores, router.expertIDs, router.routeScores)
            XCTAssertEqual(
                front.ids.asType(.int32).asArray(Int32.self),
                router.expertIDs.reshaped(steps, 8).asType(.int32).asArray(Int32.self))
            assertBitIdentical(
                front.scores, router.routeScores.reshaped(steps, 8), "scores S=\(steps)")
        }
    }

    /// The combine fold (MLX's slot-order BF16 weighted sum + gated shared)
    /// against `weightedExpertSum` and `sharedExpertCombine` at every width
    /// the folds serve.
    func testQwen4CombineMatchesWeightedSumAtVerifyWidths() throws {
        for rows in 1 ... Qwen4ExpMoEDecodeFolds.maxRows {
            let (routed, scoresLogits, gate, shared) = withRandomState(
                MLXRandom.RandomState(seed: UInt64(2_700 + rows))
            ) {
                (
                    (MLXRandom.normal([rows, 8, 2_048]) * 2).asType(.bfloat16),
                    MLXRandom.normal([rows, 8]),
                    (MLXRandom.normal([rows, 1]) * 3).asType(.bfloat16),
                    (MLXRandom.normal([rows, 2_048])).asType(.bfloat16)
                )
            }
            let scores = softmax(scoresLogits, axis: -1).asType(.bfloat16)
            eval(routed, scores, gate, shared)
            let folded = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.combine(
                        routed: routed, scores: scores, sharedGate: gate, shared: shared,
                        outputShape: [1, rows, 2_048])
                })
            let reference = Qwen4ExpFusions.sharedExpertCombine(
                weightedExpertSum(routed, scores).reshaped(1, rows, 2_048),
                gate.reshaped(1, rows, 1), shared.reshaped(1, rows, 2_048))
            eval(folded, reference)
            assertBitIdentical(folded, reference, "rows=\(rows)")
        }
    }

    /// The router projection with one SIMD group per (expert, row) against
    /// MLX's one-row `gemv` of each row (the A3B router: BF16 2048 -> 256),
    /// decode and verify widths, inputs and weights of mixed sign and scale.
    func testQwen4RouterGEMVMatchesOneRowProjection() throws {
        // FP32 exposes the raw float chain (no final rounding to hide an ulp).
        for dtype in [DType.bfloat16, .float32] {
            let gate = withRandomState(MLXRandom.RandomState(seed: 101)) {
                Linear(2_048, 256, bias: false)
            }
            gate.update(
                parameters: ModuleParameters.unflattened(
                    gate.parameters().flattened().map { ($0.0, ($0.1 * 3).asType(dtype)) }))
            eval(gate)
            for steps in [1, 2, 3, 4, 7, 16] {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(2_900 + steps))) {
                    (MLXRandom.normal([1, steps, 2_048]) * 2).asType(dtype)
                }
                eval(x)
                let fused = try XCTUnwrap(
                    Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                        Qwen4ExpRouterGEMV.apply(gate, x)
                    })
                let reference = concatenated(
                    (0 ..< steps).map { gate(x[0..., $0 ..< ($0 + 1), 0...]) }, axis: 1)
                eval(fused, reference)
                assertBitIdentical(fused, reference, "\(dtype) S=\(steps)")
            }
        }
    }

    /// The K-split dense QMV against the one-SIMD-group-per-quad QMV, at the
    /// out-projection geometries (K 4096 8-bit, K 8192 4-bit): through
    /// `tryMatmul` in BF16, and both kernels directly at T = float32 (scales
    /// and biases widened exactly) so the raw float chains must match.
    func testQwen4QMVKSplitMatchesDense() throws {
        for (inputs, outputs, bits) in [(4_096, 2_048, 8), (8_192, 1_024, 4), (4_096, 256, 8)] {
            let values = withRandomState(MLXRandom.RandomState(seed: UInt64(4_500 + bits))) {
                MLXRandom.normal([outputs, inputs]) * 0.05
            }
            let (w, scales, biases) = MLX.quantized(
                values, groupSize: 64, bits: bits, mode: .affine)
            let s16 = scales.asType(.bfloat16)
            let b16 = biases!.asType(.bfloat16)
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(4_600 + bits))) {
                (MLXRandom.normal([1, 1, inputs]) * 2).asType(.bfloat16)
            }
            eval(w, s16, b16, x)
            XCTAssertTrue(
                Qwen4ExpAffineQMV.$kSplitOverride.withValue(true) {
                    Qwen4ExpAffineQMV.splitsRows(inputDim: inputs, outputDim: outputs, bits: bits)
                }, "K=\(inputs) bits=\(bits) not split")
            let split = try XCTUnwrap(
                Qwen4ExpAffineQMV.$kSplitOverride.withValue(true) {
                    Qwen4ExpAffineQMV.tryMatmul(
                        x: x, weight: w, scales: s16, biases: b16, bits: bits, groupSize: 64)
                })
            let dense = try XCTUnwrap(
                Qwen4ExpAffineQMV.$kSplitOverride.withValue(false) {
                    Qwen4ExpAffineQMV.tryMatmul(
                        x: x, weight: w, scales: s16, biases: b16, bits: bits, groupSize: 64)
                })
            eval(split, dense)
            assertBitIdentical(split, dense, "bf16 K=\(inputs) N=\(outputs) bits=\(bits)")

            let x32 = x.asType(.float32)
            let s32 = s16.asType(.float32)
            let b32 = b16.asType(.float32)
            let template: [(String, any KernelTemplateArg)] = [
                ("T", MLX.DType.float32), ("BITS", bits), ("GS", 64), ("K_SIZE", inputs),
                ("N_SIZE", outputs),
                (
                    "PACKS_PER_THREAD",
                    Qwen4ExpAffineQMV.packsPerThread(
                        inputDim: inputs, outputDim: outputs, bits: bits)
                ),
            ]
            let tiles = outputs / 8
            let denseKernel = try XCTUnwrap(Qwen4ExpAffineQMVKernels.dense)
            let splitKernel = try XCTUnwrap(Qwen4ExpAffineQMVKernels.split)
            let d32 = denseKernel(
                [x32, w, s32, b32], template: template, grid: (32, 2 * tiles, 1),
                threadGroup: (32, 2, 1), outputShapes: [[1, 1, outputs]], outputDTypes: [.float32])
            let k32 = splitKernel(
                [x32, w, s32, b32], template: template, grid: (32, 8 * tiles, 1),
                threadGroup: (32, 8, 1), outputShapes: [[1, 1, outputs]], outputDTypes: [.float32])
            eval(d32[0], k32[0])
            assertBitIdentical(k32[0], d32[0], "f32 chains K=\(inputs) N=\(outputs) bits=\(bits)")
        }
    }

    // MARK: Compiled MoE decode

    /// A Qwen4 sparse MoE block at the 35B-A3B geometry with the production
    /// packing: 4-bit g64 routed experts, 8-bit g128 shared expert, 8-bit g64
    /// shared gate, BF16 router.
    private func qwen4A3BMoE(seed: UInt64) throws -> Qwen35SparseMoeBlock {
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
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let block = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let block = Qwen35SparseMoeBlock(
                config, fuseGateUp: true, weightedReductionProfile: .qwen4ProductionSwiGLU)
            block.update(
                parameters: ModuleParameters.unflattened(
                    block.parameters().flattened().map { ($0.0, ($0.1 * 0.5).asType(.bfloat16)) }))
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

    func testQwen4CompiledMoEDecodeKeepsBytes() throws {
        XCTAssertTrue(
            Qwen4ExpCompiledMoE.enabled(environment: [:])
                == MLXHardwareInfo.isCompiledDecodeSupported)
        XCTAssertFalse(Qwen4ExpCompiledMoE.enabled(environment: [Qwen4ExpCompiledMoE.flag: "0"]))
        let block = try qwen4A3BMoE(seed: 61)
        for steps in [1, 2, 6, 1] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(700 + steps))) {
                (MLXRandom.normal([1, steps, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            let reference = Qwen4ExpCompiledMoE.$enabledOverride.withValue(false) { block(x) }
            let compiled = Qwen4ExpCompiledMoE.$enabledOverride.withValue(true) { block(x) }
            eval(reference, compiled)
            assertBitIdentical(compiled, reference, "S=\(steps)")
        }
        XCTAssertEqual(block.hasCompiledQwen4Decode, MLXHardwareInfo.isCompiledDecodeSupported)
    }

    func testQwen4MoEDecodeFoldsKeepBytes() throws {
        XCTAssertTrue(Qwen4ExpMoEDecodeFolds.enabled(environment: [:]))
        XCTAssertFalse(
            Qwen4ExpMoEDecodeFolds.enabled(environment: [Qwen4ExpMoEDecodeFolds.flag: "0"]))
        let block = try qwen4A3BMoE(seed: 67)
        for compiled in [false, true] {
            for steps in [1, 2, 3, 6, 7, 8] {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(1_100 + steps))) {
                    (MLXRandom.normal([1, steps, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let (reference, folded) = Qwen4ExpCompiledMoE.$enabledOverride.withValue(compiled) {
                    (
                        Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(false) { block(x) },
                        Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) { block(x) }
                    )
                }
                eval(reference, folded)
                assertBitIdentical(folded, reference, "S=\(steps) compiled=\(compiled)")
            }
        }
    }

    /// The fused shared-expert front against the separate QMV launches and
    /// the compiled SwiGLU, at the A3B shared-expert packing.
    func testQwen4SharedExpertFrontMatchesSeparateLaunches() throws {
        let block = try qwen4A3BMoE(seed: 71)
        for rows in [1, 2, 6, 16] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(1_300 + rows))) {
                (MLXRandom.normal([1, rows, 2048]) * 1.5).asType(.bfloat16)
            }
            eval(x)
            let front = try XCTUnwrap(
                Qwen4ExpMoEDecodeFolds.$enabledOverride.withValue(true) {
                    Qwen4ExpMoEDecodeFolds.sharedExpertFront(
                        x, gate: block.sharedExpert.gateProj, up: block.sharedExpert.upProj,
                        sharedGate: block.sharedExpertGate)
                })
            let g = Qwen4ExpAffineQMM.apply(block.sharedExpert.gateProj, x)
            let u = Qwen4ExpAffineQMM.apply(block.sharedExpert.upProj, x)
            let swiglu = Qwen35DecodeFusions.siluMultiply(g, u)
            let logit = Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
            eval(front.swiglu, front.gateLogit, swiglu, logit)
            assertBitIdentical(front.swiglu, swiglu, "swiglu rows=\(rows)")
            assertBitIdentical(front.gateLogit, logit, "gate logit rows=\(rows)")
        }
    }

    // MARK: Shared expert SwiGLU

    /// `Qwen35DecodeFusions.siluMultiply` (the compiled product the shared
    /// expert takes) against the two kernels it replaces, over BF16 values
    /// from tiny to saturating magnitudes, at decode and verify widths.
    func testSharedExpertCompiledSwiGLUKeepsBytes() throws {
        XCTAssertTrue(Qwen4ExpSharedSwiGLU.enabled(environment: [:]))
        XCTAssertFalse(Qwen4ExpSharedSwiGLU.enabled(environment: [Qwen4ExpSharedSwiGLU.flag: "0"]))
        for (rows, scale) in [(1, 0.01), (1, 1.0), (1, 12.0), (6, 4.0), (16, 40.0)]
            as [(Int, Float)]
        {
            let (gate, up) = withRandomState(MLXRandom.RandomState(seed: UInt64(rows * 97))) {
                (
                    (MLXRandom.normal([1, rows, 512]) * scale).asType(.bfloat16),
                    (MLXRandom.normal([1, rows, 512]) * scale).asType(.bfloat16)
                )
            }
            eval(gate, up)
            let reference = silu(gate) * up
            let fused = Qwen35DecodeFusions.siluMultiply(gate, up)
            eval(reference, fused)
            assertBitIdentical(fused, reference, "rows=\(rows) scale=\(scale)")
        }
    }

    // MARK: Fused Gated DeltaNet convolution

    /// A Qwen4 (`qwen4L2`, sigmoid output gate) Gated DeltaNet with the A3B
    /// head layout scaled down: 4 value heads, 2 key heads of 128.
    private func qwen4GDN(seed: UInt64) throws -> Qwen35GatedDeltaNet {
        let json = """
            {
                "model_type": "qwen3_5_text",
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 32,
                "full_attention_interval": 2,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32
            }
            """
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let gdn = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let gdn = Qwen35GatedDeltaNet(config, qkNormalization: .qwen4L2, outputGate: .sigmoid)
            gdn.update(
                parameters: ModuleParameters.unflattened(
                    gdn.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            return gdn
        }
        quantize(model: gdn, groupSize: 64, bits: 8)
        eval(gdn)
        return gdn
    }

    /// The fused L2 q/k normalization against `Qwen4ExpFusions.l2QK` and the
    /// uncompiled expression, on convolution outputs at the A3B head layout
    /// (16 key heads of 128 ahead of the value channels), at decode, verify
    /// and batched widths, from tiny to large magnitudes.
    func testQwen4FusedL2QKMatchesTheUnfusedNormalization() throws {
        let heads = 16
        let dim = 128
        let scale = MLXArray(pow(Float(dim), -0.5)).asType(.bfloat16)
        var seed: UInt64 = 300
        for (batch, steps) in [(1, 1), (1, 2), (1, 6), (1, 16), (4, 1)] {
            for magnitude in [0.001, 0.3, 3.0, 60.0] as [Float] {
                seed += 1
                let conv = withRandomState(MLXRandom.RandomState(seed: seed)) {
                    (MLXRandom.normal([batch, steps, 2 * heads * dim + 4096]) * magnitude)
                        .asType(.bfloat16)
                }
                eval(conv)
                guard
                    let fused = Qwen4ExpGDNL2QK.apply(
                        convOut: conv, heads: heads, dim: dim, scale: scale)
                else {
                    throw XCTSkip("Qwen4ExpGDNL2QK is not verified on this GPU family")
                }
                let split = MLX.split(conv, indices: [heads * dim, 2 * heads * dim], axis: -1)
                let q = split[0].reshaped(batch, steps, heads, dim)
                let k = split[1].reshaped(batch, steps, heads, dim)
                let compiled = Qwen4ExpFusions.l2QK(q: q, k: k, scale: scale)
                let qPlain = q * rsqrt(q.square().sum(axis: -1, keepDims: true) + 1e-6) * scale
                let kPlain = k * rsqrt(k.square().sum(axis: -1, keepDims: true) + 1e-6)
                eval(fused.q, fused.k, compiled.0, compiled.1, qPlain, kPlain)
                let label = "B=\(batch) S=\(steps) x\(magnitude)"
                assertBitIdentical(fused.q, compiled.0, "q vs compiled \(label)")
                assertBitIdentical(fused.k, compiled.1, "k vs compiled \(label)")
                assertBitIdentical(fused.q, qPlain, "q vs plain \(label)")
                assertBitIdentical(fused.k, kPlain, "k vs plain \(label)")
            }
        }
    }

    func testQwen4FusedL2QKKeepsRecurrentBytes() throws {
        let gdn = try qwen4GDN(seed: 23)
        for steps in [1, 2, 6] {
            let (input, states) = withRandomState(MLXRandom.RandomState(seed: UInt64(500 + steps)))
            {
                let input = (MLXRandom.normal([1, steps, 256]) * 0.5).asType(.bfloat16)
                let states = [
                    CBv2RecurrentLayerState(
                        conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                            .asType(.bfloat16),
                        ssm: (MLXRandom.normal(
                            [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                            .asType(.float32)) as CBv2RecurrentLayerState?
                ]
                return (input, states)
            }
            eval(input, states[0]!.conv!, states[0]!.ssm!)
            let reference = Qwen4ExpGDNL2QK.$enabledOverride.withValue(false) {
                gdn.cbv2Recurrent(input, states: states)
            }
            let fused = Qwen4ExpGDNL2QK.$enabledOverride.withValue(true) {
                gdn.cbv2Recurrent(input, states: states)
            }
            eval(reference.output, fused.output)
            assertBitIdentical(fused.output, reference.output, "output S=\(steps)")
            assertBitIdentical(fused.states[0].ssm!, reference.states[0].ssm!, "ssm S=\(steps)")
        }
    }

    func testQwen4CompiledGDNDecodeStepKeepsBytes() throws {
        XCTAssertFalse(Qwen4ExpCompiledGDN.enabled(environment: [Qwen4ExpCompiledGDN.flag: "0"]))
        let gdn = try qwen4GDN(seed: 29)
        var states: [CBv2RecurrentLayerState?] = withRandomState(MLXRandom.RandomState(seed: 31)) {
            [
                CBv2RecurrentLayerState(
                    conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                        .asType(.bfloat16),
                    ssm: (MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                        .asType(.float32))
            ]
        }
        for step in 0 ..< 4 {
            let input = withRandomState(MLXRandom.RandomState(seed: UInt64(900 + step))) {
                (MLXRandom.normal([1, 1, 256]) * 0.5).asType(.bfloat16)
            }
            eval(input, states[0]!.conv!, states[0]!.ssm!)
            let reference = Qwen4ExpCompiledGDN.$enabledOverride.withValue(false) {
                gdn.cbv2Recurrent(input, states: states)
            }
            let compiled = try XCTUnwrap(
                Qwen4ExpCompiledGDN.$enabledOverride.withValue(true) {
                    gdn.qwen4CompiledDecodeStep(input, states: states)
                })
            eval(reference.output, compiled.output)
            assertBitIdentical(compiled.output, reference.output, "output step \(step)")
            assertBitIdentical(
                compiled.states[0].conv!, reference.states[0].conv!, "conv step \(step)")
            assertBitIdentical(
                compiled.states[0].ssm!, reference.states[0].ssm!, "ssm step \(step)")
            states = [compiled.states[0]]
        }
        XCTAssertTrue(gdn.hasCompiledQwen4DecodeStep)
    }

    func testQwen4FusedGatedNormMatchesTheUnfusedNorm() throws {
        let weight = withRandomState(MLXRandom.RandomState(seed: 41)) {
            (1 + MLXRandom.normal([128]) * 0.1).asType(.bfloat16)
        }
        for (rows, scale) in [(1, 0.01), (1, 1.0), (2, 8.0), (6, 0.3), (16, 40.0)] as [(Int, Float)]
        {
            let (out, gate) = withRandomState(MLXRandom.RandomState(seed: UInt64(rows * 13))) {
                (
                    (MLXRandom.normal([1, rows, 32, 128]) * scale).asType(.bfloat16),
                    (MLXRandom.normal([1, rows, 32, 128]) * 3).asType(.bfloat16)
                )
            }
            eval(out, gate, weight)
            guard
                let fused = Qwen4ExpGDNGatedNorm.apply(
                    out: out, gate: gate, weight: weight, eps: 1e-6)
            else { throw XCTSkip("Qwen4ExpGDNGatedNorm is not verified on this GPU family") }
            let normed = MLXFast.rmsNorm(out, weight: weight, eps: 1e-6)
            let reference = Qwen4ExpFusions.gatedNormFinish(normed, gate).asType(out.dtype)
            eval(fused, reference)
            assertBitIdentical(fused, reference, "rows=\(rows) scale=\(scale)")
        }
    }

    func testQwen4FusedGatedNormKeepsRecurrentBytes() throws {
        let gdn = try qwen4GDN(seed: 37)
        for steps in [1, 2, 6] {
            let (input, states) = withRandomState(MLXRandom.RandomState(seed: UInt64(600 + steps)))
            {
                let input = (MLXRandom.normal([1, steps, 256]) * 0.5).asType(.bfloat16)
                let states = [
                    CBv2RecurrentLayerState(
                        conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                            .asType(.bfloat16),
                        ssm: (MLXRandom.normal(
                            [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                            .asType(.float32)) as CBv2RecurrentLayerState?
                ]
                return (input, states)
            }
            eval(input, states[0]!.conv!, states[0]!.ssm!)
            let reference = Qwen4ExpGDNGatedNorm.$enabledOverride.withValue(false) {
                gdn.cbv2Recurrent(input, states: states)
            }
            let fused = Qwen4ExpGDNGatedNorm.$enabledOverride.withValue(true) {
                gdn.cbv2Recurrent(input, states: states)
            }
            eval(reference.output, fused.output)
            assertBitIdentical(fused.output, reference.output, "output S=\(steps)")
        }
    }

    func testQwen4FusedGatesMatchTheCompiledGates() throws {
        let heads = 16
        let dim = 128
        let valueHeads = 32
        let scale = MLXArray(pow(Float(dim), -0.5)).asType(.bfloat16)
        let (aLog, dtBias) = withRandomState(MLXRandom.RandomState(seed: 51)) {
            (
                (MLXRandom.normal([valueHeads]) * 1.5).asType(.bfloat16),
                (MLXRandom.normal([valueHeads]) * 2).asType(.bfloat16)
            )
        }
        for steps in [1, 2, 6, 16] {
            let (conv, ab) = withRandomState(MLXRandom.RandomState(seed: UInt64(1_500 + steps))) {
                (
                    (MLXRandom.normal([1, steps, 2 * heads * dim + 4096])).asType(.bfloat16),
                    (MLXRandom.normal([1, steps, 2 * valueHeads + 64]) * 6).asType(.bfloat16)
                )
            }
            let b = ab[0..., 0..., 0 ..< valueHeads]
            let a = ab[0..., 0..., valueHeads ..< 2 * valueHeads]
            eval(conv, ab, aLog, dtBias)
            guard
                let fused = Qwen4ExpGDNL2QK.applyWithGates(
                    convOut: conv, heads: heads, dim: dim, scale: scale, a: a, b: b,
                    aLog: aLog, dtBias: dtBias)
            else { throw XCTSkip("fused gates not verified on this GPU family") }
            let qk = try XCTUnwrap(
                Qwen4ExpGDNL2QK.apply(convOut: conv, heads: heads, dim: dim, scale: scale))
            let gates = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: aLog, dtBias: dtBias)
            eval(fused.q, fused.k, fused.g, fused.beta, qk.q, qk.k, gates.g, gates.beta)
            assertBitIdentical(fused.q, qk.q, "q S=\(steps)")
            assertBitIdentical(fused.k, qk.k, "k S=\(steps)")
            assertBitIdentical(fused.g, gates.g, "g S=\(steps)")
            assertBitIdentical(fused.beta, gates.beta, "beta S=\(steps)")
        }
    }

    /// The one-launch GDN step against the four-launch path (conv, q/k norm
    /// + gates, recurrence, gated norm) over chained steps, at the A3B head
    /// layout (16 key heads, 32 value heads of 128).
    func testQwen4FusedGDNStepKeepsRecurrentBytes() throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNFusedStep is not verified on this GPU family")
        let json = """
            {
                "model_type": "qwen3_5_text", "hidden_size": 512, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                "linear_num_value_heads": 32, "linear_num_key_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": 32, "full_attention_interval": 2,
                "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32
            }
            """
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let gdn = withRandomState(MLXRandom.RandomState(seed: 87)) {
            let gdn = Qwen35GatedDeltaNet(config, qkNormalization: .qwen4L2, outputGate: .sigmoid)
            gdn.update(
                parameters: ModuleParameters.unflattened(
                    gdn.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            return gdn
        }
        quantize(model: gdn, groupSize: 64, bits: 8)
        eval(gdn)
        var referenceStates: [CBv2RecurrentLayerState?] = withRandomState(
            MLXRandom.RandomState(seed: 89)
        ) {
            [
                CBv2RecurrentLayerState(
                    conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                        .asType(.bfloat16),
                    ssm: (MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                        .asType(.float32))
            ]
        }
        var fusedStates = referenceStates
        for step in 0 ..< 6 {
            let input = withRandomState(MLXRandom.RandomState(seed: UInt64(2_300 + step))) {
                (MLXRandom.normal([1, 1, 512]) * 0.5).asType(.bfloat16)
            }
            eval(input)
            // The fused launch is taken (not a silent fallback).
            let projected = gdn.projectInputs(input, B: 1, S: 1)
            XCTAssertNotNil(
                Qwen4ExpGDNFusedStep.$enabledOverride.withValue(true) {
                    Qwen4ExpGDNFusedStep.apply(
                        qkv: projected.qkv, z: projected.z, a: projected.a, b: projected.b,
                        convState: fusedStates[0]!.conv!, convWeight: gdn.conv1d.weight,
                        ssm: fusedStates[0]!.ssm!, aLog: gdn.aLog, dtBias: gdn.dtBias,
                        qScale: Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                        valueHeads: 32)
                }, "fused GDN step not eligible at step \(step)")
            let reference = Qwen4ExpGDNFusedStep.$enabledOverride.withValue(false) {
                gdn.cbv2Recurrent(input, states: referenceStates)
            }
            let fused = Qwen4ExpGDNFusedStep.$enabledOverride.withValue(true) {
                gdn.cbv2Recurrent(input, states: fusedStates)
            }
            eval(
                reference.output, fused.output, reference.states[0].conv!, fused.states[0].conv!,
                reference.states[0].ssm!, fused.states[0].ssm!)
            assertBitIdentical(fused.output, reference.output, "output step \(step)")
            assertBitIdentical(
                fused.states[0].conv!, reference.states[0].conv!, "conv step \(step)")
            assertBitIdentical(fused.states[0].ssm!, reference.states[0].ssm!, "ssm step \(step)")
            referenceStates = [reference.states[0]]
            fusedStates = [fused.states[0]]
        }
    }

    /// Exact multirow decode rows (`[B, 1, H]`, each with its own state) take
    /// the fused one-token GDN step: every row's output and states equal its
    /// own one-row step, over chained steps (the second reuses the batched
    /// states), and equal the separate launches'.
    func testQwen4MultirowRowsTakeTheFusedGDNStepWithTheirOneRowBytes() throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNFusedStep is not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 93)
        let rows = 5
        var batchedStates: [CBv2RecurrentLayerState?] = withRandomState(
            MLXRandom.RandomState(seed: 95)
        ) {
            (0 ..< rows).map { _ in
                CBv2RecurrentLayerState(
                    conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                        .asType(.bfloat16),
                    ssm: (MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                        .asType(.float32))
            }
        }
        var rowStates = batchedStates.map { [$0] }
        var separateStates = batchedStates
        for step in 0 ..< 3 {
            let input = withRandomState(MLXRandom.RandomState(seed: UInt64(2_900 + step))) {
                (MLXRandom.normal([rows, 1, 512]) * 0.5).asType(.bfloat16)
            }
            eval(input)
            let projected = gdn.projectInputs(input, B: rows, S: 1)
            XCTAssertNotNil(
                Qwen4ExpGDNFusedStep.apply(
                    qkv: projected.qkv, z: projected.z, a: projected.a, b: projected.b,
                    convState: concatenated(batchedStates.map { $0!.conv! }, axis: 0),
                    convWeight: gdn.conv1d.weight,
                    ssm: concatenated(batchedStates.map { $0!.ssm! }, axis: 0),
                    aLog: gdn.aLog, dtBias: gdn.dtBias,
                    qScale: Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k,
                    normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                    valueHeads: 32), "fused GDN step not eligible for \(rows) rows")
            let batched = Qwen4GDNRowBatch.$fusedStepOverride.withValue(true) {
                gdn.cbv2Recurrent(input, states: batchedStates)
            }
            let separate = Qwen4GDNRowBatch.$fusedStepOverride.withValue(false) {
                gdn.cbv2Recurrent(input, states: separateStates)
            }
            eval(batched.output, separate.output)
            assertBitIdentical(batched.output, separate.output, "fused vs separate step \(step)")
            for row in 0 ..< rows {
                let one = gdn.cbv2Recurrent(input[row ..< row + 1], states: rowStates[row])
                eval(one.output, one.states[0].conv!, one.states[0].ssm!)
                assertBitIdentical(
                    batched.output[row ..< row + 1], one.output, "output row \(row) step \(step)")
                assertBitIdentical(
                    batched.states[row].conv!, one.states[0].conv!, "conv row \(row) step \(step)")
                assertBitIdentical(
                    batched.states[row].ssm!, one.states[0].ssm!, "ssm row \(row) step \(step)")
                rowStates[row] = [one.states[0]]
            }
            batchedStates = batched.states
            separateStates = separate.states
        }
    }

    /// The GDN window step with each row's FP32 state read from its own array
    /// (committed views at an offset inside a stack, as a cohort's rows hand
    /// them back, and one transposed copy) against the launch over their
    /// concatenation: the same
    /// output, conv stack and FP32 state stack bits, at 2, 5 and 8 rows and
    /// windows of 1, 2 and 3 positions.
    func testQwen4GDNRowStatesKeepTheConcatenatedLaunchBytes() throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNFusedStep is not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 97)
        for rows in [2, 5, 8] {
            for steps in [1, 2, 3] {
                let seed = UInt64(3_700 + rows * 10 + steps)
                // Each row's states: position (row % 3) of its own 3-deep stack.
                let (convRows, ssmRows) = withRandomState(MLXRandom.RandomState(seed: seed)) {
                    (0 ..< rows).map { row -> (MLXArray, MLXArray) in
                        let convStack = MLXRandom.normal([3, gdn.convKernelSize - 1, gdn.convDim])
                            .asType(.bfloat16)
                        let ssmStack =
                            (MLXRandom.normal([3, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                            .asType(.float32)
                        let k = row % 3
                        // Row 1: a non-row-contiguous state (the launch must
                        // make it contiguous, not misread it).
                        let ssm =
                            row == 1
                            ? ssmStack[k ..< k + 1].swappedAxes(2, 3) : ssmStack[k ..< k + 1]
                        return (convStack[k ..< k + 1], ssm)
                    }.reduce(into: ([MLXArray](), [MLXArray]())) {
                        $0.0.append($1.0)
                        $0.1.append($1.1)
                    }
                }
                let input = withRandomState(MLXRandom.RandomState(seed: seed + 1)) {
                    (MLXRandom.normal([rows, steps, 512]) * 0.5).asType(.bfloat16)
                }
                eval(convRows + ssmRows + [input])
                let p = gdn.projectInputs(input, B: rows, S: steps)
                let qScale = Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k
                let own = try XCTUnwrap(
                    Qwen4ExpGDNFusedStep.$rowStatesOverride.withValue(true) {
                        Qwen4ExpGDNFusedStep.apply(
                            qkv: p.qkv, z: p.z, a: p.a, b: p.b,
                            convState: concatenated(convRows, axis: 0),
                            convWeight: gdn.conv1d.weight, ssmRows: ssmRows, aLog: gdn.aLog,
                            dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                            eps: gdn.norm.eps, keyHeads: 16, valueHeads: 32)
                    }, "row-state launch not eligible rows=\(rows) S=\(steps)")
                let joined = try XCTUnwrap(
                    Qwen4ExpGDNFusedStep.apply(
                        qkv: p.qkv, z: p.z, a: p.a, b: p.b,
                        convState: concatenated(convRows, axis: 0),
                        convWeight: gdn.conv1d.weight, ssm: concatenated(ssmRows, axis: 0),
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                        valueHeads: 32))
                eval(
                    own.normed, own.convStack, own.stateStack, joined.normed, joined.convStack,
                    joined.stateStack)
                let label = "rows=\(rows) S=\(steps)"
                assertBitIdentical(own.normed, joined.normed, "output \(label)")
                assertBitIdentical(own.convStack, joined.convStack, "conv stack \(label)")
                assertBitIdentical(own.stateStack, joined.stateStack, "state stack \(label)")
                XCTAssertNil(
                    Qwen4ExpGDNFusedStep.$rowStatesOverride.withValue(false) {
                        Qwen4ExpGDNFusedStep.apply(
                            qkv: p.qkv, z: p.z, a: p.a, b: p.b,
                            convState: concatenated(convRows, axis: 0),
                            convWeight: gdn.conv1d.weight, ssmRows: ssmRows, aLog: gdn.aLog,
                            dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                            eps: gdn.norm.eps, keyHeads: 16, valueHeads: 32)
                    }, "kill switch")
            }
        }
    }

    /// Exact multirow decode rows take the two-launch MoE block (router
    /// folded into the front, tail) up to eight rows: every row equals its
    /// own one-row block, at five and eight rows; one-request windows keep
    /// their seven-row bound. Inside the multirow sort scope, as
    /// `Qwen4ExpDecoderLayer.routedMLP` runs it.
    func testQwen4MultirowMoEFoldsKeepEachRowsOneRowBytes() throws {
        try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            try multirowMoEFoldsKeepEachRowsOneRowBytes()
        }
    }

    private func multirowMoEFoldsKeepEachRowsOneRowBytes() throws {
        // From four token rows the router runs as its own launch and the
        // front takes the selected ids (the rows below compare that path).
        XCTAssertTrue(Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: true, tokenRows: 5))
        XCTAssertFalse(Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: true, tokenRows: 3))
        XCTAssertFalse(Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: false, tokenRows: 5))
        let block = try qwen4A3BMoE(seed: 101)
        for rows in [5, 8] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(3_100 + rows))) {
                (MLXRandom.normal([rows, 1, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            let logits = block.gate(x)
            let folded = Qwen4ExpMoEDecodeFolds.routedBlock(
                x, routerLogits: logits, gate: block.sharedExpert.gateProj,
                up: block.sharedExpert.upProj, sharedGate: block.sharedExpertGate,
                sharedDown: block.sharedExpert.downProj, switchMLP: block.switchMLP,
                outputShape: x.shape, multirow: true)
            XCTAssertNotNil(folded, "multirow MoE fold not eligible at \(rows) rows")
            if rows == 8 {
                XCTAssertNil(
                    Qwen4ExpMoEDecodeFolds.routedBlock(
                        x.reshaped(1, rows, 2048), routerLogits: logits.reshaped(1, rows, 256),
                        gate: block.sharedExpert.gateProj, up: block.sharedExpert.upProj,
                        sharedGate: block.sharedExpertGate,
                        sharedDown: block.sharedExpert.downProj, switchMLP: block.switchMLP,
                        outputShape: [1, rows, 2048]))
            }
            let batched = block(x)
            eval(batched)
            for row in 0 ..< rows {
                let one = block(x[row ..< row + 1])
                eval(one)
                assertBitIdentical(batched[row ..< row + 1], one, "rows=\(rows) row \(row)")
            }
        }
        // MTP cohort verify windows (B rows of T tokens, up to 16 token rows):
        // every row equals its own one-request window.
        for (rows, columns) in [(5, 2), (4, 3), (8, 2)] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(3_200 + rows * columns))) {
                (MLXRandom.normal([rows, columns, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            let logits = block.gate(x)
            XCTAssertNotNil(
                Qwen4ExpMoEDecodeFolds.routedBlock(
                    x, routerLogits: logits, gate: block.sharedExpert.gateProj,
                    up: block.sharedExpert.upProj, sharedGate: block.sharedExpertGate,
                    sharedDown: block.sharedExpert.downProj, switchMLP: block.switchMLP,
                    outputShape: x.shape, multirow: true),
                "cohort fold not eligible at \(rows)x\(columns)")
            let batched = block(x)
            eval(batched)
            for row in 0 ..< rows {
                let one = block(x[row ..< row + 1])
                eval(one)
                assertBitIdentical(
                    batched[row ..< row + 1], one, "cohort \(rows)x\(columns) row \(row)")
            }
        }
    }

    /// Multirow MoE launches with rows adjacent on the grid (rows on y, tiles
    /// on z) against the tiles-on-y order: the same bits, through the router
    /// fold (two and three rows), the router launch (five and eight rows)
    /// and cohort windows.
    func testQwen4MultirowMoERowsAdjacentKeepBytes() throws {
        try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            let block = try qwen4A3BMoE(seed: 113)
            for (rows, columns) in [(2, 1), (3, 1), (5, 1), (8, 1), (4, 3)] {
                let x = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(3_500 + rows * 10 + columns))
                ) {
                    (MLXRandom.normal([rows, columns, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let adjacent = Qwen4ExpMoEDecodeFolds.$rowsAdjacentOverride.withValue(true) {
                    block(x)
                }
                let tiled = Qwen4ExpMoEDecodeFolds.$rowsAdjacentOverride.withValue(false) {
                    block(x)
                }
                eval(adjacent, tiled)
                assertBitIdentical(adjacent, tiled, "\(rows)x\(columns)")
            }
        }
    }

    /// Exact multirow router rows on the one-SIMD-group-per-(expert, row)
    /// GEMV against the gathered GEMV: the same block bits at 2, 5 and 8
    /// decode rows and a 4x3 cohort window, and the same logits as each
    /// row's own one-row GEMV.
    func testQwen4MultirowRouterGEMVKeepsBytes() throws {
        try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            let block = try qwen4A3BMoE(seed: 137)
            for (rows, columns) in [(2, 1), (5, 1), (8, 1), (4, 3)] {
                let x = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(4_300 + rows * 10 + columns))
                ) {
                    (MLXRandom.normal([rows, columns, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let gemv = Qwen4ExpRouterGEMV.$multirowOverride.withValue(true) { block(x) }
                let gathered = Qwen4ExpRouterGEMV.$multirowOverride.withValue(false) { block(x) }
                eval(gemv, gathered)
                assertBitIdentical(gemv, gathered, "block \(rows)x\(columns)")
                let logits = try XCTUnwrap(
                    Qwen4ExpRouterGEMV.$multirowOverride.withValue(true) {
                        Qwen4ExpRouterGEMV.applyRows(block.gate, x)
                    })
                for row in 0 ..< rows {
                    let one = try XCTUnwrap(
                        Qwen4ExpRouterGEMV.apply(block.gate, x[row ..< row + 1]))
                    eval(logits, one)
                    assertBitIdentical(
                        logits[row ..< row + 1], one, "logits row \(row) \(rows)x\(columns)")
                }
            }
        }
    }

    /// The paired routed front (two gate and two up rows a SIMD group,
    /// sharing x loads) against the split front: the same block bits at one
    /// row, the router fold (2, 3 rows), the router launch (5, 8 rows) and a
    /// 4x3 cohort window.
    func testQwen4PairedMoEFrontKeepsBytes() throws {
        try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            let block = try qwen4A3BMoE(seed: 131)
            for (rows, columns) in [(1, 1), (2, 1), (3, 1), (5, 1), (8, 1), (4, 3)] {
                let x = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(4_100 + rows * 10 + columns))
                ) {
                    (MLXRandom.normal([rows, columns, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let paired = Qwen4ExpAffineQMV.$frontPairedOverride.withValue(true) { block(x) }
                let split = Qwen4ExpAffineQMV.$frontPairedOverride.withValue(false) { block(x) }
                eval(paired, split)
                assertBitIdentical(paired, split, "paired vs split \(rows)x\(columns)")
            }
        }
    }

    /// Multirow fronts whose ids were routed in their own launch dispatch
    /// each routed tile's assignments in expert order: the same bits as the
    /// rows' slot order and as tiles on y, with rows that share every expert
    /// (repeated rows) and rows that mostly do not, at 4, 5 and 8 rows and a
    /// 4x3 cohort window.
    func testQwen4MultirowMoEExpertOrderKeepsBytes() throws {
        XCTAssertTrue(Qwen4ExpAffineQMV.hasExpertOrderKernel)
        try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            let block = try qwen4A3BMoE(seed: 127)
            for (rows, columns, repeated) in [
                (4, 1, false), (5, 1, true), (8, 1, false), (8, 1, true), (4, 3, true),
            ] {
                var x = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(3_900 + rows * 10 + columns))
                ) {
                    (MLXRandom.normal([rows, columns, 2048]) * 0.8).asType(.bfloat16)
                }
                if repeated {
                    let half = (rows + 1) / 2
                    x = concatenated([x[0 ..< half], x[0 ..< (rows - half)]], axis: 0)
                }
                eval(x)
                let ordered = Qwen4ExpAffineQMV.$expertOrderOverride.withValue(true) { block(x) }
                let slots = Qwen4ExpAffineQMV.$expertOrderOverride.withValue(false) { block(x) }
                let tiled = Qwen4ExpMoEDecodeFolds.$rowsAdjacentOverride.withValue(false) {
                    block(x)
                }
                eval(ordered, slots, tiled)
                let label = "\(rows)x\(columns) repeated=\(repeated)"
                assertBitIdentical(ordered, slots, "expert vs slot order \(label)")
                assertBitIdentical(ordered, tiled, "expert order vs tiles on y \(label)")
            }
        }
    }

    /// The QSA projection fold over exact multirow rows `[B, 1, 2048]`: every
    /// row equals its own one-row fold.
    func testQwen4MultirowQSAProjectionFoldKeepsEachRowsBytes() throws {
        let linears: [Linear] = withRandomState(MLXRandom.RandomState(seed: 103)) {
            [8_192, 512, 512, 640].map { Linear(2_048, $0, bias: false) }
        }
        for linear in linears {
            linear.update(
                parameters: linear.parameters().mapValues { ($0 * 0.5).asType(.bfloat16) })
        }
        let quantized = linears.map { QuantizedLinear($0, groupSize: 64, bits: 8) as Linear }
        for projection in quantized { eval(projection) }
        // Rows-adjacent only above eight token rows (12, 16: cohort windows).
        XCTAssertEqual(Qwen4ExpAffineQMV.adjacentFoldMinimumRows, 8)
        for rows in [2, 5, 8, 12, 16] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(3_300 + rows))) {
                MLXRandom.normal([rows, 1, 2_048]).asType(.bfloat16)
            }
            eval(x)
            let batched = try XCTUnwrap(
                Qwen4ExpQSAProjectionFold.project(x, quantized, rowsAdjacent: true))
            let tiled = try XCTUnwrap(Qwen4ExpQSAProjectionFold.project(x, quantized))
            for index in 0 ..< 4 {
                eval(batched[index], tiled[index])
                assertBitIdentical(
                    batched[index], tiled[index], "adjacent vs tiled \(index) rows=\(rows)")
            }
            for row in 0 ..< rows {
                let one = try XCTUnwrap(
                    Qwen4ExpQSAProjectionFold.project(x[row ..< row + 1], quantized))
                for index in 0 ..< 4 {
                    eval(batched[index], one[index])
                    assertBitIdentical(
                        batched[index][row ..< row + 1], one[index],
                        "projection \(index) rows=\(rows) row \(row)")
                }
            }
        }
    }

    /// A GDN mixer at the A3B head layout (16 key heads, 32 value heads of
    /// 128; hidden 512), BF16, 8-bit projections.
    private func qwen4A3BHeadGDN(seed: UInt64, valueHeads: Int = 32) throws -> Qwen35GatedDeltaNet {
        let json = """
            {
                "model_type": "qwen3_5_text", "hidden_size": 512, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                "linear_num_value_heads": \(valueHeads), "linear_num_key_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": 32, "full_attention_interval": 2,
                "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32
            }
            """
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let gdn = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let gdn = Qwen35GatedDeltaNet(config, qkNormalization: .qwen4L2, outputGate: .sigmoid)
            gdn.update(
                parameters: ModuleParameters.unflattened(
                    gdn.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            return gdn
        }
        quantize(model: gdn, groupSize: 64, bits: 8)
        eval(gdn)
        return gdn
    }

    /// The one-launch verify window (conv, q/k norm, gates, stacked
    /// recurrence, gated norm) against the captured path's launches: the
    /// window output and the committed conv and FP32 states after a
    /// rejection (keep 1), a partial and a full acceptance, at S = 1...7.
    func testQwen4FusedGDNVerifyWindowKeepsCapturedBytes() throws {
        try fusedVerifyWindowKeepsCapturedBytes(valueHeads: 32)
    }

    /// The same at the Flash-Next head layout (16 key, 48 value heads).
    func testQwen4FusedGDNVerifyWindowKeepsCapturedBytesFlashNextHeads() throws {
        try fusedVerifyWindowKeepsCapturedBytes(valueHeads: 48)
    }

    /// The step with eight value rows a SIMD group (16 SIMD groups a head):
    /// the same bits as the separate launches and plain decode.
    func testQwen4FusedGDNStepEightRowsPerSimdgroup() throws {
        try Qwen4ExpGDNFusedStep.$rowsOverride.withValue(8) {
            try fusedVerifyWindowKeepsCapturedBytes(valueHeads: 32)
            try fusedVerifyWindowKeepsCapturedBytes(valueHeads: 48)
        }
    }

    private func fusedVerifyWindowKeepsCapturedBytes(valueHeads: Int) throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNFusedStep is not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 91, valueHeads: valueHeads)
        let spec = CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0, convShape: [1, gdn.convKernelSize - 1, gdn.convDim],
                convDType: .bfloat16,
                ssmShape: [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], ssmDType: .float32)
        ])
        let history = withRandomState(MLXRandom.RandomState(seed: 93)) {
            (MLXRandom.normal([1, 3, 512]) * 0.5).asType(.bfloat16)
        }
        func freshState() throws -> CBv2RecurrentRequestState {
            let state = try CBv2RecurrentRequestState(spec: spec)
            let warm = try state.bind()
            _ = gdn.cbv2Forward(history, modelLayerIndex: 0, recurrentState: [warm])
            _ = try warm.evaluate()
            try warm.commit()
            return state
        }
        for steps in [1, 2, 3, 4, 5, 7] {
            let window = withRandomState(MLXRandom.RandomState(seed: UInt64(3_100 + steps))) {
                (MLXRandom.normal([1, steps, 512]) * 0.5).asType(.bfloat16)
            }
            eval(window)
            // The fused launch is taken (not a silent fallback).
            let probe = try freshState()
            let start = try XCTUnwrap(probe.state(modelLayerIndex: 0))
            let projected = gdn.projectInputs(window, B: 1, S: steps)
            XCTAssertNotNil(
                Qwen4ExpGDNFusedStep.apply(
                    qkv: projected.qkv, z: projected.z, a: projected.a, b: projected.b,
                    convState: start.conv!, convWeight: gdn.conv1d.weight, ssm: start.ssm!,
                    aLog: gdn.aLog, dtBias: gdn.dtBias,
                    qScale: Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k,
                    normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                    valueHeads: valueHeads), "fused GDN window not eligible at S=\(steps)")
            for keep in Array(Set([1, (steps + 1) / 2, steps])).sorted() {
                var results: [(output: MLXArray, conv: MLXArray, ssm: MLXArray)] = []
                for fused in [false, true] {
                    let state = try freshState()
                    let evaluation = try state.bind()
                    let output = Qwen4ExpGDNFusedStep.$verifyOverride.withValue(fused) {
                        gdn.cbv2ForwardCaptured(
                            window, modelLayerIndex: 0, recurrentState: [evaluation],
                            preferCapturedStacks: true)
                    }
                    XCTAssertTrue(evaluation.isCaptured)
                    _ = try evaluation.evaluate()
                    eval(output)
                    try evaluation.commit(keepPositions: keep)
                    let committed = try XCTUnwrap(state.state(modelLayerIndex: 0))
                    let conv = committed.conv! + 0
                    let ssm = committed.ssm! + 0
                    eval(conv, ssm)
                    results.append((output, conv, ssm))
                }
                let label = "HV=\(valueHeads) S=\(steps) keep=\(keep)"
                assertBitIdentical(results[1].output, results[0].output, "output " + label)
                assertBitIdentical(results[1].conv, results[0].conv, "conv " + label)
                assertBitIdentical(results[1].ssm, results[0].ssm, "ssm " + label)
                if keep == steps {
                    // Plain decode of the same tokens, one step at a time:
                    // every window output row and the final states.
                    let serialState = try freshState()
                    var rows: [MLXArray] = []
                    for position in 0 ..< steps {
                        let evaluation = try serialState.bind()
                        let y = gdn.cbv2Forward(
                            window[0..., position ..< position + 1, 0...], modelLayerIndex: 0,
                            recurrentState: [evaluation])
                        _ = try evaluation.evaluate()
                        eval(y)
                        try evaluation.commit()
                        rows.append(y)
                    }
                    let serial = try XCTUnwrap(serialState.state(modelLayerIndex: 0))
                    let serialOut = concatenated(rows, axis: 1)
                    eval(serialOut, serial.conv!, serial.ssm!)
                    assertBitIdentical(results[1].output, serialOut, "serial output " + label)
                    assertBitIdentical(results[1].conv, serial.conv!, "serial conv " + label)
                    assertBitIdentical(results[1].ssm, serial.ssm!, "serial ssm " + label)
                }
            }
        }
    }

    /// An MTP cohort's verify windows (B rows of S tokens, each row with its
    /// own history) through the one fused verify launch: every row's output
    /// and committed conv/FP32 states equal its own one-row fused window, for
    /// a rejection, a partial and a full acceptance.
    func testQwen4CohortVerifyWindowsTakeTheFusedGDNLaunchWithTheirOneRowBytes() throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNFusedStep is not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 107)
        let spec = CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0, convShape: [1, gdn.convKernelSize - 1, gdn.convDim],
                convDType: .bfloat16,
                ssmShape: [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], ssmDType: .float32)
        ])
        let rows = 3
        func freshState(_ row: Int) throws -> CBv2RecurrentRequestState {
            let history = withRandomState(MLXRandom.RandomState(seed: UInt64(109 + row))) {
                (MLXRandom.normal([1, 3 + row, 512]) * 0.5).asType(.bfloat16)
            }
            let state = try CBv2RecurrentRequestState(spec: spec)
            let warm = try state.bind()
            _ = gdn.cbv2Forward(history, modelLayerIndex: 0, recurrentState: [warm])
            _ = try warm.evaluate()
            try warm.commit()
            return state
        }
        for steps in [1, 2] {
            let window = withRandomState(MLXRandom.RandomState(seed: UInt64(3_400 + steps))) {
                (MLXRandom.normal([rows, steps, 512]) * 0.5).asType(.bfloat16)
            }
            eval(window)
            for keep in Array(Set([1, steps])).sorted() {
                let label = "S=\(steps) keep=\(keep)"
                let states = try (0 ..< rows).map { try freshState($0) }
                // The fused launch takes the cohort (not a silent fallback).
                let starts = try states.map { try XCTUnwrap($0.state(modelLayerIndex: 0)) }
                let projected = gdn.projectInputs(window, B: rows, S: steps)
                XCTAssertNotNil(
                    Qwen4ExpGDNFusedStep.apply(
                        qkv: projected.qkv, z: projected.z, a: projected.a, b: projected.b,
                        convState: concatenated(starts.map { $0.conv! }, axis: 0),
                        convWeight: gdn.conv1d.weight,
                        ssm: concatenated(starts.map { $0.ssm! }, axis: 0),
                        aLog: gdn.aLog, dtBias: gdn.dtBias,
                        qScale: Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                        valueHeads: 32), "fused cohort window not eligible " + label)
                let evaluations = try states.map { try $0.bind() }
                let before = Qwen4ExpGDNStackedVerify.snapshot().stacked
                let output = Qwen4GDNRowBatch.$fusedStepOverride.withValue(true) {
                    gdn.cbv2ForwardCaptured(
                        window, modelLayerIndex: 0, recurrentState: evaluations,
                        preferCapturedStacks: true)
                }
                XCTAssertEqual(Qwen4ExpGDNStackedVerify.snapshot().stacked, before + 1, label)
                for evaluation in evaluations {
                    XCTAssertTrue(evaluation.isCaptured)
                    _ = try evaluation.evaluate()
                }
                eval(output)
                for (row, evaluation) in evaluations.enumerated() {
                    try evaluation.commit(keepPositions: keep)
                    let committed = try XCTUnwrap(states[row].state(modelLayerIndex: 0))
                    let one = try freshState(row)
                    let oneEvaluation = try one.bind()
                    let oneOutput = gdn.cbv2ForwardCaptured(
                        window[row ..< row + 1], modelLayerIndex: 0,
                        recurrentState: [oneEvaluation], preferCapturedStacks: true)
                    _ = try oneEvaluation.evaluate()
                    eval(oneOutput)
                    try oneEvaluation.commit(keepPositions: keep)
                    let oneCommitted = try XCTUnwrap(one.state(modelLayerIndex: 0))
                    let (conv, ssm, oneConv, oneSSM) = (
                        committed.conv! + 0, committed.ssm! + 0, oneCommitted.conv! + 0,
                        oneCommitted.ssm! + 0
                    )
                    eval(conv, ssm, oneConv, oneSSM)
                    assertBitIdentical(
                        output[row ..< row + 1], oneOutput, "output row \(row) " + label)
                    assertBitIdentical(conv, oneConv, "conv row \(row) " + label)
                    assertBitIdentical(ssm, oneSSM, "ssm row \(row) " + label)
                }
            }
        }
    }

    /// The one-launch `Qwen4ExpRMSNorm` against its MLX expression at the QSA
    /// q/k norm and indexer layer-norm shapes: split and sliced views of a
    /// projection (decode, verify windows, multirow rows), contiguous FP32,
    /// magnitudes from 1e-3 to 60, and zero rows.
    func testQwen4RMSNormKernelMatchesExpression() throws {
        struct Case {
            let heads: Int
            let dim: Int
            let lead: [Int]
            let dtype: DType
        }
        let cases = [
            Case(heads: 16, dim: 256, lead: [1, 1], dtype: .bfloat16),
            Case(heads: 2, dim: 256, lead: [1, 1], dtype: .bfloat16),
            Case(heads: 4, dim: 128, lead: [1, 1], dtype: .bfloat16),
            Case(heads: 16, dim: 256, lead: [1, 7], dtype: .bfloat16),
            Case(heads: 4, dim: 128, lead: [1, 9], dtype: .bfloat16),
            Case(heads: 16, dim: 256, lead: [8, 1], dtype: .bfloat16),
            Case(heads: 2, dim: 512, lead: [1, 3], dtype: .float32),
            Case(heads: 1, dim: 1_024, lead: [1, 2], dtype: .bfloat16),
            Case(heads: 1, dim: 2_048, lead: [1, 1], dtype: .bfloat16),
            Case(heads: 1, dim: 2_048, lead: [1, 40], dtype: .bfloat16),
            Case(heads: 1, dim: 4_096, lead: [2, 1], dtype: .bfloat16),
        ]
        for (index, c) in cases.enumerated() {
            for magnitude in [Float(1e-3), 1, 60] {
                let norm = Qwen4ExpRMSNorm(dimensions: c.dim, eps: 1e-6)
                let (projection, weight) = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(4_000 + index * 10) + UInt64(magnitude))
                ) {
                    (
                        (MLXRandom.normal(c.lead + [c.heads, 2 * c.dim + 3]) * magnitude)
                            .asType(c.dtype),
                        (MLXRandom.normal([c.dim]) * 0.3).asType(.bfloat16)
                    )
                }
                norm.update(parameters: ModuleParameters.unflattened([("weight", weight)]))
                // A split view (q of q/gate) and a head slice, as the QSA reads them.
                var views = [
                    projection[.ellipsis, 0 ..< c.dim],
                    projection[.ellipsis, (c.dim + 3)...],
                ]
                if c.heads > 1 {
                    views.append(projection[0..., 0..., 1..., 0 ..< c.dim])
                }
                views.append(MLXArray.zeros(c.lead + [c.heads, c.dim], dtype: c.dtype))
                for (v, view) in views.enumerated() {
                    let kernel = try XCTUnwrap(
                        Qwen4ExpRMSNormKernel.$enabledOverride.withValue(true) {
                            Qwen4ExpRMSNormKernel.apply(view, weight: norm.weight, eps: norm.eps)
                        })
                    let routed = Qwen4ExpRMSNormKernel.$enabledOverride.withValue(true) {
                        norm(view)
                    }
                    let reference = norm.expression(view)
                    eval(kernel, routed, reference)
                    let label = "case \(index) magnitude \(magnitude) view \(v)"
                    assertBitIdentical(kernel, reference, label)
                    assertBitIdentical(routed, reference, label + " (module)")
                }
            }
        }
    }

    /// The one-launch index-query prework (q layer norm + text M-RoPE)
    /// against the module ops, for decode rows, verify windows and multirow
    /// rows (one position row or one per batch row), positions across the
    /// rope's range.
    func testQwen4IndexQueryKernelMatchesModuleOps() throws {
        var config = Qwen4ExpTextConfiguration()
        config.modelType = "qwen4_moe_text"
        config.hiddenSize = 2048
        config.attentionHeads = 16
        config.kvHeads = 2
        config.headDim = 256
        let attention = Qwen4ExpAttention(config)
        let normWeight = withRandomState(MLXRandom.RandomState(seed: 4_301)) {
            (MLXRandom.normal([128]) * 0.1).asType(.bfloat16)
        }
        attention.update(
            parameters: ModuleParameters.unflattened([
                ("indexer.q_layernorm.weight", normWeight)
            ]))
        eval(attention)
        let heads = attention.indexer.nHeads
        for (rows, columns, offsets) in [
            (1, 1, [0]), (1, 1, [2_047]), (1, 1, [131_071]), (1, 5, [600]), (1, 7, [5]),
            (4, 1, [3, 900, 70_000, 12]), (3, 4, [1, 2, 3]),
        ] {
            let projected = withRandomState(
                MLXRandom.RandomState(seed: UInt64(4_310 + rows * 10 + columns))
            ) {
                (MLXRandom.normal([rows, columns, heads + 1, 128]) * 3).asType(.bfloat16)
            }
            var ramps: [Int32] = []
            for row in 0 ..< offsets.count {
                for position in offsets[row] ..< offsets[row] + columns {
                    ramps.append(Int32(position))
                }
            }
            let positions = MLXArray(ramps, [offsets.count, columns])
            let fused = Qwen4ExpIndexQueryKernel.$enabledOverride.withValue(true) {
                attention.indexerWindow(projected: projected, positions: positions)
            }
            let reference = Qwen4ExpRMSNormKernel.$enabledOverride.withValue(false) {
                Qwen4ExpIndexQueryKernel.$enabledOverride.withValue(false) {
                    attention.indexerWindow(projected: projected, positions: positions)
                }
            }
            let rotation = try XCTUnwrap(attention.mrope.defaultRotation)
            XCTAssertNotNil(
                Qwen4ExpIndexQueryKernel.$enabledOverride.withValue(true) {
                    Qwen4ExpIndexQueryKernel.apply(
                        projected: projected, heads: heads,
                        weight: attention.indexer.qLayerNorm.weight,
                        eps: attention.indexer.qLayerNorm.eps, positions: positions,
                        invFreq: rotation.invFreq, rotaryDim: rotation.rotaryDim)
                }, "index query kernel not eligible B=\(rows) T=\(columns)")
            eval(fused.queries, reference.queries, fused.rawKeys, reference.rawKeys)
            let label = "B=\(rows) T=\(columns) offsets=\(offsets)"
            assertBitIdentical(fused.queries, reference.queries, "queries " + label)
            assertBitIdentical(fused.rawKeys, reference.rawKeys, "raw keys " + label)
        }
    }

    /// The one-launch QSA q/k prework (q/k norms + MLX fast RoPE on the
    /// first 64 values, array offsets) against `qNorm`/`kNorm` and the
    /// attention's `rope`: decode rows across the offset range, a verify
    /// window and several rows with their own offsets.
    func testQwen4QSAQKKernelMatchesNormsAndRope() throws {
        var config = Qwen4ExpTextConfiguration()
        config.modelType = "qwen4_moe_text"
        config.hiddenSize = 2048
        config.attentionHeads = 16
        config.kvHeads = 2
        config.headDim = 256
        let attention = Qwen4ExpAttention(config)
        let (qWeight, kWeight) = withRandomState(MLXRandom.RandomState(seed: 4_401)) {
            (
                (MLXRandom.normal([256]) * 0.2).asType(.bfloat16),
                (MLXRandom.normal([256]) * 0.2).asType(.bfloat16)
            )
        }
        attention.update(
            parameters: ModuleParameters.unflattened([
                ("q_norm.weight", qWeight), ("k_norm.weight", kWeight),
            ]))
        eval(attention)
        XCTAssertTrue(attention.rope is RoPE)
        for (rows, columns, offsets) in [
            (1, 1, [0]), (1, 1, [1]), (1, 1, [57]), (1, 1, [2_047]), (1, 1, [131_071]),
            (1, 1, [1_000_003]), (1, 5, [600]), (1, 7, [9]), (3, 1, [3, 9_000, 70_001]),
        ] {
            let (qProjection, kProjection) = withRandomState(
                MLXRandom.RandomState(seed: UInt64(4_410 + rows * 10 + columns + offsets[0] % 97))
            ) {
                (
                    (MLXRandom.normal([rows, columns, 16 * 512]) * 2).asType(.bfloat16),
                    (MLXRandom.normal([rows, columns, 2 * 256]) * 2).asType(.bfloat16)
                )
            }
            let q = qProjection.reshaped(rows, columns, 16, -1).split(parts: 2, axis: -1)[0]
            let k = kProjection.reshaped(rows, columns, 2, -1)
            let offsetArray = MLXArray(offsets.map { Int32($0) })
            let referenceQ = attention.rope(
                attention.qNorm.expression(q).transposed(0, 2, 1, 3), offset: offsetArray + 0)
            let referenceK = attention.rope(
                attention.kNorm.expression(k).transposed(0, 2, 1, 3), offset: offsetArray + 0)
            eval(referenceQ, referenceK)
            let label = "B=\(rows) T=\(columns) offsets=\(offsets)"
            for contract in [2, 1, 0] {
                let fused = try XCTUnwrap(
                    Qwen4ExpQSAQKKernel.$enabledOverride.withValue(true) {
                        Qwen4ExpQSAQKKernel.$contractOverride.withValue(contract) {
                            Qwen4ExpQSAQKKernel.apply(
                                q: q, k: k, qWeight: attention.qNorm.weight,
                                kWeight: attention.kNorm.weight, eps: attention.qNorm.eps,
                                offsets: offsetArray, rotaryDim: attention.ropeDims,
                                base: attention.ropeBase)
                        }
                    })
                eval(fused.queries, fused.keys)
                if contract == 2 {
                    assertBitIdentical(fused.queries, referenceQ, "queries " + label)
                    assertBitIdentical(fused.keys, referenceK, "keys " + label)
                } else {
                    // Diagnostic: whether explicit fma (1) / no contraction (0) match.
                    let same =
                        fused.queries.asType(.float32).asArray(Float.self).map(\.bitPattern)
                        == referenceQ.asType(.float32).asArray(Float.self).map(\.bitPattern)
                    print("qwen4-qsa-qk rope variant \(contract) matches stock: \(same) \(label)")
                }
            }
        }
    }

    /// Grouped `Qwen4ExpRMSNorm` (the PLE norms, hc_norm: groups of 2048 over
    /// 4 x 2048) through the kernel against the module's expression, decode,
    /// verify and multirow rows, magnitudes 1e-3 to 60.
    func testQwen4GroupedRMSNormKernelMatchesExpression() throws {
        for (index, lead) in [[1, 1], [1, 3], [5, 1]].enumerated() {
            for magnitude in [Float(1e-3), 1, 60] {
                let norm = Qwen4ExpRMSNorm(dimensions: 8_192, eps: 1e-6, groupSize: 2_048)
                let (x, weight) = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(4_800 + index * 10) + UInt64(magnitude))
                ) {
                    (
                        (MLXRandom.normal(lead + [8_192]) * magnitude).asType(.bfloat16),
                        (MLXRandom.normal([8_192]) * 0.3).asType(.bfloat16)
                    )
                }
                norm.update(parameters: ModuleParameters.unflattened([("weight", weight)]))
                let routed = Qwen4ExpRMSNormKernel.$enabledOverride.withValue(true) { norm(x) }
                XCTAssertNotNil(
                    Qwen4ExpRMSNormKernel.$enabledOverride.withValue(true) {
                        Qwen4ExpRMSNormKernel.apply(
                            x, weight: norm.weight, eps: norm.eps, groupSize: 2_048)
                    })
                let reference = norm.expression(x)
                eval(routed, reference)
                assertBitIdentical(routed, reference, "lead \(lead) magnitude \(magnitude)")
            }
        }
    }

    /// The fused conv + SiLU on EVERY finite BF16 value against the unfused
    /// ops it replaces: `concatenated([state, x])`, MLX's depthwise `conv1d`
    /// and the compiled `silu` (`Qwen4ExpFusions.silu`). With the last tap's
    /// weight 1 and a zero state the conv passes each value through (as both
    /// paths' float accumulators do: from +0, so -0 and the flushed negative
    /// subnormals come out +0 in both), so every BF16 value reaches the
    /// SiLU. The Qwen4 kernel (`preciseSigmoid`, MLX's `Sigmoid` functor)
    /// must match bit for bit, at T = 8 and in B-row layouts. The canonical
    /// Qwen 3.5 kernel's `metal::exp` mismatch count is printed.
    func testQwen4ConvSiLUMatchesMLXSiluOnEveryBF16Value() throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "GatedDeltaConvolution is not verified on this GPU family")
        // All 65536 BF16 bit patterns; NaN and infinity replaced by zero.
        var patterns = [UInt16](repeating: 0, count: 65_536)
        for bits in 0 ..< 65_536 {
            let exponent = (bits >> 7) & 0xFF
            patterns[bits] = exponent == 0xFF ? 0 : UInt16(bits)
        }
        let all = MLXArray(patterns, [65_536]).view(dtype: .bfloat16)
        func unfused(_ state: MLXArray, _ x: MLXArray, _ weight: MLXArray) -> MLXArray {
            Qwen4ExpFusions.silu(
                conv1d(concatenated([state, x], axis: 1), weight, groups: x.dim(2)))
        }
        for (rows, columns) in [(1, 8), (8, 1), (4, 2)] {
            let x = all.reshaped(rows, columns, -1)
            let channels = x.dim(2)
            let state = MLXArray.zeros([rows, 3, channels], dtype: .bfloat16)
            var taps = [Float](repeating: 0, count: channels * 4)
            for c in 0 ..< channels { taps[c * 4 + 3] = 1 }
            let weight = MLXArray(taps, [channels, 4, 1]).asType(.bfloat16)
            eval(x, state, weight)
            let reference = unfused(state, x, weight)
            let precise = try XCTUnwrap(
                GatedDeltaConvolution.$enabledOverride.withValue(true) {
                    GatedDeltaConvolution.apply(
                        state: state, inputs: x, weight: weight, preciseSigmoid: true)
                })
            let canonical = try XCTUnwrap(
                GatedDeltaConvolution.$enabledOverride.withValue(true) {
                    GatedDeltaConvolution.apply(state: state, inputs: x, weight: weight)
                })
            eval(reference, precise.output, canonical.output)
            assertBitIdentical(
                precise.output, reference, "B=\(rows) S=\(columns) Qwen4 conv SiLU vs unfused ops")
            let fastMismatches = zip(
                canonical.output.asType(.float32).asArray(Float.self),
                reference.asType(.float32).asArray(Float.self)
            ).filter { $0.bitPattern != $1.bitPattern }.count
            print(
                "qwen4-conv-silu B=\(rows) S=\(columns): metal::exp kernel differs from the unfused ops on \(fastMismatches) of 65536 BF16 values"
            )
        }
    }

    func testQwen4FusedConvolutionKeepsRecurrentBytes() throws {
        let gdn = try qwen4GDN(seed: 21)
        for steps in [1, 2, 4, 8] {
            for batch in [1, 2] {
                let (input, states) = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(100 + steps * 3 + batch))
                ) {
                    let input = (MLXRandom.normal([batch, steps, 256]) * 0.5).asType(.bfloat16)
                    let states = (0 ..< batch).map { _ in
                        CBv2RecurrentLayerState(
                            conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                                .asType(.bfloat16),
                            ssm: (MLXRandom.normal(
                                [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                                .asType(.float32)) as CBv2RecurrentLayerState?
                    }
                    return (input, states)
                }
                eval(input)
                for state in states { eval(state!.conv!, state!.ssm!) }
                let reference = GatedDeltaConvolution.$enabledOverride.withValue(false) {
                    gdn.cbv2Recurrent(input, states: states)
                }
                let fused = GatedDeltaConvolution.$enabledOverride.withValue(true) {
                    gdn.cbv2Recurrent(input, states: states)
                }
                eval(reference.output, fused.output)
                let label = "S=\(steps) B=\(batch)"
                assertBitIdentical(fused.output, reference.output, "output \(label)")
                for row in 0 ..< batch {
                    assertBitIdentical(
                        fused.states[row].conv!, reference.states[row].conv!, "conv \(label)")
                    assertBitIdentical(
                        fused.states[row].ssm!, reference.states[row].ssm!, "ssm \(label)")
                }
            }
        }
    }

    /// Chained multirow decode steps whose rows hand back the previous step's
    /// staged views reuse the batched states: every output and state stays
    /// bit-identical to concatenating the rows each step.
    func testQwen4UnchangedCohortReusesBatchedStatesWithTheSameBytes() throws {
        let gdn = try qwen4GDN(seed: 29)
        let batch = 3
        let steps = 4
        let initial = withRandomState(MLXRandom.RandomState(seed: 700)) {
            (0 ..< batch).map { _ in
                CBv2RecurrentLayerState(
                    conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                        .asType(.bfloat16),
                    ssm: (MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                        .asType(.float32)) as CBv2RecurrentLayerState?
            }
        }
        let inputs = (0 ..< steps).map { step in
            withRandomState(MLXRandom.RandomState(seed: UInt64(710 + step))) {
                (MLXRandom.normal([batch, 1, 256]) * 0.5).asType(.bfloat16)
            }
        }
        for state in initial { eval(state!.conv!, state!.ssm!) }
        for input in inputs { eval(input) }
        func run(reuse: Bool) -> [(MLXArray, [CBv2RecurrentLayerState])] {
            Qwen4GDNRowBatch.$enabledOverride.withValue(reuse) {
                var states = initial
                var results: [(MLXArray, [CBv2RecurrentLayerState])] = []
                for input in inputs {
                    let step = gdn.cbv2Recurrent(input, states: states)
                    eval([step.output] + step.states.flatMap { [$0.conv!, $0.ssm!] })
                    results.append((step.output, step.states))
                    states = step.states.map { $0 as CBv2RecurrentLayerState? }
                }
                return results
            }
        }
        let reference = run(reuse: false)
        let reused = run(reuse: true)
        for (step, (expected, actual)) in zip(reference, reused).enumerated() {
            assertBitIdentical(actual.0, expected.0, "output step \(step)")
            for row in 0 ..< batch {
                assertBitIdentical(
                    actual.1[row].conv!, expected.1[row].conv!, "conv \(step)/\(row)")
                assertBitIdentical(actual.1[row].ssm!, expected.1[row].ssm!, "ssm \(step)/\(row)")
            }
        }
    }
}
