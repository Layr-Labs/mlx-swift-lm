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
        // Verify-window widths: the grouped launch (one threadgroup per tile,
        // every row's simdgroups) and the rows-on-z launch; every row also
        // equals its own one-token fold.
        for rows in [1, 2, 3, 4, 6, 8] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(1_700 + rows))) {
                MLXRandom.normal([1, rows, 2_048]).asType(.bfloat16)
            }
            eval(x)
            for grouped in [true, false] {
                let fused = try XCTUnwrap(
                    Qwen4ExpAffineQMV.$multiGroupedOverride.withValue(grouped) {
                        Qwen4ExpQSAProjectionFold.project(x, quantized)
                    })
                XCTAssertEqual(fused.count, 4)
                for (index, linear) in quantized.enumerated() {
                    let reference = Qwen4ExpAffineQMM.apply(linear, x)
                    eval(fused[index], reference)
                    assertBitIdentical(
                        fused[index], reference,
                        "projection \(index) rows=\(rows) grouped=\(grouped)")
                    for row in 0 ..< rows where rows > 1 {
                        let one = try XCTUnwrap(
                            Qwen4ExpQSAProjectionFold.project(x[0..., row ..< row + 1], quantized))
                        eval(one[index])
                        assertBitIdentical(
                            fused[index][0..., row ..< row + 1], one[index],
                            "projection \(index) rows=\(rows) row \(row) grouped=\(grouped) vs one token"
                        )
                    }
                }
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

    /// Replacing the projections on the same `SwitchGLU`, directly or through
    /// the parent block, serves the new projections.
    func testQwen4MoEPrefillReadsReplacedProjectionsOnSameOwner() throws {
        func assertServes(
            _ owner: SwitchGLU,
            _ expected: (
                gateUp: Qwen4ExpSparseMoePrefill.Bank, down: Qwen4ExpSparseMoePrefill.Bank
            ),
            not old: (gateUp: Qwen4ExpSparseMoePrefill.Bank, down: Qwen4ExpSparseMoePrefill.Bank),
            _ label: String
        ) throws {
            let actual = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(owner), label)
            XCTAssertFalse(actual.gateUp.weight === old.gateUp.weight, label)
            XCTAssertFalse(actual.down.weight === old.down.weight, label)
            for (got, fresh) in [(actual.gateUp, expected.gateUp), (actual.down, expected.down)] {
                XCTAssertTrue(got.weight === fresh.weight, label)
                XCTAssertTrue(got.scales === fresh.scales, label)
                XCTAssertTrue(got.biases === fresh.biases, label)
            }
        }
        let owner = try qwen4A3BMoE(seed: 151).switchMLP
        let old = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(owner))
        let replacement = try qwen4A3BMoE(seed: 181).switchMLP
        let expected = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(replacement))
        owner.update(modules: ModuleChildren.unflattened(replacement.leafModules().flattened()))
        try assertServes(owner, expected, not: old, "owner update")

        let block = try qwen4A3BMoE(seed: 191)
        let before = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP))
        let next = try qwen4A3BMoE(seed: 99).switchMLP
        let nextBanks = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(next))
        block.update(
            modules: ModuleChildren.unflattened(
                next.leafModules().flattened().map { ("switch_mlp.\($0.0)", $0.1) }))
        try assertServes(block.switchMLP, nextBanks, not: before, "parent update")
    }

    /// Each new block gets its own projections, also when it is allocated
    /// where an earlier block lived.
    func testQwen4MoEPrefillIgnoresARecycledOwnerAddress() throws {
        var owners = Set<ObjectIdentifier>()
        var reused = 0
        for seed: UInt64 in [173, 191, 181, 151, 99, 61, 67, 83] {
            let block = try qwen4A3BMoE(seed: seed)
            if !owners.insert(ObjectIdentifier(block.switchMLP)).inserted { reused += 1 }
            let banks = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP))
            let gateUp = try XCTUnwrap(block.switchMLP.gateUpProj as? QuantizedSwitchLinear)
            let down = try XCTUnwrap(block.switchMLP.downProjection as? QuantizedSwitchLinear)
            XCTAssertTrue(banks.gateUp.weight === gateUp.weight, "seed \(seed)")
            XCTAssertTrue(banks.down.weight === down.weight, "seed \(seed)")
            XCTAssertTrue(banks.down.scales === down.scales, "seed \(seed)")
        }
        print("[qwen4-prefill-banks] owner address reused \(reused) of 7 times")
    }

    /// Opt-in timing of the prefill bank lookup, the prefill dispatch and
    /// decode-shaped block calls (`DARKBLOOM_QWEN4_BANK_CACHE_BENCH=1`).
    func testQwen4MoEPrefillBankCacheBench() throws {
        guard ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_BANK_CACHE_BENCH"] == "1" else {
            throw XCTSkip("bank cache bench not opted in")
        }
        let block = try qwen4A3BMoE(seed: 151)
        func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
        func nanoseconds(_ body: () -> Void) -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            body()
            return Double(DispatchTime.now().uptimeNanoseconds - start)
        }
        func report(_ name: String, _ values: [Double]) {
            print(
                "[qwen4-bank-bench] \(name) median=\(String(format: "%.4f", median(values)))"
                    + " min=\(String(format: "%.4f", values.min() ?? 0)) n=\(values.count)")
        }
        XCTAssertNotNil(Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP))
        let calls = 100_000
        report(
            "lookup_ns",
            (0 ..< 9).map { _ in
                nanoseconds {
                    for _ in 0 ..< calls {
                        _ = Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP)
                    }
                } / Double(calls)
            })
        for tokens in [33, 300, 2048] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(4_500 + tokens))) {
                (MLXRandom.normal([1, tokens, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            func run() {
                let y = Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
                    Qwen4ExpSparseMoePrefill.apply(block, x)
                }
                XCTAssertNotNil(y)
                if let y { eval(y) }
            }
            for _ in 0 ..< 3 { run() }
            report("prefill_ms T=\(tokens)", (0 ..< 15).map { _ in nanoseconds(run) / 1e6 })
        }
        for tokens in [1, 4] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(4_600 + tokens))) {
                (MLXRandom.normal([1, tokens, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            func run() { eval(block(x)) }
            for _ in 0 ..< 5 { run() }
            report("decode_block_ms T=\(tokens)", (0 ..< 40).map { _ in nanoseconds(run) / 1e6 })
        }
    }

    func testQwen4MoEPrefillReleasesExpertProjections() throws {
        weak var previous: SwitchLinear?
        for seed: UInt64 in [173, 191, 151] {
            try autoreleasepool {
                let block = try qwen4A3BMoE(seed: seed)
                let banks = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP))
                let down = try XCTUnwrap(block.switchMLP.downProjection as? QuantizedSwitchLinear)
                XCTAssertTrue(banks.down.weight === down.weight)
                previous = down
            }
            XCTAssertNil(previous, "prefill retained seed \(seed) after block unload")
        }
    }

    /// The Qwen4 MoE prefill dispatch (`Qwen4ExpSparseMoePrefill`) against
    /// the shared block: the same bits for prompt windows of 33, 64, 300 and
    /// 2048 tokens; 32 tokens and below (at most 256 sorted assignments, the
    /// per-assignment QMV) stay on the block (nil).
    func testQwen4MoEPrefillDispatchKeepsTheBlocksBytes() throws {
        try skipUnlessExactSharedGate()
        XCTAssertEqual(
            Qwen4ExpSparseMoePrefill.qmvSortedAssignmentLimit, Qwen4ExpAffineQMV.maxAssignments)
        let block = try qwen4A3BMoE(seed: 151)
        for tokens in [33, 64, 300, 2048] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(4_500 + tokens))) {
                (MLXRandom.normal([1, tokens, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            let before = Qwen4ExpSparseMoePrefill.snapshot()
            let prefill = try XCTUnwrap(
                Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
                    Qwen4ExpSparseMoePrefill.apply(block, x)
                }, "T=\(tokens) not covered")
            XCTAssertEqual(Qwen4ExpSparseMoePrefill.snapshot(), before + 1)
            let reference = block(x)
            eval(prefill, reference)
            assertBitIdentical(prefill, reference, "T=\(tokens)")
        }
        let short = MLXArray.zeros([1, 32, 2048], dtype: .bfloat16)
        XCTAssertNil(
            Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
                Qwen4ExpSparseMoePrefill.apply(block, short)
            })
        XCTAssertNil(
            Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(false) {
                Qwen4ExpSparseMoePrefill.apply(
                    block, MLXArray.zeros([1, 64, 2048], dtype: .bfloat16))
            })
    }

    func testQwen4MoEPrefillSIMDRouterRuntimeRows() {
        for rows in [17, 18, 19, 20, 33, 64, 300, 2048] {
            let x = MLXRandom.normal([1, rows, 256], key: MLXRandom.key(UInt64(rows)))
                .asType(.bfloat16)
            let got = Qwen4ExpPrefillMoE.fusedRouteSG(x)
            let stock = qwen35A3BStockRoute(
                softmax(x, axis: -1, precise: true), topK: 8, normalize: true)
            eval(got.expertIDs, got.routeScores, stock.expertIDs, stock.routeScores)
            assertBitIdentical(got.expertIDs, stock.expertIDs, "SIMD ids rows=\(rows)")
            assertBitIdentical(got.routeScores, stock.routeScores, "SIMD scores rows=\(rows)")
        }
    }

    // MARK: Row-owned prefill router opt-in

    func testQwen4MoEPrefillRowRouterSwitchAcceptsExactOne() {
        let flag = Qwen4ExpSparseMoeRowRouter.envFlag
        XCTAssertEqual(flag, "DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER")
        XCTAssertFalse(Qwen4ExpSparseMoeRowRouter.isEnabled(environment: [:]))
        for on in ["1", " 1 ", "\t1\n"] {
            XCTAssertTrue(Qwen4ExpSparseMoeRowRouter.isEnabled(environment: [flag: on]), on)
        }
        for off in ["", "0", "2", "01", "true", "on", "yes", " 0 ", "1x"] {
            XCTAssertFalse(Qwen4ExpSparseMoeRowRouter.isEnabled(environment: [flag: off]), off)
        }
    }

    func testQwen4MoEPrefillRowRouterAppliesGuard() {
        for rows in [33, 64, 300, 2_048] {
            let ok = MLXArray.zeros([1, rows, 256], dtype: .bfloat16)
            XCTAssertTrue(Qwen4ExpSparseMoeRowRouter.applies(probabilities: ok, rows: rows))
            XCTAssertFalse(Qwen4ExpSparseMoeRowRouter.applies(probabilities: ok, rows: rows + 1))
        }
        XCTAssertFalse(
            Qwen4ExpSparseMoeRowRouter.applies(
                probabilities: MLXArray.zeros([1, 64, 256], dtype: .float32), rows: 64))
        XCTAssertFalse(
            Qwen4ExpSparseMoeRowRouter.applies(
                probabilities: MLXArray.zeros([1, 64, 255], dtype: .bfloat16), rows: 64))
        XCTAssertFalse(
            Qwen4ExpSparseMoeRowRouter.applies(
                probabilities: MLXArray.zeros([2, 64, 256], dtype: .bfloat16), rows: 64))
        XCTAssertFalse(
            Qwen4ExpSparseMoeRowRouter.applies(
                probabilities: MLXArray.zeros([64, 256], dtype: .bfloat16), rows: 64))
        XCTAssertFalse(
            Qwen4ExpSparseMoeRowRouter.applies(
                probabilities: MLXArray.zeros([1, 0, 256], dtype: .bfloat16), rows: 0))
    }

    /// The row-owned prefill router returns the stock route's ids and scores
    /// bits for windows of 33, 300 and 2,048 rows, random and with exact ties.
    func testQwen4MoEPrefillRowRouterKeepsTheStockRouteBits() throws {
        for rows in [33, 300, 2_048] {
            let random = withRandomState(MLXRandom.RandomState(seed: UInt64(6_100 + rows))) {
                softmax(
                    (MLXRandom.normal([1, rows, 256]) * 2).asType(.bfloat16), axis: -1,
                    precise: true)
            }
            eval(random)
            let ties = tiedProbabilities(shape: [1, rows, 256], seed: UInt64(6_200 + rows))
            for (label, probabilities) in [("random", random), ("ties", ties)] {
                XCTAssertTrue(
                    Qwen4ExpSparseMoeRowRouter.applies(probabilities: probabilities, rows: rows))
                Qwen4ExpSparseMoeRowRouter.resetInvocationCount()
                let routed = Qwen4ExpSparseMoeRowRouter.route(
                    probabilities: probabilities, rows: rows)
                XCTAssertEqual(Qwen4ExpSparseMoeRowRouter.invocationCount(), 1)
                let stock = qwen35A3BStockRoute(probabilities, topK: 8, normalize: true)
                eval(routed.expertIDs, routed.routeScores, stock.expertIDs, stock.routeScores)
                assertBitIdentical(
                    routed.expertIDs, stock.expertIDs, "ids rows=\(rows) \(label)")
                assertBitIdentical(
                    routed.routeScores, stock.routeScores, "scores rows=\(rows) \(label)")
            }
        }
    }

    /// The row-owned router inside `Qwen4ExpSparseMoePrefill`: on and off give
    /// the block's output bits for windows of 33, 300 and 2,048 tokens; the
    /// router is not reached with the row-router override off or on a window
    /// the prefill dispatch leaves to the block.
    func testQwen4MoEPrefillRowRouterKeepsTheBlocksBytes() throws {
        let block = try qwen4A3BMoE(seed: 153)
        for tokens in [33, 300, 2_048] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(6_300 + tokens))) {
                (MLXRandom.normal([1, tokens, 2048]) * 0.8).asType(.bfloat16)
            }
            eval(x)
            Qwen4ExpSparseMoeRowRouter.resetInvocationCount()
            let parent = try XCTUnwrap(
                Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
                    Qwen4ExpSparseMoeRowRouter.$enabledOverride.withValue(false) {
                        Qwen4ExpSparseMoePrefill.apply(block, x)
                    }
                }, "T=\(tokens) not covered")
            XCTAssertEqual(
                Qwen4ExpSparseMoeRowRouter.invocationCount(), 0,
                "T=\(tokens): the switch off keeps the stock route")
            let routed = try XCTUnwrap(
                Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
                    Qwen4ExpSparseMoeRowRouter.$enabledOverride.withValue(true) {
                        Qwen4ExpSparseMoePrefill.apply(block, x)
                    }
                }, "T=\(tokens) not covered")
            XCTAssertEqual(
                Qwen4ExpSparseMoeRowRouter.invocationCount(), 1,
                "T=\(tokens): the row-owned route ran once")
            eval(parent, routed)
            assertBitIdentical(routed, parent, "T=\(tokens)")
        }
        Qwen4ExpSparseMoeRowRouter.resetInvocationCount()
        XCTAssertNil(
            Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
                Qwen4ExpSparseMoeRowRouter.$enabledOverride.withValue(true) {
                    Qwen4ExpSparseMoePrefill.apply(
                        block, MLXArray.zeros([1, 32, 2048], dtype: .bfloat16))
                }
            })
        XCTAssertEqual(
            Qwen4ExpSparseMoeRowRouter.invocationCount(), 0,
            "windows the prefill dispatch leaves to the block do not route")
    }

    // MARK: Tensor-unit expert GEMMs (Qwen4ExpNAXGateUp)

    func testQwen4MoENAXSwitchesParse() {
        let production = Qwen4ExpNAXGateUp.Options.production
        XCTAssertEqual(
            production,
            Qwen4ExpNAXGateUp.Options(
                tileRows: 64, doubleBuffer: false, gridX: 32, rowMap: true, swiGLU: true,
                down: true))
        XCTAssertEqual(Qwen4ExpNAXGateUp.parse([:]), production)
        XCTAssertEqual(Qwen4ExpNAXGateUp.parse(["DARKBLOOM_QWEN4_MOE_NAX_GATEUP": "1"]), production)
        for off in ["0", "false", "no", "off", " OFF "] {
            XCTAssertNil(Qwen4ExpNAXGateUp.parse(["DARKBLOOM_QWEN4_MOE_NAX_GATEUP": off]), off)
        }
        XCTAssertEqual(
            Qwen4ExpNAXGateUp.parse([
                "DARKBLOOM_QWEN4_MOE_NAX_ROWMAP": "0", "DARKBLOOM_QWEN4_MOE_NAX_SWIGLU": "off",
                "DARKBLOOM_QWEN4_MOE_NAX_DOWN": "false",
            ]),
            Qwen4ExpNAXGateUp.Options(
                tileRows: 64, doubleBuffer: false, gridX: 32, rowMap: false, swiGLU: false,
                down: false))
        // A test process without the device-test opt-in never runs the NAX
        // kernels (the dispatch keeps the stock graph).
        if ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_NAX_DEVICE_TESTS"] != "1" {
            XCTAssertFalse(Qwen4ExpNAXGateUp.available)
            XCTAssertNil(Qwen4ExpNAXGateUp.activeOptions)
        }
        // The schedule, the self-check mode and the device self-test are build
        // settings (-DQWEN4_NAX_DIAG_* in diagnostic builds): the former
        // environment variables change nothing.
        XCTAssertEqual(
            Qwen4ExpNAXGateUp.parse([
                "DARKBLOOM_QWEN4_MOE_NAX_BM": "128", "DARKBLOOM_QWEN4_MOE_NAX_SCHED": "db",
                "DARKBLOOM_QWEN4_MOE_NAX_GX": "0", "DARKBLOOM_QWEN4_MOE_NAX_CHECK": "off",
                "DARKBLOOM_QWEN4_MOE_NAX_SELFTEST": "1",
            ]), production)
        XCTAssertEqual(Qwen4ExpNAXGateUp.check, .first)
        XCTAssertFalse(Qwen4ExpNAXGateUp.selfTestRequested)

        // The wide gate/up schedule is an explicit opt-in; unset and off keep
        // the parent 64-row schedule.
        XCTAssertFalse(Qwen4ExpNAXGateUp.wideGateUpEnabled(environment: [:]))
        for on in ["1", "true", "yes", "on", " ON "] {
            XCTAssertTrue(
                Qwen4ExpNAXGateUp.wideGateUpEnabled(
                    environment: [Qwen4ExpNAXGateUp.wideGateUpEnvironmentFlag: on]), on)
        }
        for off in ["0", "false", "no", "off", " OFF "] {
            XCTAssertFalse(
                Qwen4ExpNAXGateUp.wideGateUpEnabled(
                    environment: [Qwen4ExpNAXGateUp.wideGateUpEnvironmentFlag: off]), off)
        }
    }

    /// `DARKBLOOM_QWEN4_EXACT_SHARED_GATE=0` is the rollback: the A3B prefill
    /// keeps the shared block, so the dispatch has no bytes to compare.
    private func skipUnlessExactSharedGate() throws {
        if !Qwen4ExpExactSharedGate.enabled() {
            throw XCTSkip("EXACT_SHARED_GATE=0 keeps the shared block: no MoE prefill dispatch")
        }
    }

    func testQwen4MoENAXWideGateUpScheduleThresholdAndRollback() {
        let production = Qwen4ExpNAXGateUp.Options(
            tileRows: 64, doubleBuffer: false, gridX: 32, rowMap: true, swiGLU: true, down: true)
        let rolledBack = Qwen4ExpNAXGateUp.$wideGateUpOverride.withValue(false) {
            [1024, 2048, 4096].map {
                Qwen4ExpNAXGateUp.gateUpOptions(forPromptTokens: $0, production)
            }
        }
        XCTAssertEqual(rolledBack, [production, production, production])
        var wide = production
        wide.tileRows = 128
        let enabled = Qwen4ExpNAXGateUp.$wideGateUpOverride.withValue(true) {
            [1023, 1024, 2048, 4096].map {
                Qwen4ExpNAXGateUp.gateUpOptions(forPromptTokens: $0, production)
            }
        }
        XCTAssertEqual(enabled, [production, wide, wide, wide])
        let alreadyWide = Qwen4ExpNAXGateUp.$wideGateUpOverride.withValue(true) {
            Qwen4ExpNAXGateUp.gateUpOptions(
                forPromptTokens: 4096, Qwen4ExpNAXGateUp.Options(tileRows: 128))
        }
        XCTAssertEqual(alreadyWide.tileRows, 128)
        XCTAssertEqual(
            Qwen4ExpNAXGateUp.parse(["DARKBLOOM_QWEN4_MOE_NAX_BM": "128"]), production)
    }

    /// NAX kernels run only on hosts that opt in (DARKBLOOM_QWEN4_NAX_DEVICE_TESTS=1
    /// and tensor units): the overnight rule keeps them off Mac A's GPU even
    /// where it reports them. The proof elsewhere is the self-check + longexact.
    private func skipUnlessNAXDeviceTests() throws {
        guard ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_NAX_DEVICE_TESTS"] == "1" else {
            throw XCTSkip("Qwen4ExpNAXGateUp: NAX device tests not opted in")
        }
        guard Qwen4ExpNAXGateUp.available else {
            throw XCTSkip("Qwen4ExpNAXGateUp: no tensor units on this GPU")
        }
    }

    /// The schedule variants the switches select (bm, sched, gx), each also
    /// row-mapped and with the SwiGLU epilogue.
    private static let naxSchedules: [Qwen4ExpNAXGateUp.Options] = [
        .init(),
        .init(tileRows: 128),
        .init(doubleBuffer: true),
        .init(gridX: 32),
        .init(tileRows: 128, doubleBuffer: true, gridX: 32),
    ]

    /// Every kernel variant against MLX's sorted gather QMM (and the compiled
    /// silu(gate) * up) on the A3B banks, bit for bit: random and skewed routes
    /// (one-row experts, empty experts, multi-tile runs with partial tiles).
    /// Needs the tensor units (the stock path is then MLX's sorted NAX kernel)
    /// and the device-test opt-in.
    func testQwen4MoENAXKernelsKeepMLXsBytes() throws {
        try skipUnlessNAXDeviceTests()
        let block = try qwen4A3BMoE(seed: 173)
        let banks = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP))
        for (tokens, experts) in [(128, 256), (300, 256), (300, 12), (2048, 256)] {
            let (x, scores) = withRandomState(
                MLXRandom.RandomState(seed: UInt64(9_100 + tokens + experts))
            ) {
                (
                    (MLXRandom.normal([tokens, 2048]) * 0.8).asType(.bfloat16),
                    MLXRandom.uniform(0 ..< 1, [tokens, experts])
                )
            }
            let route = argSort(scores, axis: -1)[0..., ..<8].asType(.uint32)
            let flat = route.flattened()
            let order = argSort(flat)
            let ids = flat[order].asType(.uint32)
            let rowMap = order.floorDivide(8).asType(.uint32)
            let rows = MLX.expandedDimensions(x[rowMap], axis: -2)
            eval(x, ids, rowMap, rows)
            func stock(_ input: MLXArray, _ bank: Qwen4ExpSparseMoePrefill.Bank) -> MLXArray {
                MLX.gatherQuantizedMM(
                    input, bank.weight, scales: bank.scales, biases: bank.biases,
                    lhsIndices: nil, rhsIndices: ids, transpose: true, groupSize: 64, bits: 4,
                    mode: .affine, sortedIndices: true)
            }
            let gateUp = stock(rows, banks.gateUp)
            let activated = compiledSiluProduct(
                gateUp[.ellipsis, ..<512], gateUp[.ellipsis, 512...])
            let down = stock(activated, banks.down)
            eval(gateUp, activated, down)
            for options in Self.naxSchedules {
                let label = "T=\(tokens) E=\(experts) \(options)"
                for mapped in [false, true] {
                    let input = mapped ? x : rows
                    XCTAssertTrue(
                        Qwen4ExpNAXGateUp.supports(
                            x: input, ids: ids, rowMap: mapped ? rowMap : nil,
                            weight: banks.gateUp.weight, scales: banks.gateUp.scales,
                            biases: banks.gateUp.biases), label)
                    for swiGLU in [false, true] {
                        let got = Qwen4ExpNAXGateUp.launch(
                            x: input, ids: ids, rowMap: mapped ? rowMap : nil,
                            weight: banks.gateUp.weight, scales: banks.gateUp.scales,
                            biases: banks.gateUp.biases, swiGLU: swiGLU, options: options)
                        eval(got)
                        assertBitIdentical(
                            got, swiGLU ? activated : gateUp,
                            "\(label) gate/up\(mapped ? " row map" : "")\(swiGLU ? " swiglu" : "")")
                    }
                }
                let gotDown = Qwen4ExpNAXGateUp.launch(
                    x: activated, ids: ids, rowMap: nil, weight: banks.down.weight,
                    scales: banks.down.scales, biases: banks.down.biases, swiGLU: false,
                    options: options)
                eval(gotDown)
                assertBitIdentical(gotDown, down, "\(label) down")
            }
        }
    }

    /// The kernels serve only MLX's sorted NAX route: our MLX fork's
    /// `takes_sorted_rhs_route` (`B >= 16 && B / E >= 4`), so 1024 sorted rows
    /// (128 tokens) for A3B, below which MLX's gather QMV has other arithmetic.
    func testQwen4MoENAXServesOnlyMLXsSortedRoute() {
        XCTAssertEqual(Qwen4ExpNAXGateUp.sortedRouteRows(experts: 256), 1024)
        XCTAssertEqual(Qwen4ExpNAXGateUp.sortedRouteRows(experts: 4), 16)
        let weight = MLXArray.zeros([256, 64, 256], dtype: .uint32)
        let scales = MLXArray.zeros([256, 64, 32], dtype: .bfloat16)
        for (rows, takes) in [(1023, false), (1024, true), (264, false)] {
            let ids = MLXArray.zeros([rows], dtype: .uint32)
            let x = MLXArray.zeros([rows, 1, 2048], dtype: .bfloat16)
            XCTAssertEqual(
                Qwen4ExpNAXGateUp.supports(
                    x: x, ids: ids, rowMap: nil, weight: weight, scales: scales, biases: scales),
                takes, "rows=\(rows)")
        }
    }

    /// Self-check kinds carry the route class, and a window off MLX's sorted
    /// route never runs the kernel, even with the check off or a verified kind.
    func testQwen4MoENAXCheckKeysCarryTheRoute() {
        XCTAssertEqual(Qwen4ExpNAXGateUp.key("k", rows: 1024, experts: 256), "k route=sorted")
        XCTAssertEqual(Qwen4ExpNAXGateUp.key("k", rows: 1023, experts: 256), "k route=gather")
        XCTAssertEqual(Qwen4ExpNAXGateUp.route(rows: 264, experts: 256), .gather)
        Qwen4ExpNAXGateUp.resetForTesting()
        defer { Qwen4ExpNAXGateUp.resetForTesting() }
        var ran = 0
        func call(rows: Int) -> Int32 {
            Qwen4ExpNAXGateUp.$checkOverride.withValue(.off) {
                Qwen4ExpNAXGateUp.checked(
                    "k", rows: rows, experts: 256,
                    kernel: {
                        ran += 1
                        return MLXArray(Int32(1))
                    }, stock: { MLXArray(Int32(2)) })
            }.item(Int32.self)
        }
        XCTAssertEqual(call(rows: 1024), 1)
        XCTAssertEqual(ran, 1)
        XCTAssertEqual(Qwen4ExpNAXGateUp.calls("k route=sorted"), 1)
        for rows in [1023, 264, 8] {
            XCTAssertEqual(call(rows: rows), 2, "rows=\(rows)")
        }
        XCTAssertEqual(ran, 1)
        XCTAssertEqual(Qwen4ExpNAXGateUp.calls("k route=gather"), 0)
    }

    /// The device self-test's case list (random routes plus TESTAUDIT's
    /// segment edges), and that a test process without the device opt-in never
    /// runs it.
    func testQwen4MoENAXSelfTestCasesAndGate() throws {
        XCTAssertEqual(Qwen4ExpNAXGateUp.selfTestCases.count, 12)
        XCTAssertEqual(
            Qwen4ExpNAXGateUp.selfTestSchedules.last, Qwen4ExpNAXGateUp.Options.production)
        for testCase in Qwen4ExpNAXGateUp.selfTestCases {
            if case .segments(let name, let segments) = testCase {
                let experts = segments.map(\.0)
                XCTAssertEqual(experts, experts.sorted(), "\(name): expert order")
                XCTAssertEqual(Set(experts).count, experts.count, "\(name): one run per expert")
                XCTAssertTrue(experts.allSatisfy { (0 ..< 256).contains($0) }, name)
                XCTAssertGreaterThanOrEqual(segments.reduce(0) { $0 + $1.1 }, 8, name)
                let padded = Qwen4ExpNAXGateUp.padded(segments)
                let paddedExperts = padded.map(\.0)
                XCTAssertEqual(paddedExperts, paddedExperts.sorted(), "\(name): padded order")
                XCTAssertEqual(Set(paddedExperts).count, paddedExperts.count, name)
                XCTAssertGreaterThanOrEqual(padded.reduce(0) { $0 + $1.1 }, 1024, name)
                for segment in segments {
                    XCTAssertTrue(padded.contains { $0 == segment }, "\(name): keeps \(segment)")
                }
            }
            if case .random(let name, let tokens, _) = testCase {
                XCTAssertGreaterThanOrEqual(tokens * 8, 1024, name)
            }
        }
        if ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_NAX_DEVICE_TESTS"] != "1" {
            let empty = MLXArray.zeros([1], dtype: .uint32)
            XCTAssertNil(
                Qwen4ExpNAXGateUp.runSelfTestOnce(
                    gateUp: (empty, empty, empty), down: (empty, empty, empty), hidden: 512))
        }
    }

    /// The device self-test on A3B banks: every comparison bit-identical.
    func testQwen4MoENAXSelfTestPasses() throws {
        try skipUnlessNAXDeviceTests()
        let block = try qwen4A3BMoE(seed: 191)
        let banks = try XCTUnwrap(Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP))
        let result = Qwen4ExpNAXGateUp.selfTest(
            gateUp: (banks.gateUp.weight, banks.gateUp.scales, banks.gateUp.biases),
            down: (banks.down.weight, banks.down.scales, banks.down.biases), hidden: 512)
        XCTAssertEqual(result.comparisons, 12 * 6 * 5)
        XCTAssertEqual(result.failures, 0)
    }

    /// The dispatch with every switch on returns the block's bytes: the
    /// kernels' own results (no self-check) and, with the first-call check,
    /// each kind verified once and never disabled. With the wide gate/up
    /// opt-in on, wide windows use the 128-row gate/up schedule while the
    /// down projection keeps the selected schedule.
    func testQwen4MoENAXDispatchKeepsTheBlocksBytes() throws {
        try skipUnlessNAXDeviceTests()
        try skipUnlessExactSharedGate()
        let block = try qwen4A3BMoE(seed: 181)
        let variants: [Qwen4ExpNAXGateUp.Options] = [
            .production,
            .init(down: true),
            .init(rowMap: true, swiGLU: true, down: true),
            .init(
                tileRows: 128, doubleBuffer: true, gridX: 32, rowMap: true, swiGLU: true, down: true
            ),
        ]
        Qwen4ExpNAXGateUp.resetForTesting()
        for wide in [false, true] {
            for tokens in [33, 127, 128, 300, 2048] {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(9_700 + tokens))) {
                    (MLXRandom.normal([1, tokens, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let reference = block(x)
                eval(reference)
                for options in variants {
                    let gateOptions = Qwen4ExpNAXGateUp.$wideGateUpOverride.withValue(wide) {
                        Qwen4ExpNAXGateUp.gateUpOptions(forPromptTokens: tokens, options)
                    }
                    let gateKind = Qwen4ExpNAXGateUp.key(
                        (options.swiGLU ? "gateup+swiglu " : "gateup ") + "\(gateOptions)",
                        rows: 1024, experts: 256)
                    let downKind = Qwen4ExpNAXGateUp.key(
                        "down \(options)", rows: 1024, experts: 256)
                    let before = (
                        Qwen4ExpNAXGateUp.calls(gateKind), Qwen4ExpNAXGateUp.calls(downKind)
                    )
                    for check in [Qwen4ExpNAXGateUp.Check.off, .first] {
                        let got = try XCTUnwrap(
                            Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
                                Qwen4ExpNAXGateUp.$wideGateUpOverride.withValue(wide) {
                                    Qwen4ExpNAXGateUp.$optionsOverride.withValue(options) {
                                        Qwen4ExpNAXGateUp.$checkOverride.withValue(check) {
                                            // The newer prefill GEMM otherwise takes priority over this NAX probe.
                                            Qwen4ExpPrefillMoENax.$gemmOverride.withValue(false) {
                                                Qwen4ExpSparseMoePrefill.apply(block, x)
                                            }
                                        }
                                    }
                                }
                            })
                        eval(got)
                        assertBitIdentical(
                            got, reference,
                            "T=\(tokens) \(options) wide=\(wide) check=\(check)")
                    }
                    if tokens * 8 >= Qwen4ExpNAXGateUp.sortedRouteRows(experts: 256) {
                        XCTAssertGreaterThan(Qwen4ExpNAXGateUp.calls(gateKind), before.0, gateKind)
                        XCTAssertGreaterThan(Qwen4ExpNAXGateUp.calls(downKind), before.1, downKind)
                    } else {
                        // Below MLX's sorted route the kernels never run.
                        XCTAssertEqual(
                            Qwen4ExpNAXGateUp.calls(gateKind), before.0,
                            "T=\(tokens) wide=\(wide) \(gateKind)")
                        XCTAssertEqual(
                            Qwen4ExpNAXGateUp.calls(downKind), before.1,
                            "T=\(tokens) wide=\(wide) \(downKind)")
                    }
                    XCTAssertFalse(Qwen4ExpNAXGateUp.isDisabled(gateKind), gateKind)
                    XCTAssertFalse(Qwen4ExpNAXGateUp.isDisabled(downKind), downKind)
                }
            }
        }
    }

    /// Two prompt windows with the routed experts read once
    /// (`Qwen4ExpSparseMoePrefill.applyPair`) return each window's own bytes, on
    /// the ordinary tiles and on the register kernel's; a last window too short
    /// for the sorted route alone is declined.
    func testQwen4MoEPrefillPairKeepsEachWindowsBytes() throws {
        try skipUnlessNAXDeviceTests()
        try skipUnlessExactSharedGate()
        let block = try qwen4A3BMoE(seed: 197)
        Qwen4ExpNAXGateUp.resetForTesting()
        XCTAssertEqual(Qwen4ExpMoEPrefillCombine.preCheck().failed, 0)
        func window(_ rows: Int, _ seed: UInt64, _ scale: Float) -> MLXArray {
            let x = withRandomState(MLXRandom.RandomState(seed: seed)) {
                // Half of the rows share a direction: a few crowded experts.
                let common = MLXRandom.normal([1, 1, 2048])
                let share = (MLXArray(0 ..< rows) .< rows / 2).asType(.float32)
                    .reshaped([1, rows, 1])
                return (MLXRandom.normal([1, rows, 2048]) * scale + common * share)
                    .asType(.bfloat16)
            }
            eval(x)
            return x
        }
        let first = window(2048, 9_801, 0.8)
        try Qwen4ExpSparseMoePrefill.$enabledOverride.withValue(true) {
            XCTAssertNil(Qwen4ExpSparseMoePrefill.applyPair(block, first, window(127, 9_802, 0.8)))
            for fast in [false, true] {
                Qwen4ExpPrefillMoERegFast.$prepareOverride.withValue(fast) {
                    Qwen4ExpPrefillMoENax.$wideRowsOverride.withValue(fast) {
                        for tokens in [512, 1024, 128] {
                            _ = Qwen4ExpPrefillMoENax.$preparing.withValue(true) {
                                Qwen4ExpSparseMoePrefill.apply(block, window(tokens, 9_803, 1))
                                    .map { eval($0) }
                            }
                        }
                        if fast {
                            XCTAssertTrue(Qwen4ExpPrefillMoERegFast.prepare(block: block))
                        }
                    }
                }
                try Qwen4ExpPrefillMoERegFast.$prepareOverride.withValue(fast) {
                    try Qwen4ExpPrefillMoENax.$wideRowsOverride.withValue(fast) {
                        XCTAssertEqual(Qwen4ExpPrefillMoERegFast.applies(tokens: 3000), fast)
                        for (index, rows) in [128, 129, 407, 768, 769, 1500, 2047, 2048]
                            .enumerated()
                        {
                            let second = window(rows, UInt64(9_810 + index), 0.4)
                            let pair = try XCTUnwrap(
                                Qwen4ExpSparseMoePrefill.applyPair(block, first, second), "\(rows)")
                            let alone = try [first, second].map {
                                try XCTUnwrap(Qwen4ExpSparseMoePrefill.apply(block, $0))
                            }
                            eval([pair.first, pair.second] + alone)
                            assertBitIdentical(pair.first, alone[0], "2048+\(rows) fast=\(fast)")
                            assertBitIdentical(pair.second, alone[1], "2048+\(rows) fast=\(fast)")
                        }
                    }
                }
            }
        }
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

    func testQwen4GDNStatesInPlaceSwitch() {
        let key = "DARKBLOOM_QWEN4_GDN_STATES_IN_PLACE"
        for value in [nil, "", "1", "on", "other"] {
            XCTAssertTrue(
                Qwen4ExpGDNFusedStep.statesInPlace(environment: value.map { [key: $0] } ?? [:]))
        }
        for value in ["0", " Off ", "false", "no"] {
            XCTAssertFalse(Qwen4ExpGDNFusedStep.statesInPlace(environment: [key: value]))
        }
        for vector in [false, true] {
            let source = Qwen4ExpGDNFusedStep.inPlaceRowsSource(vector: vector)
            for row in 0 ..< Qwen4ExpGDNFusedStep.maximumInPlaceStateRows {
                XCTAssertTrue(source.contains("row_strides = state_in\(row)_strides;"))
            }
        }
    }

    /// Two to four rows reading their FP32 states in place against the copies
    /// and against one concatenated state: the same output, conv stack and
    /// state stack bits. The states are what a cohort hands back (views of one
    /// `[rows, steps, ...]` stack), a transposed state, a state one element
    /// off a 16-byte boundary and one with every second key of a wider array.
    func testQwen4GDNStatesInPlaceKeepTheCopiedLaunchBits() throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNFusedStep is not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 131)
        let qScale = Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k
        for rows in 2 ... 5 {
            for steps in [1, 2, 3] {
                let seed = UInt64(5_100 + rows * 10 + steps)
                let (conv, input, stack, wide) = withRandomState(MLXRandom.RandomState(seed: seed))
                {
                    (
                        MLXRandom.normal([rows, 3, gdn.convDim]).asType(.bfloat16),
                        (MLXRandom.normal([rows, steps, 512]) * 0.5).asType(.bfloat16),
                        (MLXRandom.normal([rows, 2, 32, 128, 128]) * 0.1).asType(.float32),
                        (MLXRandom.normal([1, 32, 128, 257]) * 0.1).asType(.float32)
                    )
                }
                let views = (0 ..< rows).map { row in
                    stack[row ..< row + 1].reshaped(2, 32, 128, 128)[row % 2 ..< row % 2 + 1]
                }
                var mixed = views
                mixed[0] = views[0].swappedAxes(2, 3)
                mixed[1] = wide[0..., 0..., 0..., 1 ..< 129]
                if rows > 2 { mixed[2] = wide[0..., 0..., 0..., .stride(to: 256, by: 2)] }
                eval([conv, input] + views + mixed)
                let p = gdn.projectInputs(input, B: rows, S: steps)
                func run(_ states: [MLXArray], inPlace: Bool) throws -> [MLXArray] {
                    let out = try XCTUnwrap(
                        Qwen4ExpGDNFusedStep.$statesInPlaceOverride.withValue(inPlace) {
                            Qwen4ExpGDNFusedStep.apply(
                                qkv: p.qkv, z: p.z, a: p.a, b: p.b, convState: conv,
                                convWeight: gdn.conv1d.weight, ssmRows: states, aLog: gdn.aLog,
                                dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                                eps: gdn.norm.eps, keyHeads: 16, valueHeads: 32)
                        })
                    return [out.normed, out.convStack, out.stateStack]
                }
                for (name, states) in [("views", views), ("mixed", mixed)] {
                    let joined = try XCTUnwrap(
                        Qwen4ExpGDNFusedStep.apply(
                            qkv: p.qkv, z: p.z, a: p.a, b: p.b, convState: conv,
                            convWeight: gdn.conv1d.weight, ssm: concatenated(states, axis: 0),
                            aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                            normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                            valueHeads: 32))
                    let want = [joined.normed, joined.convStack, joined.stateStack]
                    for vector in [false, true] {
                        try Qwen4ExpGDNVecState.$scope.withValue(vector) {
                            let own = try run(states, inPlace: true)
                            let copied = try run(states, inPlace: false)
                            eval(own + copied + want)
                            for (index, part) in ["output", "conv stack", "state stack"]
                                .enumerated()
                            {
                                let label =
                                    "\(part) rows=\(rows) S=\(steps) \(name) vector=\(vector)"
                                assertBitIdentical(own[index], want[index], label)
                                assertBitIdentical(copied[index], want[index], label + " copied")
                            }
                        }
                    }
                }
            }
        }
    }

    /// The fused GDN window step with its FP32 state rows moved as float4s
    /// (`Qwen4ExpGDNVecState`) against today's kernel: the same output, conv
    /// stack and state stack bits, for one row at windows of 1, 2 and 3
    /// positions with a contiguous state, a state at an offset inside a
    /// stack (as a verify window's committed state is handed back), a
    /// transposed state (the strided fallback) and a state one element off a
    /// 16-byte boundary (the alignment fallback); and for 2, 5 and 8 rows
    /// with their own states (the `_rows` kernel). Then a chained recurrent
    /// call with the scope on equals it with the scope off.
    func testQwen4GDNVecStateKeepsTheWindowStepBits() throws {
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNFusedStep is not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 113)
        XCTAssertEqual(Qwen4ExpGDNVecState.environmentKey, "DARKBLOOM_QWEN4_GDN_VEC_STATE")
        XCTAssertTrue(Qwen4ExpGDNVecState.applies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertFalse(Qwen4ExpGDNVecState.applies(modelType: "qwen4_exp", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpGDNVecState.applies(
                modelType: "qwen4_exp", environment: [Qwen4ExpGDNVecState.environmentKey: "on"]))
        XCTAssertFalse(
            Qwen4ExpGDNVecState.applies(
                modelType: "qwen4_moe", environment: [Qwen4ExpGDNVecState.environmentKey: "0"]))
        XCTAssertFalse(Qwen4ExpGDNVecState.scope, "off outside a Qwen4 decoder layer")
        let qScale = Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k
        let stateShape = [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]
        let stateSize = stateShape.reduce(1, *)
        for steps in [1, 2, 3] {
            let seed = UInt64(4_100 + steps)
            let (conv, stack, flat, input) = withRandomState(MLXRandom.RandomState(seed: seed)) {
                (
                    MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim]).asType(.bfloat16),
                    (MLXRandom.normal([3] + Array(stateShape.dropFirst())) * 0.1).asType(.float32),
                    (MLXRandom.normal([stateSize + 1]) * 0.1).asType(.float32),
                    (MLXRandom.normal([1, steps, 512]) * 0.5).asType(.bfloat16)
                )
            }
            eval(conv, stack, flat, input)
            let states: [(String, MLXArray)] = [
                ("contiguous", contiguous(stack[0 ..< 1])),
                ("stack offset", stack[2 ..< 3]),
                ("transposed", stack[1 ..< 2].swappedAxes(2, 3)),
                ("misaligned", flat[1 ..< stateSize + 1].reshaped(stateShape)),
            ]
            let p = gdn.projectInputs(input, B: 1, S: steps)
            for (label, ssm) in states {
                func run(_ vec: Bool) throws -> Qwen4ExpGDNFusedStep.Output {
                    try XCTUnwrap(
                        Qwen4ExpGDNVecState.$scope.withValue(vec) {
                            Qwen4ExpGDNFusedStep.apply(
                                qkv: p.qkv, z: p.z, a: p.a, b: p.b, convState: conv,
                                convWeight: gdn.conv1d.weight, ssm: ssm, aLog: gdn.aLog,
                                dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                                eps: gdn.norm.eps, keyHeads: 16, valueHeads: 32)
                        }, "window step not eligible \(label) S=\(steps)")
                }
                let today = try run(false)
                let vec = try run(true)
                eval(
                    today.normed, today.convStack, today.stateStack, vec.normed, vec.convStack,
                    vec.stateStack)
                let tag = "\(label) S=\(steps)"
                assertBitIdentical(vec.normed, today.normed, "output \(tag)")
                assertBitIdentical(vec.convStack, today.convStack, "conv stack \(tag)")
                assertBitIdentical(vec.stateStack, today.stateStack, "state stack \(tag)")
            }
        }
        for rows in [2, 5, 8] {
            for steps in [1, 3] {
                let seed = UInt64(4_200 + rows * 10 + steps)
                let (convRows, ssmRows) = withRandomState(MLXRandom.RandomState(seed: seed)) {
                    (0 ..< rows).map { row -> (MLXArray, MLXArray) in
                        let stack =
                            (MLXRandom.normal([3] + Array(stateShape.dropFirst())) * 0.1)
                            .asType(.float32)
                        return (
                            MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                                .asType(.bfloat16),
                            stack[(row % 3) ..< (row % 3) + 1]
                        )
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
                func run(_ vec: Bool) throws -> Qwen4ExpGDNFusedStep.Output {
                    try XCTUnwrap(
                        Qwen4ExpGDNVecState.$scope.withValue(vec) {
                            Qwen4ExpGDNFusedStep.$rowStatesOverride.withValue(true) {
                                Qwen4ExpGDNFusedStep.apply(
                                    qkv: p.qkv, z: p.z, a: p.a, b: p.b,
                                    convState: concatenated(convRows, axis: 0),
                                    convWeight: gdn.conv1d.weight, ssmRows: ssmRows,
                                    aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                                    normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                                    valueHeads: 32)
                            }
                        }, "row-state step not eligible rows=\(rows) S=\(steps)")
                }
                let today = try run(false)
                let vec = try run(true)
                eval(
                    today.normed, today.convStack, today.stateStack, vec.normed, vec.convStack,
                    vec.stateStack)
                let tag = "rows=\(rows) S=\(steps)"
                assertBitIdentical(vec.normed, today.normed, "rows output \(tag)")
                assertBitIdentical(vec.convStack, today.convStack, "rows conv stack \(tag)")
                assertBitIdentical(vec.stateStack, today.stateStack, "rows state stack \(tag)")
            }
        }
        // Chained one-token steps through the recurrent call (each step's
        // state is the previous step's stacked output).
        var onStates: [CBv2RecurrentLayerState?] = withRandomState(
            MLXRandom.RandomState(seed: 4_300)
        ) {
            [
                CBv2RecurrentLayerState(
                    conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                        .asType(.bfloat16),
                    ssm: (MLXRandom.normal(stateShape) * 0.1).asType(.float32))
            ]
        }
        var offStates = onStates
        for step in 0 ..< 4 {
            let input = withRandomState(MLXRandom.RandomState(seed: UInt64(4_310 + step))) {
                (MLXRandom.normal([1, 1, 512]) * 0.5).asType(.bfloat16)
            }
            eval(input)
            let on = Qwen4ExpGDNVecState.$scope.withValue(true) {
                gdn.cbv2Recurrent(input, states: onStates)
            }
            let off = gdn.cbv2Recurrent(input, states: offStates)
            eval(on.output, off.output, on.states[0].ssm!, off.states[0].ssm!)
            assertBitIdentical(on.output, off.output, "chained output step \(step)")
            assertBitIdentical(on.states[0].ssm!, off.states[0].ssm!, "chained ssm step \(step)")
            assertBitIdentical(on.states[0].conv!, off.states[0].conv!, "chained conv step \(step)")
            onStates = on.states
            offStates = off.states
        }
    }

    /// Exact multirow decode rows take the two-launch MoE block (router
    /// folded into the front, tail) up to eight rows: every row equals its
    /// own one-row block, at five and eight rows; one-request windows keep
    /// their seven-row bound. Inside the multirow sort scope, as
    /// `Qwen4ExpDecoderLayer.routedMLP` runs it. Both routing routes: the
    /// default fold and the separate routing launch
    /// (`DARKBLOOM_QWEN4_MULTIROW_MOE_ROUTER_LAUNCH=1`).
    func testQwen4MultirowMoEFoldsKeepEachRowsOneRowBytes() throws {
        let block = try qwen4A3BMoE(seed: 101)
        for launch in [false, true] {
            SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
                Qwen4ExpMoEDecodeFolds.$routerLaunchOverride.withValue(launch) {
                    multirowMoEFoldsKeepEachRowsOneRowBytes(block, routerLaunch: launch)
                }
            }
        }
    }

    /// The router fold is the multirow default; only `1`, `true`, `on`, `yes`
    /// restore the separate routing launch (from four token rows), and `0`
    /// keeps meaning the fold.
    func testQwen4MultirowRouterFoldIsTheDefault() {
        for raw in [nil, "", "0", "false", "off", "no", " OFF ", "2", "launch"] as [String?] {
            XCTAssertFalse(
                Qwen4ExpMoEDecodeFolds.routerLaunchRequested(raw), "\(String(describing: raw))")
        }
        for raw in ["1", "true", "on", "yes", " On ", "TRUE"] {
            XCTAssertTrue(Qwen4ExpMoEDecodeFolds.routerLaunchRequested(raw), raw)
        }
        let key = "DARKBLOOM_QWEN4_MULTIROW_MOE_ROUTER_LAUNCH"
        if ProcessInfo.processInfo.environment[key] == nil {
            XCTAssertFalse(Qwen4ExpMoEDecodeFolds.multirowRouterLaunch)
            for tokenRows in 1 ... Qwen4ExpMoEDecodeFolds.multirowRows {
                XCTAssertFalse(
                    Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: true, tokenRows: tokenRows),
                    "tokenRows \(tokenRows)")
            }
        }
        Qwen4ExpMoEDecodeFolds.$routerLaunchOverride.withValue(true) {
            XCTAssertFalse(Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: true, tokenRows: 3))
            XCTAssertTrue(
                Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(
                    multirow: true, tokenRows: Qwen4ExpMoEDecodeFolds.routerLaunchRows))
            XCTAssertFalse(Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: false, tokenRows: 5))
        }
    }

    private func multirowMoEFoldsKeepEachRowsOneRowBytes(
        _ block: Qwen35SparseMoeBlock, routerLaunch: Bool
    ) {
        // With the routing launch, from four token rows the router runs as its
        // own launch and the front takes the selected ids; by default the
        // router stays folded at every row count (the rows below compare the
        // route in force).
        XCTAssertEqual(
            Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: true, tokenRows: 5), routerLaunch)
        XCTAssertFalse(Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: true, tokenRows: 3))
        XCTAssertFalse(Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: false, tokenRows: 5))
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
            XCTAssertNotNil(
                folded,
                "multirow MoE fold not eligible at \(rows) rows (routerLaunch \(routerLaunch))")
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
                assertBitIdentical(
                    batched[row ..< row + 1], one,
                    "rows=\(rows) row \(row) routerLaunch \(routerLaunch)")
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
                    batched[row ..< row + 1], one,
                    "cohort \(rows)x\(columns) row \(row) routerLaunch \(routerLaunch)")
            }
        }
    }

    /// Multirow MoE launches with rows adjacent on the grid (rows on y, tiles
    /// on z) against the tiles-on-y order: the same bits, through the router
    /// fold (every row count by default) and the routing launch (five and
    /// eight rows with `routerLaunchOverride`), and cohort windows.
    func testQwen4MultirowMoERowsAdjacentKeepBytes() throws {
        let block = try qwen4A3BMoE(seed: 113)
        for launch in [false, true] {
            multirowMoERowsAdjacentKeepBytes(block, routerLaunch: launch)
        }
    }

    private func multirowMoERowsAdjacentKeepBytes(
        _ block: Qwen35SparseMoeBlock, routerLaunch: Bool
    ) {
        SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            Qwen4ExpMoEDecodeFolds.$routerLaunchOverride.withValue(routerLaunch) {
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
                    assertBitIdentical(
                        adjacent, tiled, "\(rows)x\(columns) routerLaunch \(routerLaunch)")
                }
            }
        }
    }

    /// One-request MoE windows (`[1, W, H]`, MTP verify, W = 2 ... 7) on the
    /// rows-adjacent grid (`windowRowsAdjacent`) against the tiles-on-y grid:
    /// the same bits, and every token row equal to its own one-token decode.
    /// Uncompiled, so both grids build their own launches.
    func testQwen4MoEWindowRowsAdjacentKeepEachTokensBytes() throws {
        XCTAssertEqual(
            Qwen4ExpMoEDecodeFolds.moeRowsAdjacent(multirow: false),
            Qwen4ExpMoEDecodeFolds.windowRowsAdjacent)
        Qwen4ExpMoEDecodeFolds.$windowRowsAdjacentOverride.withValue(false) {
            XCTAssertFalse(Qwen4ExpMoEDecodeFolds.moeRowsAdjacent(multirow: false))
        }
        Qwen4ExpMoEDecodeFolds.$windowRowsAdjacentOverride.withValue(true) {
            XCTAssertTrue(Qwen4ExpMoEDecodeFolds.moeRowsAdjacent(multirow: false))
            // Only the MoE front/tail grid reads the window switch: a window's
            // row limit, router launch and the QSA projection fold's grid stay
            // the one-request ones.
            XCTAssertFalse(Qwen4ExpMoEDecodeFolds.rowsAdjacent(multirow: false))
            XCTAssertEqual(
                Qwen4ExpMoEDecodeFolds.rowLimit(multirow: false), Qwen4ExpMoEDecodeFolds.maxRows)
            for tokenRows in 2 ... Qwen4ExpMoEDecodeFolds.maxRows {
                XCTAssertFalse(
                    Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(multirow: false, tokenRows: tokenRows))
            }
        }
        let block = try qwen4A3BMoE(seed: 127)
        Qwen4ExpCompiledMoE.$enabledOverride.withValue(false) {
            for width in 2 ... Qwen4ExpMoEDecodeFolds.maxRows {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(3_700 + width))) {
                    (MLXRandom.normal([1, width, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let logits = block.gate(x)
                XCTAssertNotNil(
                    Qwen4ExpMoEDecodeFolds.$windowRowsAdjacentOverride.withValue(true) {
                        Qwen4ExpMoEDecodeFolds.routedBlock(
                            x, routerLogits: logits, gate: block.sharedExpert.gateProj,
                            up: block.sharedExpert.upProj, sharedGate: block.sharedExpertGate,
                            sharedDown: block.sharedExpert.downProj, switchMLP: block.switchMLP,
                            outputShape: x.shape)
                    }, "window fold not eligible at W=\(width)")
                let adjacent = Qwen4ExpMoEDecodeFolds.$windowRowsAdjacentOverride.withValue(true) {
                    block(x)
                }
                let tiled = Qwen4ExpMoEDecodeFolds.$windowRowsAdjacentOverride.withValue(false) {
                    block(x)
                }
                eval(adjacent, tiled)
                assertBitIdentical(adjacent, tiled, "W=\(width) adjacent vs tiled")
                for token in 0 ..< width {
                    let one = block(x[0..., token ..< token + 1])
                    eval(one)
                    assertBitIdentical(
                        adjacent[0..., token ..< token + 1], one, "W=\(width) token \(token)")
                }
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
    /// Routed front groups that stop the folded top-8 at their own slot's
    /// rank give the same block output and the same ids and scores as all
    /// groups running eight ranks: one-request windows of 1...7 rows and
    /// multirow calls (rows adjacent).
    func testQwen4MoEFrontEarlyRanksKeepBytes() throws {
        try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            let block = try qwen4A3BMoE(seed: 149)
            for (rows, columns) in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 7), (2, 1), (5, 1), (3, 2)]
            {
                let x = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(4_300 + rows * 10 + columns))
                ) {
                    (MLXRandom.normal([rows, columns, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let early = Qwen4ExpAffineQMV.$frontEarlyRanksOverride.withValue(true) { block(x) }
                let full = Qwen4ExpAffineQMV.$frontEarlyRanksOverride.withValue(false) { block(x) }
                eval(early, full)
                assertBitIdentical(early, full, "early vs eight ranks \(rows)x\(columns)")
            }
            // The ids and scores the first slot writes are the fused router's.
            for steps in [1, 3] {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(4_400 + steps))) {
                    (MLXRandom.normal([1, steps, 2048]) * 0.8).asType(.bfloat16)
                }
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
                    Qwen4ExpAffineQMV.$frontEarlyRanksOverride.withValue(true) {
                        Qwen4ExpAffineQMV.tryMoEFrontRouted(
                            x: x, gate: packed, up: upPacked, gateLogit: logitPacked,
                            routedGateUp: banks.gateUp, routerLogits: logits.reshaped(steps, 256))
                    })
                let router = try XCTUnwrap(Qwen4ExpFusedRouter.apply(logits))
                eval(front.ids, front.scores, router.expertIDs, router.routeScores)
                XCTAssertEqual(
                    front.ids.asType(.int32).asArray(Int32.self),
                    router.expertIDs.reshaped(steps, 8).asType(.int32).asArray(Int32.self))
                assertBitIdentical(
                    front.scores, router.routeScores.reshaped(steps, 8), "scores S=\(steps)")
            }
        }
    }

    /// The parallel tail's combine one lane a row keeps the block's bytes:
    /// one-request windows of 1...7 rows and multirow calls.
    func testQwen4MoETailLaneCombineKeepsBytes() throws {
        try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
            let block = try qwen4A3BMoE(seed: 151)
            for (rows, columns) in [(1, 1), (1, 2), (1, 4), (1, 7), (2, 1), (5, 1), (3, 2)] {
                let x = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(4_500 + rows * 10 + columns))
                ) {
                    (MLXRandom.normal([rows, columns, 2048]) * 0.8).asType(.bfloat16)
                }
                eval(x)
                let lanes = Qwen4ExpAffineQMV.$tailLaneCombineOverride.withValue(true) { block(x) }
                let serial = Qwen4ExpAffineQMV.$tailLaneCombineOverride.withValue(false) {
                    block(x)
                }
                eval(lanes, serial)
                assertBitIdentical(lanes, serial, "lane vs serial combine \(rows)x\(columns)")
            }
        }
    }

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
        // Grouped tile (2...8 rows) on and off, with and without the
        // rows-adjacent grid (multirow rows; 12 and 16 rows are cohort
        // windows past the grouped tile): every path gives each row its
        // one-row fold's bits.
        for rows in [2, 5, 8, 12, 16] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(3_300 + rows))) {
                MLXRandom.normal([rows, 1, 2_048]).asType(.bfloat16)
            }
            eval(x)
            for grouped in [true, false] {
                for adjacent in [true, false] {
                    let batched = try XCTUnwrap(
                        Qwen4ExpAffineQMV.$multiGroupedOverride.withValue(grouped) {
                            Qwen4ExpQSAProjectionFold.project(x, quantized, rowsAdjacent: adjacent)
                        })
                    for row in 0 ..< rows {
                        let one = try XCTUnwrap(
                            Qwen4ExpQSAProjectionFold.project(x[row ..< row + 1], quantized))
                        for index in 0 ..< 4 {
                            eval(batched[index], one[index])
                            assertBitIdentical(
                                batched[index][row ..< row + 1], one[index],
                                "projection \(index) rows=\(rows) row \(row) grouped=\(grouped) "
                                    + "adjacent=\(adjacent)")
                        }
                    }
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

    // Exercise a real B1 kernel decline after ordinary verification. Also run
    // with DARKBLOOM_QWEN4_GDN_STACKED_VERIFY=0 in a fresh process.
    func testSingletonGDNDeclineKeepsPLEReplay() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()))
        let gdn = try qwen4A3BHeadGDN(seed: 181)
        let check = Qwen4ExpGDNDeferred.selfCheck(gdn)
        XCTAssertGreaterThan(check.checked, 0)
        XCTAssertEqual(check.failed, 0)
        XCTAssertTrue(Qwen4ExpGDNDeferred.verified)
        XCTAssertFalse(Qwen4ExpGDNMultirowDeferred.isEnabled)
        let config = KernelTests.Qwen4ExpPLEMmapTests.configuration()
        let checkpoint = try KernelTests.Qwen4ExpPLEMmapTests.write(config)
        try KernelTests.Qwen4ExpPLEMmapTests.bound(checkpoint.directory) {
            let ple = try KernelTests.Qwen4ExpPLEMmapTests.layer(config)
            defer { ple.releaseExternalResources() }
            let pleIndex = Qwen4ExpNGramGeometry.recurrentLayerIndex(0)
            let spec = CBv2RecurrentStateSpec(
                layers: [
                    CBv2RecurrentLayerStateSpec(
                        modelLayerIndex: 0, convShape: [1, 3, gdn.convDim], convDType: .bfloat16,
                        ssmShape: [1, gdn.numVHeads, 128, 128], ssmDType: .float32)
                ] + config.cbv2RecurrentStateSpec().layers)
            for width in 2 ... 4 {
                let hidden = MLXArray.ones([1, width, 512], dtype: .bfloat16)
                let pleHidden = MLXArray.ones(
                    [1, width, config.hcCount * config.hiddenSize], dtype: .bfloat16)
                let ids = MLXArray.ones([1, width], dtype: .int32)
                for keep in 1 ... width {
                    for pleFirst in [true, false] {
                        let state = try CBv2RecurrentRequestState(spec: spec)
                        let evaluation = try state.bind()
                        func runPLE() {
                            _ = ple.cbv2ForwardCaptured(
                                pleHidden, inputIds: ids, recurrentState: [evaluation],
                                addResidual: false)
                        }
                        if pleFirst { runPLE() }
                        Qwen4ExpGDNFusedStep.$verifyOverride.withValue(false) {
                            XCTAssertNil(
                                gdn.qwen4DeferredVerify(
                                    hidden, modelLayerIndex: 0, recurrentState: [evaluation]))
                            _ = gdn.cbv2ForwardCaptured(
                                hidden, modelLayerIndex: 0, recurrentState: [evaluation],
                                preferCapturedStacks: true)
                        }
                        if !pleFirst { runPLE() }
                        XCTAssertNotNil(evaluation.replayStageArrays(modelLayerIndex: 0))
                        XCTAssertNotNil(evaluation.replayStageArrays(modelLayerIndex: pleIndex))
                        _ = try evaluation.evaluate()
                        try evaluation.commit(keepPositions: keep)
                        XCTAssertNotNil(state.state(modelLayerIndex: 0)?.ssm)
                        XCTAssertNotNil(state.state(modelLayerIndex: pleIndex)?.conv)
                    }
                }
            }
        }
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
    /// rope's range, and window lengths up to the kernel's 512-row reach (the
    /// length is a runtime value: every length runs the one compiled kernel).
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
            (4, 1, [3, 900, 70_000, 12]), (3, 4, [1, 2, 3]), (1, 2, [100]), (1, 3, [2_046]),
            (1, 64, [7]), (1, 333, [4_000]), (1, 512, [1]), (2, 200, [9, 61_000]),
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
            let fusedQueries = try XCTUnwrap(fused.queries)
            let referenceQueries = try XCTUnwrap(reference.queries)
            eval(fusedQueries, referenceQueries, fused.rawKeys, reference.rawKeys)
            let label = "B=\(rows) T=\(columns) offsets=\(offsets)"
            assertBitIdentical(fusedQueries, referenceQueries, "queries " + label)
            assertBitIdentical(fused.rawKeys, reference.rawKeys, "raw keys " + label)
        }
    }

    func testQwen4PooledKeyKernelSwitch() {
        let key = "DARKBLOOM_QWEN4_QSA_POOLED_KEY_KERNEL"
        for value in [nil, "", "0", "off", "other"] {
            XCTAssertFalse(
                Qwen4ExpPooledKeyKernel.enabled(environment: value.map { [key: $0] } ?? [:]))
        }
        for value in ["1", " On ", "true", "yes"] {
            XCTAssertTrue(Qwen4ExpPooledKeyKernel.enabled(environment: [key: value]))
        }
    }

    /// The one-launch pooled index key against the mean, norm and rotation
    /// ops: one to four blocks at positions up to 262K, keys whose magnitudes
    /// spread over 24 powers of two (the order of the FP32 sum shows), and
    /// keys and positions read through offsets and strides. Then the pooled
    /// bank a decode window extends, and the shapes that keep the ops.
    func testQwen4PooledKeyKernelMatchesModuleOps() throws {
        var config = Qwen4ExpTextConfiguration()
        config.modelType = "qwen4_moe_text"
        config.hiddenSize = 2048
        config.attentionHeads = 16
        config.kvHeads = 2
        config.headDim = 256
        let attention = Qwen4ExpAttention(config)
        let normWeight = withRandomState(MLXRandom.RandomState(seed: 4_401)) {
            (MLXRandom.normal([128]) * 0.1).asType(.bfloat16)
        }
        attention.update(
            parameters: ModuleParameters.unflattened([
                ("indexer.k_layernorm.weight", normWeight)
            ]))
        eval(attention)
        let source = try XCTUnwrap(attention.pooledKeySource)
        let norm: (MLXArray) -> MLXArray = { attention.indexer.kLayerNorm($0) }
        let rope: (MLXArray, MLXArray) -> MLXArray = { states, positions in
            attention.mrope.apply(queries: states, keys: states, positionIds: positions).0
        }
        func pool(
            _ keys: MLXArray, _ positions: MLXArray, _ start: Int, _ stop: Int, fused: Bool
        ) -> MLXArray {
            Qwen4ExpPooledKeyKernel.$enabledOverride.withValue(fused) {
                Qwen4ExpGatheredQSA.poolCompletedIndexKeys(
                    indexKeys: keys, indexPositionIds: positions, compressRatio: 4,
                    indexKeyNorm: norm, applyIndexRope: rope, fused: source,
                    startBlock: start, stopBlock: stop)
            }
        }
        func applies(_ keys: MLXArray, _ positions: MLXArray, _ start: Int, _ stop: Int) -> Bool {
            Qwen4ExpPooledKeyKernel.$enabledOverride.withValue(true) {
                Qwen4ExpPooledKeyKernel.apply(
                    indexKeys: keys, positions: positions, source: source, compressRatio: 4,
                    startBlock: start, stopBlock: stop) != nil
            }
        }
        for (index, first) in [0, 2_044, 4_096, 131_068, 262_100].enumerated() {
            for dtype in [DType.bfloat16, .float16] {
                let (wide, spread) = withRandomState(
                    MLXRandom.RandomState(seed: UInt64(4_410 + index))
                ) {
                    (
                        MLXRandom.normal([1, 80, 256]),
                        pow(
                            MLXArray(Float(2)),
                            MLXRandom.uniform(low: Float(-12), high: Float(12), [1, 80, 256]))
                    )
                }
                let ramp = MLXArray((0 ..< 80).map { Int32(first + $0) }, [1, 80])
                let own = wide[0..., 0 ..< 40, 0 ..< 128].asType(dtype)
                let far = (wide * spread).asType(dtype)
                eval(own, far, ramp)
                let positions = ramp[0..., 0 ..< 40]
                for (name, keys) in [
                    ("own", contiguous(own)), ("spread", far[0..., 0 ..< 40, 0 ..< 128]),
                    ("offset", far[0..., 40 ..< 80, 128 ..< 256]),
                    ("strided", far[0..., .stride(to: 80, by: 2), .stride(to: 256, by: 2)]),
                ] {
                    for (start, stop) in [(0, 1), (3, 4), (9, 10), (4, 6), (5, 8), (6, 10)] {
                        XCTAssertTrue(applies(keys, positions, start, stop))
                        let got = pool(keys, positions, start, stop, fused: true)
                        let want = pool(keys, positions, start, stop, fused: false)
                        eval(got, want)
                        assertBitIdentical(
                            got, want, "\(name) \(dtype) first=\(first) blocks=\(start)..<\(stop)")
                    }
                }
            }
        }
        // A decode window's bank: a grown bank and one with room.
        let keys = withRandomState(MLXRandom.RandomState(seed: 4_450)) {
            MLXRandom.normal([1, 48, 128]).asType(.bfloat16)
        }
        let ramp = MLXArray((0 ..< 48).map { Int32(8_192 + $0) }, [1, 48])
        for blocks in [10, 11] {
            var banks: [MLXArray] = []
            for fused in [true, false] {
                let stored = pool(keys, ramp, 0, 10, fused: false)
                let bank =
                    blocks == 10
                    ? stored
                    : concatenated(
                        [stored, MLXArray.zeros([1, 6, 128], dtype: .bfloat16)], axis: 1)
                let extended = Qwen4ExpPooledKeyKernel.$enabledOverride.withValue(fused) {
                    Qwen4ExpPooledIndex.extend(
                        stored: bank, storedBlocks: blocks, indexKeys: keys,
                        indexPositionIds: ramp, compressRatio: 4, indexKeyNorm: norm,
                        applyIndexRope: rope, fusedKey: source)
                }
                XCTAssertEqual(extended.blocks, 12)
                banks.append(try XCTUnwrap(extended.keys)[0..., 0 ..< 12, 0...])
            }
            eval(banks)
            assertBitIdentical(banks[0], banks[1], "bank from \(blocks) blocks")
        }
        // The load check runs the kernel itself: another norm fails it, and so
        // does a source the kernel declines, which serves the ops.
        XCTAssertTrue(Qwen4ExpPooledKeyKernel.matchesOps(attention, source: source))
        let otherNorm = Qwen4ExpPooledKeyKernel.Source(
            weight: normWeight + MLXArray(0.5, dtype: .bfloat16), eps: source.eps,
            invFreq: source.invFreq, rotaryDim: source.rotaryDim)
        XCTAssertFalse(Qwen4ExpPooledKeyKernel.matchesOps(attention, source: otherNorm))
        let declined = Qwen4ExpPooledKeyKernel.Source(
            weight: source.weight, eps: source.eps, invFreq: source.invFreq[0 ..< 8],
            rotaryDim: source.rotaryDim)
        XCTAssertFalse(Qwen4ExpPooledKeyKernel.matchesOps(attention, source: declined))
        let planes = broadcast(ramp[.newAxis, 0..., 0...], to: [3, 1, 48])
        XCTAssertFalse(applies(keys, planes, 0, 1), "image positions keep the ops")
        XCTAssertFalse(applies(keys, ramp, 0, 5), "prompts keep the ops")
        XCTAssertFalse(applies(keys, ramp, 11, 13), "past the stored keys")
        XCTAssertFalse(applies(keys[0..., 0 ..< 4, 0...], ramp[0..., 0 ..< 4], 0, 1))
        XCTAssertFalse(applies(keys.asType(.float32), ramp, 0, 1))
    }

    /// The one-launch QSA q/k prework (q/k norms + MLX fast RoPE on the
    /// first 64 values, array offsets) against `qNorm`/`kNorm` and the
    /// attention's `rope`: decode rows across the offset range, verify
    /// windows, several rows with their own offsets, and window lengths up
    /// to the kernel's 113-row reach (the length is a runtime value: every
    /// length runs the one compiled kernel).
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
            (1, 2, [5]), (1, 3, [2_046]), (1, 64, [11]), (1, 113, [0]), (2, 50, [3, 400]),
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
