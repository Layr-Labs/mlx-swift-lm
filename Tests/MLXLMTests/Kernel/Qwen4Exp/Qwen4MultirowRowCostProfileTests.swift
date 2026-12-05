// Copyright © 2026 Eigen Labs.
//
// Pipelined launch costs of exact multirow decode at the 35B-A3B geometry
// (production packings), one row against several: the GDN layer and its
// parts, the QSA projection fold and the MoE block, each chained through
// distinct layers as the model chains them. Opt-in profile, no assertions:
// QWEN4_ROW_COST_PROFILE=1.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4MultirowRowCostProfileTests: XCTestCase {
    private var enabled: Bool {
        ProcessInfo.processInfo.environment["QWEN4_ROW_COST_PROFILE"] == "1"
    }

    private let rowCounts = [1, 2, 5, 8]
    private let warmup = 3
    private let timed = 12

    /// Median wall time (ms) of evaluating `build()`'s graph; the graph is
    /// built before the clock starts (only encoding and the GPU are timed).
    /// Command buffers commit by dispatch count, as Qwen4 decode steps do
    /// (`Qwen4ExpDecodeCommandBuffers`): MLX's 50 MB input bound would end a
    /// buffer at every launch that binds an expert bank.
    private func medianMillis(_ build: () -> [MLXArray]) -> Double {
        var samples: [Double] = []
        for iteration in 0 ..< (warmup + timed) {
            let outputs = build()
            let start = DispatchTime.now().uptimeNanoseconds
            GPU.withCommandBufferLimits(
                GPU.CommandBufferLimits(operations: 400, megabytes: 1 << 20)
            ) { eval(outputs) }
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            if iteration >= warmup { samples.append(elapsed) }
        }
        samples.sort()
        return samples[samples.count / 2]
    }

    private func report(_ label: String, layers: Int, _ costs: [Int: Double]) {
        let one = costs[1] ?? 0
        let cells = rowCounts.map { rows -> String in
            let perLayer = (costs[rows] ?? 0) * 1000 / Double(layers)
            let perExtraRow =
                rows > 1 ? ((costs[rows] ?? 0) - one) * 1000 / Double(layers) / Double(rows - 1) : 0
            return rows == 1
                ? String(format: "B1 %.1f us", perLayer)
                : String(format: "B%d %.1f us (+%.1f/row)", rows, perLayer, perExtraRow)
        }
        print("qwen4 row cost \(label) per layer: " + cells.joined(separator: " | "))
    }

    private func a3bGDN(seed: UInt64) throws -> Qwen35GatedDeltaNet {
        let json = """
            {
                "model_type": "qwen3_5_text", "hidden_size": 2048, "num_hidden_layers": 4,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "linear_num_value_heads": 32, "linear_num_key_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": 64, "full_attention_interval": 4,
                "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32
            }
            """
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let gdn = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let gdn = Qwen35GatedDeltaNet(config, qkNormalization: .qwen4L2, outputGate: .sigmoid)
            gdn.update(
                parameters: ModuleParameters.unflattened(
                    gdn.parameters().flattened().map { ($0.0, ($0.1 * 0.5).asType(.bfloat16)) }))
            return gdn
        }
        quantize(model: gdn, groupSize: 64, bits: 8)
        eval(gdn)
        return gdn
    }

    private func a3bMoE(seed: UInt64) throws -> Qwen35SparseMoeBlock {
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

    private func input(rows: Int, width: Int = 2048, seed: UInt64) -> MLXArray {
        let x = withRandomState(MLXRandom.RandomState(seed: seed)) {
            (MLXRandom.normal([rows, 1, width]) * 0.5).asType(.bfloat16)
        }
        eval(x)
        return x
    }

    func testQwen4MultirowGDNLaunchCosts() throws {
        try XCTSkipUnless(enabled, "QWEN4_ROW_COST_PROFILE=1 runs the profile")
        let layers = try (0 ..< 12).map { try a3bGDN(seed: UInt64(500 + $0)) }
        var full: [Int: Double] = [:]
        var projections: [Int: Double] = [:]
        var step: [Int: Double] = [:]
        for rows in rowCounts {
            let gdn0 = layers[0]
            var states: [[CBv2RecurrentLayerState?]] = withRandomState(
                MLXRandom.RandomState(seed: UInt64(600 + rows))
            ) {
                layers.map { _ in
                    (0 ..< rows).map { _ in
                        CBv2RecurrentLayerState(
                            conv: MLXRandom.normal([1, gdn0.convKernelSize - 1, gdn0.convDim])
                                .asType(.bfloat16),
                            ssm: (MLXRandom.normal([
                                1, gdn0.numVHeads, gdn0.headVDim, gdn0.headKDim,
                            ])
                                * 0.1).asType(.float32))
                    }
                }
            }
            for row in states { for s in row { eval(s!.conv!, s!.ssm!) } }
            let x0 = input(rows: rows, seed: UInt64(700 + rows))
            // The whole layer, each layer's states carried from step to step
            // (steady multirow decode reuses the batched states).
            full[rows] = medianMillis {
                var x = x0
                var outputs: [MLXArray] = []
                for (index, gdn) in layers.enumerated() {
                    let (y, next) = gdn.cbv2Recurrent(x, states: states[index])
                    states[index] = next
                    outputs.append(contentsOf: next.flatMap { [$0.conv!, $0.ssm!] })
                    x = y
                }
                return outputs + [x]
            }
            // The two projections alone: in_proj (q/k/v, z, b, a in one QMV)
            // then out_proj over z, chained through the layers.
            projections[rows] = medianMillis {
                var x = x0
                for gdn in layers {
                    let projected = gdn.projectInputs(x, B: rows, S: 1)
                    x = Qwen4ExpAffineQMM.apply(gdn.outProj, projected.z.reshaped(rows, 1, -1))
                }
                return [x]
            }
            // The fused step launch alone, chained through the states.
            let projected = layers.map { gdn -> (MLXArray, MLXArray, MLXArray, MLXArray) in
                let p = gdn.projectInputs(x0, B: rows, S: 1)
                eval(p.qkv, p.z, p.a, p.b)
                return (p.qkv, p.z, p.a, p.b)
            }
            let convs = states.map { concatenated($0.map { $0!.conv! }, axis: 0) }
            var ssm = concatenated(states[0].map { $0!.ssm! }, axis: 0)
            eval(convs + [ssm])
            step[rows] = medianMillis {
                var outputs: [MLXArray] = []
                for (index, gdn) in layers.enumerated() {
                    let (qkv, z, a, b) = projected[index]
                    guard
                        let fused = Qwen4ExpGDNFusedStep.apply(
                            qkv: qkv, z: z, a: a, b: b, convState: convs[index],
                            convWeight: gdn.conv1d.weight, ssm: ssm, aLog: gdn.aLog,
                            dtBias: gdn.dtBias,
                            qScale: Qwen35DecodeFusions.qkScales(headDim: 128, dtype: .bfloat16).k,
                            normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: 16,
                            valueHeads: 32)
                    else { return outputs }
                    ssm = fused.stateStack.reshaped(rows, 32, 128, 128)
                    outputs.append(fused.normed)
                }
                return outputs + [ssm]
            }
        }
        report("gdn.layer", layers: layers.count, full)
        report("gdn.in+out proj", layers: layers.count, projections)
        report("gdn.fused step", layers: layers.count, step)
    }

    /// The dense QMV kernels for several requests' rows at the GDN
    /// projections' packing (8-bit g64): token-grouped (the multirow
    /// default), rows adjacent on the grid, rows on z, and the multi-token
    /// kernel (each weight converted once for every row), chained through 12
    /// distinct matrices per shape. Also counts rows whose bits differ from
    /// the token-grouped kernel's.
    func testQwen4MultirowQMVKernelCosts() throws {
        try XCTSkipUnless(enabled, "QWEN4_ROW_COST_PROFILE=1 runs the profile")
        for (inputs, outputs) in [(2048, 12_352), (4096, 2048), (2048, 8192)] {
            let banks: [(MLXArray, MLXArray, MLXArray)] = (0 ..< 12).map { layer in
                let w = withRandomState(MLXRandom.RandomState(seed: UInt64(1_200 + layer))) {
                    (MLXRandom.normal([outputs, inputs]) * 0.05).asType(.bfloat16)
                }
                let (wq, scales, biases) = MLX.quantized(w, groupSize: 64, bits: 8)
                eval(wq, scales, biases!)
                return (wq, scales, biases!)
            }
            enum Variant: String, CaseIterable { case grouped, adjacent, rowsOnZ, multiToken }
            var mismatches = 0
            for variant in Variant.allCases {
                var costs: [Int: Double] = [:]
                for rows in rowCounts {
                    let x0 = input(rows: rows, width: inputs, seed: UInt64(1_300 + rows))
                    func run(_ x: MLXArray, _ bank: (MLXArray, MLXArray, MLXArray)) -> MLXArray? {
                        let (w, s, b) = bank
                        switch variant {
                        case .grouped:
                            return Qwen4ExpAffineQMV.tryMatmul(
                                x: x, weight: w, scales: s, biases: b, bits: 8, groupSize: 64,
                                environment: [:], multiToken: false, multirowGrouped: true)
                        case .adjacent:
                            return Qwen4ExpAffineQMV.tryMatmul(
                                x: x, weight: w, scales: s, biases: b, bits: 8, groupSize: 64,
                                environment: [:], multiToken: false, multirowGrouped: false)
                        case .rowsOnZ:
                            return Qwen4ExpAffineQMV.tryMatmul(
                                x: x, weight: w, scales: s, biases: b, bits: 8, groupSize: 64,
                                environment: ["DARKBLOOM_QWEN4_QMV_INTERLEAVE": "0"],
                                multiToken: false, multirowGrouped: false)
                        case .multiToken:
                            return Qwen4ExpAffineQMV.tryMatmul(
                                x: x.reshaped(1, rows, inputs), weight: w, scales: s, biases: b,
                                bits: 8, groupSize: 64, environment: [:], tokenGrouped: false,
                                multiToken: rows > 1)?.reshaped(rows, 1, outputs)
                        }
                    }
                    if variant == .multiToken, rows > 1,
                        let mine = run(x0, banks[0]),
                        let grouped = Qwen4ExpAffineQMV.tryMatmul(
                            x: x0, weight: banks[0].0, scales: banks[0].1, biases: banks[0].2,
                            bits: 8, groupSize: 64, environment: [:], multiToken: false,
                            multirowGrouped: true)
                    {
                        eval(mine, grouped)
                        if !arrayEqual(mine, grouped).item(Bool.self) { mismatches += 1 }
                    }
                    costs[rows] = medianMillis {
                        var x = x0
                        for bank in banks {
                            guard let y = run(x, bank) else { return [x] }
                            // Next input: the first K outputs, or the
                            // outputs twice when N = K / 2.
                            x =
                                outputs >= inputs
                                ? y[0..., 0..., 0 ..< inputs] : concatenated([y, y], axis: -1)
                        }
                        return [x]
                    }
                }
                report("qmv \(inputs)x\(outputs) \(variant.rawValue)", layers: banks.count, costs)
            }
            print(
                "qwen4 row cost qmv \(inputs)x\(outputs): multi-token rows differing from grouped: \(mismatches)"
            )
        }
    }

    /// MoE block launch layouts: the front's split (one quad a threadgroup,
    /// gate and up in its two SIMD groups) or two quads a threadgroup, and
    /// the tail's experts in parallel or one after another.
    func testQwen4MultirowMoELayoutCosts() throws {
        try XCTSkipUnless(enabled, "QWEN4_ROW_COST_PROFILE=1 runs the profile")
        let blocks = try (0 ..< 4).map { try a3bMoE(seed: UInt64(1_000 + $0)) }
        for (split, paired, parallel) in [
            (true, false, true), (true, true, true), (false, false, true), (true, false, false),
            (true, false, true),
        ] {
            var costs: [Int: Double] = [:]
            for rows in rowCounts {
                let x0 = input(rows: rows, seed: UInt64(1_100 + rows))
                costs[rows] = Qwen4ExpAffineQMV.$frontSplitOverride.withValue(split) {
                    Qwen4ExpAffineQMV.$frontPairedOverride.withValue(paired) {
                        Qwen4ExpAffineQMV.$tailParallelOverride.withValue(parallel) {
                            medianMillis {
                                var x = x0
                                for block in blocks { x = block(x) }
                                return [x]
                            }
                        }
                    }
                }
            }
            report(
                "moe.block split=\(split) paired=\(paired) tailParallel=\(parallel)",
                layers: blocks.count, costs)
        }
    }

    func testQwen4MultirowQSAProjectionAndMoELaunchCosts() throws {
        try XCTSkipUnless(enabled, "QWEN4_ROW_COST_PROFILE=1 runs the profile")
        // QSA q/k/v/indexer fold at its production packing, 12 layers.
        let folds: [[Linear]] = (0 ..< 12).map { layer in
            let linears: [Linear] = withRandomState(
                MLXRandom.RandomState(seed: UInt64(800 + layer))
            ) {
                [8_192, 512, 512, 640].map { Linear(2_048, $0, bias: false) }
            }
            for linear in linears {
                linear.update(
                    parameters: linear.parameters().mapValues { ($0 * 0.5).asType(.bfloat16) })
            }
            let quantized = linears.map { QuantizedLinear($0, groupSize: 64, bits: 8) as Linear }
            for projection in quantized { eval(projection) }
            return quantized
        }
        for adjacent in [false, true] {
            var costs: [Int: Double] = [:]
            for rows in rowCounts {
                let x0 = input(rows: rows, seed: UInt64(900 + rows))
                costs[rows] = medianMillis {
                    var x = x0
                    for fold in folds {
                        guard
                            let y = Qwen4ExpQSAProjectionFold.project(
                                x, fold, rowsAdjacent: adjacent)
                        else { return [x] }
                        x = y[0][0..., 0..., 0 ..< 2048]
                    }
                    return [x]
                }
            }
            report("qsa.proj fold adjacent=\(adjacent)", layers: folds.count, costs)
        }

        // MoE block (4-bit experts, 8-bit shared), 4 layers chained.
        let blocks = try (0 ..< 4).map { try a3bMoE(seed: UInt64(1_000 + $0)) }
        // Rows routed independently, and rows half of which repeat others
        // (shared experts): tiles on y, rows adjacent, rows adjacent with the
        // routed assignments in expert order.
        for repeated in [false, true] {
            for (adjacent, expertOrder) in [(false, false), (true, false), (true, true)] {
                var costs: [Int: Double] = [:]
                for rows in rowCounts {
                    var x0 = input(rows: rows, seed: UInt64(1_100 + rows))
                    if repeated, rows > 1 {
                        let half = (rows + 1) / 2
                        x0 = concatenated([x0[0 ..< half], x0[0 ..< (rows - half)]], axis: 0)
                        eval(x0)
                    }
                    costs[rows] = Qwen4ExpMoEDecodeFolds.$rowsAdjacentOverride.withValue(adjacent) {
                        Qwen4ExpAffineQMV.$expertOrderOverride.withValue(expertOrder) {
                            medianMillis {
                                var x = x0
                                for block in blocks { x = block(x) }
                                return [x]
                            }
                        }
                    }
                }
                report(
                    "moe.block repeated=\(repeated) adjacent=\(adjacent) expertOrder=\(expertOrder)",
                    layers: blocks.count, costs)
            }
        }
    }
}
