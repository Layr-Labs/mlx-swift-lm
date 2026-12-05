import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Per-call GPU cost of the Qwen4-35B-A3B verify-window kernels at widths
/// T = 1...7 (one request), at the real geometry with random weights: the
/// dense QMV (lm_head and GDN/QSA projections) in each grid order, the GDN
/// stacked recurrence, and the MoE block. Each figure is a chain of
/// dependent calls (each call's input depends on the previous output) minus
/// the same chain's glue alone, divided by the chain length; the best of
/// five trials. Opt in: DARKBLOOM_QWEN4_A3B_KERNEL_BENCH=1
/// (DARKBLOOM_QWEN4_A3B_KERNEL_BENCH_ITERATIONS, default 48). Prints
/// `[qwen4-a3b-kernel]` lines on stderr.
final class Qwen4A3BVerifyKernelBench: XCTestCase {
    typealias Support = Qwen4ExpKernelSupport

    private static var iterations: Int {
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_A3B_KERNEL_BENCH_ITERATIONS"]
            .flatMap(Int.init) ?? 48
    }

    private func skipUnlessEnabled() throws {
        guard ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_A3B_KERNEL_BENCH"] == "1" else {
            throw XCTSkip("set DARKBLOOM_QWEN4_A3B_KERNEL_BENCH=1")
        }
    }

    /// Best-of-five wall time (ms) of evaluating `iterations` chained steps.
    private func chain(_ seed: MLXArray, _ step: (MLXArray) -> MLXArray) -> Double {
        func once() -> Double {
            var x = seed
            for _ in 0 ..< Self.iterations { x = step(x) }
            let start = DispatchTime.now().uptimeNanoseconds
            eval(x)
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        }
        _ = once()
        return (0 ..< 5).map { _ in once() }.min()!
    }

    /// Milliseconds per call of `call`, chained through `x + call(x)[..., :1]`.
    private func perCall(_ seed: MLXArray, _ call: (MLXArray) -> MLXArray) -> Double {
        let full = chain(seed) { x in x + call(x)[.ellipsis, 0 ..< 1] }
        let glue = chain(seed) { x in x + x[.ellipsis, 0 ..< 1] }
        return (full - glue) / Double(Self.iterations)
    }

    private func report(_ label: String, _ values: [(Int, Double)]) {
        let base = values.first { $0.0 == 1 }?.1
        var line = "[qwen4-a3b-kernel] \(label)"
        for (tokens, ms) in values {
            line += String(format: " T%d=%.4f", tokens, ms)
        }
        if let base, let last = values.last, last.0 > 1 {
            line += String(format: " per_col=%.4f", (last.1 - base) / Double(last.0 - 1))
        }
        FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
    }

    func testDenseQMVByGridOrder() throws {
        try skipUnlessEnabled()
        let shapes: [(label: String, inputs: Int, outputs: Int, bits: Int, groupSize: Int)] = [
            ("lm_head", 2048, 248_320, 6, 64),
            ("gdn_in", 2048, 12_352, 8, 64),
            ("gdn_out", 4096, 2048, 8, 64),
            ("qsa_q", 2048, 8192, 8, 64),
            ("shared_up", 2048, 1024, 8, 128),
        ]
        for (index, shape) in shapes.enumerated() {
            let packed = Support.packed(
                [shape.outputs, shape.inputs], bits: shape.bits, groupSize: shape.groupSize,
                seed: UInt64(7000 + index))
            for (order, minor, grouped, multi) in [
                ("major", false, false, false), ("minor", true, false, false),
                ("grouped", true, true, false), ("multi", true, false, true),
            ] {
                var values: [(Int, Double)] = []
                for tokens in 1 ... 7 {
                    let x =
                        Support.input([1, tokens, shape.inputs], seed: UInt64(7100 + tokens))
                        * 0.01
                    values.append(
                        (
                            tokens,
                            perCall(x) { input in
                                Qwen4ExpAffineQMV.tryMatmul(
                                    x: input, weight: packed.weight, scales: packed.scales,
                                    biases: packed.biases, bits: shape.bits,
                                    groupSize: shape.groupSize, environment: [:],
                                    tokenMinor: minor, tokenGrouped: grouped, multiToken: multi)!
                            }
                        ))
                }
                report("qmv \(shape.label) \(order)", values)
            }
        }
    }

    func testGDNStackedRecurrence() throws {
        try skipUnlessEnabled()
        let (hk, hv, dk, dv) = (16, 32, 128, 128)
        var values: [(Int, Double)] = []
        for tokens in 1 ... 7 {
            let key = MLXRandom.key(UInt64(7200 + tokens))
            let keys = MLXRandom.split(key: key, into: 5)
            let q = (MLXRandom.normal([1, tokens, hk, dk], key: keys[0]) * 0.1).asType(.bfloat16)
            let k = (MLXRandom.normal([1, tokens, hk, dk], key: keys[1]) * 0.1).asType(.bfloat16)
            let v = MLXRandom.normal([1, tokens, hv, dv], key: keys[2]).asType(.bfloat16)
            let g = MLXRandom.uniform(low: 0.9, high: 1.0, [1, tokens, hv], key: keys[3])
            let beta = MLXRandom.uniform(low: 0.1, high: 0.9, [1, tokens, hv], key: keys[4])
            let state = MLXArray.zeros([1, hv, dv, dk], dtype: .float32)
            eval(q, k, v, g, beta, state)
            let full = chain(state) { s in
                gatedDeltaKernelStacked(q: q, k: k, v: v, g: g, beta: beta, state: s)!.state
            }
            values.append((tokens, full / Double(Self.iterations)))
        }
        report("gdn_stacked", values)
    }

    /// One hyper-connection mixer call (pending injection + norm + low-rank
    /// down/inject + up-mix), as each layer runs it twice, in each grid order.
    func testHyperConnectionMixer() throws {
        try skipUnlessEnabled()
        var config = Qwen4ExpTextConfiguration()
        config.hiddenSize = 2048
        config.hcCount = 4
        config.hcLowrank = 256
        let width = 4 * 2048
        func bank(_ rows: Int, _ inputs: Int, _ seed: UInt64) -> QuantizedLinear {
            let packed = Support.packed([rows, inputs], bits: 8, groupSize: 64, seed: seed)
            return QuantizedLinear(
                weight: packed.weight, scales: packed.scales, biases: packed.biases,
                groupSize: 64, bits: 8)
        }
        let mixer = Qwen4ExpGatedResidual(config)
        mixer.update(
            modules: ModuleChildren.unflattened([
                ("input_mix_weight_down", bank(256, width, 7500)),
                ("input_mix_weight_up", bank(width, 256, 7501)),
                ("block_inject_weight", bank(4, width, 7502)),
            ]))
        mixer.update(
            parameters: ModuleParameters.unflattened([
                (
                    "hc_norm.weight",
                    (MLXRandom.normal([width], key: MLXRandom.key(7503)) * 0.1).asType(.bfloat16)
                )
            ]))
        eval(mixer)
        for grouped in [false, true] {
            var values: [(Int, Double)] = []
            for tokens in 1 ... 7 {
                let hyper = Support.input([1, tokens, width], seed: UInt64(7510 + tokens)) * 0.1
                let branch = Support.input([1, tokens, 2048], seed: UInt64(7520 + tokens)) * 0.1
                let injection =
                    (sigmoid(Support.input([1, tokens, 4], seed: UInt64(7530 + tokens))) * 2)
                    .asType(.bfloat16)
                eval(hyper, branch, injection)
                let plan = try XCTUnwrap(mixer.fusedPlan(hyper))
                let inject = try XCTUnwrap(mixer.blockInjectWeight)
                let ms = chain(hyper) { h in
                    Qwen4ExpHCFused.apply(
                        plan, hyper: h, pending: (branch, injection), norm: mixer.hcNorm,
                        down: mixer.inputMixWeightDown, injection: inject,
                        tokenGrouped: grouped)!.0
                }
                values.append((tokens, ms / Double(Self.iterations)))
            }
            report("hc_mixer \(grouped ? "grouped" : "per-token")", values)
        }
    }

    func testMoEBlock() throws {
        try skipUnlessEnabled()
        let object: [String: Any] = [
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_value_heads": 32, "linear_num_key_heads": 16,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "vocab_size": 1024,
            "max_position_embeddings": 1_048_576, "full_attention_interval": 4,
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
            ],
            "hc_count": 4, "hc_lowrank": 256, "ple_layer_ids": [Int](), "ple_embed_dim": 2048,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "norm_topk_prob": true,
            "output_gate_type": "sigmoid", "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
            "mtp_num_hidden_layers": 1,
            "rope_parameters": [
                "type": "default", "mrope_section": [11, 11, 10], "mrope_interleaved": true,
                "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
            ] as [String: Any],
        ]
        let configuration = try JSONDecoder().decode(
            Qwen4ExpTextConfiguration.self, from: try JSONSerialization.data(withJSONObject: object)
        ).qwen35BridgeConfiguration()
        MLXRandom.seed(7300)
        let block = Qwen35SparseMoeBlock(
            configuration, fuseGateUp: true, weightedReductionProfile: .qwen4ProductionSwiGLU)
        block.update(
            parameters: ModuleParameters.unflattened(
                block.parameters().flattened().map { ($0.0, ($0.1 * 0.5).asType(.bfloat16)) }))
        quantize(model: block) { path, _ -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            if path == "gate" { return nil }
            if path.contains("switch_mlp") { return (64, 4, .affine) }
            if path.contains("shared_expert.") { return (128, 8, .affine) }
            return (64, 8, .affine)
        }
        eval(block)
        var values: [(Int, Double)] = []
        for tokens in 1 ... 7 {
            let x =
                (MLXRandom.normal([1, tokens, 2048], key: MLXRandom.key(UInt64(7400 + tokens)))
                * 0.1).asType(.bfloat16)
            eval(x)
            let full = chain(x) { input in input + block(input) * 0.001 }
            let glue = chain(x) { input in input + input * 0.001 }
            values.append((tokens, (full - glue) / Double(Self.iterations)))
        }
        report("moe_block", values)
    }
}
