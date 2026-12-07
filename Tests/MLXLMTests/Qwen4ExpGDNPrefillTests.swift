// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4's own Gated DeltaNet prompt-window chain (`Qwen4ExpGDNPrefill`) writes
// the bits of `Qwen35GatedDeltaNet.cbv2Recurrent`: output, conv state and
// recurrent state.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpGDNPrefillTests: XCTestCase {
    /// A Qwen4 (`qwen4L2`, sigmoid output gate) Gated DeltaNet with the A3B
    /// head layout scaled down: 4 value heads, 2 key heads of 128, 8-bit
    /// projections as in the checkpoint.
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

    private func bits(_ x: MLXArray) -> [UInt32] {
        x.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    /// Prompt windows of 17 (the first width past verification), 64, 300 and
    /// 2,048 rows, from carried states and from no state: the same output,
    /// conv state and recurrent state bits as the shared module's path.
    func testQwen4PrefillChainKeepsTheSharedPathsBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 41)
        for (steps, carried) in [(17, true), (64, true), (300, false), (2048, true)] {
            let (input, states) = withRandomState(MLXRandom.RandomState(seed: UInt64(700 + steps)))
            {
                let input = (MLXRandom.normal([1, steps, 256]) * 0.5).asType(.bfloat16)
                let state: CBv2RecurrentLayerState? =
                    carried
                    ? CBv2RecurrentLayerState(
                        conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                            .asType(.bfloat16),
                        ssm: (MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim])
                            * 0.1).asType(.float32)) : nil
                return (input, [state])
            }
            eval(input)
            if let state = states[0] { eval(state.conv!, state.ssm!) }
            XCTAssertTrue(Qwen4ExpGDNPrefill.applies(gdn, input), "S=\(steps)")
            let module = try XCTUnwrap(Qwen4ExpGDNPrefill.recurrent(gdn, input, states: states))
            let shared = Qwen4ExpGDNPrefill.$enabledOverride.withValue(false) {
                gdn.cbv2Recurrent(input, states: states)
            }
            eval(module.output, shared.output, module.states[0].conv!, module.states[0].ssm!)
            XCTAssertEqual(bits(module.output), bits(shared.output), "output S=\(steps)")
            XCTAssertEqual(
                bits(module.states[0].conv!), bits(shared.states[0].conv!), "conv S=\(steps)")
            XCTAssertEqual(
                bits(module.states[0].ssm!), bits(shared.states[0].ssm!), "ssm S=\(steps)")
        }
    }

    /// A prompt window drops the batched states a multirow step left, as the
    /// shared prompt path does (they would otherwise stay resident).
    func testQwen4PrefillChainDropsTheMultirowBatch() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 45)
        let rows = (MLXRandom.normal([2, 1, 256], key: MLXRandom.key(46)) * 0.5)
            .asType(.bfloat16)
        let step = Qwen4GDNRowBatch.$enabledOverride.withValue(true) {
            gdn.cbv2Recurrent(rows, states: [nil, nil])
        }
        eval(step.output)
        XCTAssertTrue(gdn.qwen4HoldsRowBatch, "the multirow step records its batch")
        let input = (MLXRandom.normal([1, 64, 256], key: MLXRandom.key(47)) * 0.5)
            .asType(.bfloat16)
        let prefill = try XCTUnwrap(Qwen4ExpGDNPrefill.recurrent(gdn, input, states: [nil]))
        eval(prefill.output)
        XCTAssertFalse(gdn.qwen4HoldsRowBatch, "the prompt window drops it")
    }

    /// The one-launch prework (conv over [state; window], SiLU, q/k L2 and
    /// the q scale) writes the composed ops' q, k and v bits at the A3B head
    /// layout (16 key heads, 32 value heads of 128), for windows of 17, 300
    /// and 2,048 rows read through a strided view (the fused input
    /// projection's slice), and the module keeps its bits with it on and off.
    func testPreworkKeepsTheComposedOpsBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let (hk, hv, d) = (16, 32, 128)
        let channels = 2 * hk * d + hv * d
        let weight = (MLXRandom.normal([channels, 4, 1], key: MLXRandom.key(951)) * 0.5)
            .asType(.bfloat16)
        for steps in [17, 300, 2048] {
            let keys = MLXRandom.split(key: MLXRandom.key(UInt64(960 + steps)), into: 2)
            // A wider projection output, sliced like `projectInputs`' fused one.
            let fused = (MLXRandom.normal([1, steps, channels + 4160], key: keys[0]))
                .asType(.bfloat16)
            let qkv = fused[0..., 0..., 0 ..< channels]
            let state = (MLXRandom.normal([1, 3, channels], key: keys[1])).asType(.bfloat16)
            eval(fused, state, weight)
            let prework = try XCTUnwrap(
                Qwen4ExpGDNPrefillPrework.apply(
                    convState: state, qkv: qkv, weight: weight, bias: nil,
                    keyHeads: hk, valueHeads: hv, keyDim: d, valueDim: d))
            // The composed ops of the module's fallback path.
            let convInput = concatenated([state, qkv], axis: 1)
            let conv = conv1d(convInput, weight, groups: channels)
            let convOut = Qwen4ExpFusions.silu(conv)
            let split = MLX.split(convOut, indices: [hk * d, 2 * hk * d], axis: -1)
            let scale = MLXArray(pow(Float(d), -0.5)).asType(.bfloat16)
            let (q, k) = Qwen4ExpFusions.l2QK(
                q: split[0].reshaped(1, steps, hk, d), k: split[1].reshaped(1, steps, hk, d),
                scale: scale)
            let v = split[2].reshaped(1, steps, hv, d)
            eval(prework.q, prework.k, prework.v, q, k, v)
            XCTAssertEqual(bits(prework.q), bits(q), "q S=\(steps)")
            XCTAssertEqual(bits(prework.k), bits(k), "k S=\(steps)")
            XCTAssertEqual(bits(prework.v), bits(v), "v S=\(steps)")
        }
        XCTAssertTrue(Qwen4ExpGDNPrefillPrework.isEnabled)
        Qwen4ExpGDNPrefillPrework.$enabledOverride.withValue(false) {
            XCTAssertNil(
                Qwen4ExpGDNPrefillPrework.apply(
                    convState: MLXArray.zeros([1, 3, channels], dtype: .bfloat16),
                    qkv: MLXArray.zeros([1, 17, channels], dtype: .bfloat16), weight: weight,
                    bias: nil, keyHeads: hk, valueHeads: hv, keyDim: d, valueDim: d))
        }
    }

    /// Conv-state continuity: a prompt split into chunks of 40, 29 and 17
    /// rows (each starting from the previous chunk's conv and recurrent
    /// states, including the prework's three-row conv state copy), then six
    /// decode steps on the shared module, give the same outputs and states
    /// with the one-launch prework as with the composed ops.
    func testPreworkConvStateCarriesAcrossChunksAndIntoDecode() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 47)
        let widths = [40, 29, 17, 1, 1, 1, 1, 1, 1]
        let inputs = widths.enumerated().map { index, width in
            (MLXRandom.normal([1, width, 256], key: MLXRandom.key(UInt64(970 + index))) * 0.5)
                .asType(.bfloat16)
        }
        eval(inputs)
        func run(prework: Bool) throws -> [MLXArray] {
            try Qwen4ExpGDNPrefillPrework.$enabledOverride.withValue(prework) {
                var state: CBv2RecurrentLayerState? = nil
                var outputs: [MLXArray] = []
                for input in inputs {
                    let result: (output: MLXArray, states: [CBv2RecurrentLayerState])
                    if input.dim(1) > 16 {
                        result = try XCTUnwrap(
                            Qwen4ExpGDNPrefill.recurrent(gdn, input, states: [state]))
                    } else {
                        result = gdn.cbv2Recurrent(input, states: [state])
                    }
                    eval(result.output, result.states[0].conv!, result.states[0].ssm!)
                    state = result.states[0]
                    outputs += [result.output, result.states[0].conv!, result.states[0].ssm!]
                }
                return outputs
            }
        }
        let fused = try run(prework: true)
        let composed = try run(prework: false)
        XCTAssertEqual(fused.count, composed.count)
        for (index, (a, b)) in zip(fused, composed).enumerated() {
            XCTAssertEqual(bits(a), bits(b), "call \(index / 3) part \(index % 3)")
        }
    }

    /// Tied states (`Qwen4ExpGDNPrefill.stateTieEnvFlag`): prompt windows of
    /// 40, 29 and 2,048 rows, each from the previous window's states, then six
    /// decode steps on the shared module, give the same output, conv state and
    /// recurrent state bits as untied, each window's output evaluated alone
    /// first (as a QSA layer boundary does). Evaluating a 2,048-row window's
    /// output alone leaves its input projection held untied, by the staged conv
    /// state, until the states are evaluated; tied, it does not.
    func testTiedStatesKeepTheBitsAndReleaseTheProjection() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let flag = Qwen4ExpGDNPrefill.stateTieEnvFlag
        XCTAssertTrue(Qwen4ExpGDNPrefill.stateTieApplies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpGDNPrefill.stateTieApplies(modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpGDNPrefill.stateTieApplies(modelType: "qwen4_exp", environment: [flag: "1"]))
        XCTAssertFalse(
            Qwen4ExpGDNPrefill.stateTieApplies(modelType: "qwen4_moe", environment: [flag: "0"]))
        let gdn = try qwen4GDN(seed: 49)
        let widths = [40, 29, 2048, 1, 1, 1, 1, 1, 1]
        let inputs = widths.enumerated().map { index, width in
            (MLXRandom.normal([1, width, 256], key: MLXRandom.key(UInt64(990 + index))) * 0.5)
                .asType(.bfloat16)
        }
        eval(inputs)
        func run(tie: Bool) throws -> [MLXArray] {
            var state: CBv2RecurrentLayerState? = nil
            var outputs: [MLXArray] = []
            for input in inputs {
                let result: (output: MLXArray, states: [CBv2RecurrentLayerState])
                if input.dim(1) > 16 {
                    result = try XCTUnwrap(
                        Qwen4ExpGDNPrefill.recurrent(gdn, input, states: [state], tieStates: tie))
                } else {
                    result = gdn.cbv2Recurrent(input, states: [state])
                }
                eval(result.output)
                eval(result.states[0].conv!, result.states[0].ssm!)
                state = result.states[0]
                outputs += [result.output, result.states[0].conv!, result.states[0].ssm!]
            }
            return outputs
        }
        let tied = try run(tie: true)
        let untied = try run(tie: false)
        XCTAssertEqual(tied.count, untied.count)
        for (index, (a, b)) in zip(tied, untied).enumerated() {
            XCTAssertEqual(bits(a), bits(b), "call \(index / 3) part \(index % 3)")
        }
        func held(tie: Bool) throws -> Int {
            Stream.gpu.synchronize()
            let base = Memory.activeMemory
            let result = try XCTUnwrap(
                Qwen4ExpGDNPrefill.recurrent(gdn, inputs[2], states: [nil], tieStates: tie))
            eval(result.output)
            Stream.gpu.synchronize()
            let held = Memory.activeMemory - base
            eval(result.states[0].conv!, result.states[0].ssm!)
            return held
        }
        let heldUntied = try held(tie: false)
        let heldTied = try held(tie: true)
        let qkvBytes = 2048 * gdn.convDim * 2
        print(
            "Qwen4 GDN prompt window of 2,048 rows, held after its output alone (qkv "
                + "\(qkvBytes) B): untied \(heldUntied) B, tied \(heldTied) B")
        XCTAssertLessThan(heldTied, heldUntied - qkvBytes / 2, "tied, qkv is not kept")
    }

    /// A PLE layer's tied state (`Qwen4ExpPLELayer.cbv2Forward(tieState:)`):
    /// prompt windows then decode steps give the same outputs and committed
    /// conv and history states as untied, with a conv state of 6 rows (the
    /// window's own last rows) and of 24 rows (a 17-row window falls back to
    /// the concatenation).
    func testTiedPLEStateKeepsTheBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        for kernel in [3, 9] {
            var c = Qwen4ExpTextConfiguration()
            c.hiddenSize = 16
            c.hcCount = 2
            c.hiddenLayers = 1
            c.layerTypes = ["qwen_sparse_attention"]
            c.pleLayerIds = [1]
            c.pleEmbedDim = 8
            c.ngramSize = 3
            c.headsPerNgram = 2
            c.ngramVocabSizeBase = 17
            c.makeNgramVocabSizeDivisibleBy = 8
            c.splitNgramParts = 1
            c.vocabularySize = 64
            c.eosTokenId = [0]
            c.pleConvKernelSize = kernel
            MLXRandom.seed(8311)
            let layer = Qwen4ExpPLELayer(c, layerIndex: 0, pleIndex: 0, mmap: false)
            layer.update(
                parameters: ModuleParameters.unflattened(
                    layer.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(layer)
            XCTAssertEqual(layer.shortConvStateLen, (kernel - 1) * 3)
            let pleIndex = Qwen4ExpNGramGeometry.recurrentLayerIndex(0)
            let widths = [40, 17, 29, 1, 1, 1]
            let inputs = widths.enumerated().map { index, width in
                MLXRandom.normal([1, width, 32], key: MLXRandom.key(UInt64(9100 + index)))
                    .asType(.bfloat16)
            }
            var position = 0
            let tokens = widths.map { width -> MLXArray in
                defer { position += width }
                return MLXArray((0 ..< width).map { Int32((position + $0) * 7 % 61) }, [1, width])
            }
            eval(inputs)
            func run(tie: Bool) throws -> [MLXArray] {
                let request = try CBv2RecurrentRequestState(spec: c.cbv2RecurrentStateSpec())
                var outputs: [MLXArray] = []
                for (input, ids) in zip(inputs, tokens) {
                    let transaction = try request.bind()
                    let output = layer.cbv2Forward(
                        input, inputIds: ids, recurrentState: [transaction], tieState: tie)
                    eval(output)
                    eval(try transaction.evaluate())
                    try transaction.commit()
                    let state = try XCTUnwrap(request.confirmedStateSnapshot()?[pleIndex])
                    outputs += [output, try XCTUnwrap(state.conv), try XCTUnwrap(state.ssm)]
                }
                return outputs
            }
            let tied = try run(tie: true)
            let untied = try run(tie: false)
            XCTAssertEqual(tied.count, untied.count)
            for (index, (a, b)) in zip(tied, untied).enumerated() {
                XCTAssertEqual(a.shape, b.shape, "kernel \(kernel) call \(index / 3)")
                XCTAssertEqual(a.dtype, b.dtype, "kernel \(kernel) call \(index / 3)")
                XCTAssertEqual(
                    bits(a), bits(b), "kernel \(kernel) call \(index / 3) part \(index % 3)")
            }
        }
    }

    /// Verification widths and batched rows stay on the shared module.
    func testQwen4PrefillChainLeavesVerifyAndBatchedWindows() throws {
        let gdn = try qwen4GDN(seed: 43)
        XCTAssertFalse(Qwen4ExpGDNPrefill.applies(gdn, MLXArray.zeros([1, 16, 256])))
        XCTAssertFalse(Qwen4ExpGDNPrefill.applies(gdn, MLXArray.zeros([2, 64, 256])))
        XCTAssertTrue(Qwen4ExpGDNPrefill.applies(gdn, MLXArray.zeros([1, 17, 256])))
        Qwen4ExpGDNPrefill.$enabledOverride.withValue(false) {
            XCTAssertFalse(Qwen4ExpGDNPrefill.applies(gdn, MLXArray.zeros([1, 64, 256])))
        }
    }
}
