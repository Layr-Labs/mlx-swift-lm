// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4's one-launch Gated DeltaNet short prompt window
// (`Qwen4ExpGDNWindowPrefill`) writes the bits of
// `Qwen35GatedDeltaNet.cbv2Recurrent` for one-request windows of 2...16 rows:
// output, final conv state and final recurrent state. Opt-in, default off.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpGDNWindowPrefillTests: XCTestCase {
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

    private func makeInput(steps: Int, seed: UInt64) -> MLXArray {
        (MLXRandom.normal([1, steps, 256], key: MLXRandom.key(seed)) * 0.5)
            .asType(.bfloat16)
    }

    private func carriedState(
        _ gdn: Qwen35GatedDeltaNet, seed: UInt64
    ) -> CBv2RecurrentLayerState {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            CBv2RecurrentLayerState(
                conv: MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim])
                    .asType(.bfloat16),
                ssm: (MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.1)
                    .asType(.float32))
        }
    }

    /// The switch is default off and accepts only the exact value `1`.
    func testSwitchDefaultsOffAndAcceptsOnlyExactOne() {
        let flag = Qwen4ExpGDNWindowPrefill.envFlag
        XCTAssertEqual(flag, "DARKBLOOM_QWEN4_GDN_PREFILL_WINDOW")
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [:]))
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: ""]))
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: "0"]))
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: "true"]))
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: "yes"]))
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: "on"]))
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: "2"]))
        XCTAssertFalse(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: "01"]))
        XCTAssertTrue(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: "1"]))
        XCTAssertTrue(Qwen4ExpGDNWindowPrefill.enabled(environment: [flag: " 1\n"]))
        if ProcessInfo.processInfo.environment[flag] == nil {
            XCTAssertFalse(Qwen4ExpGDNWindowPrefill.isEnabled)
        }
    }

    /// Only 2...16 rows of the 128-wide Qwen4 head layout with value heads a
    /// multiple of key heads are covered.
    func testGeometryMatchesOnlyTwoThroughSixteenRows() {
        func matches(
            _ steps: Int, _ hk: Int = 16, _ hv: Int = 32, _ dk: Int = 128, _ dv: Int = 128
        ) -> Bool {
            Qwen4ExpGDNWindowPrefill.matchesGeometry(
                steps: steps, keyHeads: hk, valueHeads: hv, keyDim: dk, valueDim: dv)
        }
        for steps in 2 ... 16 { XCTAssertTrue(matches(steps), "steps \(steps)") }
        XCTAssertFalse(matches(0))
        XCTAssertFalse(matches(1))
        XCTAssertFalse(matches(17))
        XCTAssertFalse(matches(64))
        XCTAssertFalse(matches(4, 0))
        XCTAssertFalse(matches(4, 4, 2))
        XCTAssertFalse(matches(4, 16, 24))
        XCTAssertFalse(matches(4, 16, 32, 64, 128))
        XCTAssertFalse(matches(4, 16, 32, 128, 64))
    }

    /// The switch-off path returns nil before touching the model, and a
    /// non-covered width does too.
    func testDisabledAndUncoveredWidthsReturnNil() throws {
        if ProcessInfo.processInfo.environment[Qwen4ExpGDNWindowPrefill.envFlag] == nil {
            XCTAssertFalse(Qwen4ExpGDNWindowPrefill.isEnabled)
        }
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 61)
        let input = makeInput(steps: 4, seed: 610)
        eval(input)
        let off = Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(false) {
            Qwen4ExpGDNWindowPrefill.recurrent(gdn, input, states: [nil])
        }
        XCTAssertNil(off)
        let one = Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
            Qwen4ExpGDNWindowPrefill.recurrent(gdn, makeInput(steps: 1, seed: 611), states: [nil])
        }
        XCTAssertNil(one)
        let long = Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
            Qwen4ExpGDNWindowPrefill.recurrent(gdn, makeInput(steps: 17, seed: 612), states: [nil])
        }
        XCTAssertNil(long)
        let on = Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
            Qwen4ExpGDNWindowPrefill.recurrent(gdn, input, states: [nil])
        }
        XCTAssertNotNil(on)
    }

    /// Prompt windows of 2, 3, 4, 8, 9 and 16 rows, from carried and from zero
    /// states: the same output, final conv state and final recurrent state
    /// bits as the parent chain.
    func testPromptWindowKeepsTheParentChainBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 62)
        for (steps, carried) in [
            (2, true), (3, false), (4, true), (8, true), (9, false), (16, true),
        ] {
            let input = makeInput(steps: steps, seed: UInt64(620 + steps))
            let states: [CBv2RecurrentLayerState?] =
                carried ? [carriedState(gdn, seed: UInt64(700 + steps))] : [nil]
            eval(input)
            if let state = states[0] { eval(state.conv!, state.ssm!) }
            let window = try XCTUnwrap(
                Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
                    Qwen4ExpGDNWindowPrefill.recurrent(gdn, input, states: states)
                }, "window S=\(steps)")
            let parent = Qwen4ExpGDNPrefill.$enabledOverride.withValue(false) {
                Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(false) {
                    gdn.cbv2Recurrent(input, states: states)
                }
            }
            eval(
                window.output, parent.output, window.states[0].conv!, window.states[0].ssm!,
                parent.states[0].conv!, parent.states[0].ssm!)
            XCTAssertEqual(bits(window.output), bits(parent.output), "output S=\(steps)")
            XCTAssertEqual(
                bits(window.states[0].conv!), bits(parent.states[0].conv!), "conv S=\(steps)")
            XCTAssertEqual(
                bits(window.states[0].ssm!), bits(parent.states[0].ssm!), "ssm S=\(steps)")
        }
    }

    /// Chunked continuation: a 40-row prefill window, then short windows of
    /// 2 and 15 rows, a 16-row tail and six one-token decode steps, each from
    /// the previous chunk's states, give the same outputs and states bits as
    /// the parent chain for every chunk.
    func testPromptWindowCarriesAcrossChunksIntoDecode() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 63)
        let widths = [40, 2, 15, 16, 1, 1, 1, 1, 1, 1]
        let inputs = widths.enumerated().map { index, width in
            makeInput(steps: width, seed: UInt64(900 + index))
        }
        eval(inputs)
        func run(windowEnabled: Bool) throws -> [MLXArray] {
            var state: CBv2RecurrentLayerState? = nil
            var outputs: [MLXArray] = []
            for (index, chunk) in inputs.enumerated() {
                let result: (output: MLXArray, states: [CBv2RecurrentLayerState])
                let width = widths[index]
                if windowEnabled, width >= 2, width <= 16 {
                    result = try XCTUnwrap(
                        Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
                            Qwen4ExpGDNWindowPrefill.recurrent(gdn, chunk, states: [state])
                        })
                } else if width > 16 {
                    result = try XCTUnwrap(
                        Qwen4ExpGDNPrefill.recurrent(gdn, chunk, states: [state]))
                } else {
                    result = Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(false) {
                        gdn.cbv2Recurrent(chunk, states: [state])
                    }
                }
                eval(result.output, result.states[0].conv!, result.states[0].ssm!)
                state = result.states[0]
                outputs += [result.output, result.states[0].conv!, result.states[0].ssm!]
            }
            return outputs
        }
        let windowed = try run(windowEnabled: true)
        let parent = try run(windowEnabled: false)
        XCTAssertEqual(windowed.count, parent.count)
        for (index, (a, b)) in zip(windowed, parent).enumerated() {
            XCTAssertEqual(bits(a), bits(b), "call \(index / 3) part \(index % 3)")
        }
    }

    /// Tied states (`tieStates`, used by the Qwen4 decoder layer for
    /// `qwen4_moe`) keep the bits of the untied window, and the output is tied
    /// to the staged states.
    func testPromptWindowTiedStatesKeepTheBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 64)
        let input = makeInput(steps: 16, seed: 640)
        let states = [carriedState(gdn, seed: 641)]
        eval(input, states[0].conv!, states[0].ssm!)
        let tied = try XCTUnwrap(
            Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
                Qwen4ExpGDNWindowPrefill.recurrent(
                    gdn, input, states: states, tieStates: true)
            })
        let untied = try XCTUnwrap(
            Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
                Qwen4ExpGDNWindowPrefill.recurrent(
                    gdn, input, states: states, tieStates: false)
            })
        eval(
            tied.output, untied.output, tied.states[0].conv!, tied.states[0].ssm!,
            untied.states[0].conv!, untied.states[0].ssm!)
        XCTAssertEqual(bits(tied.output), bits(untied.output))
        XCTAssertEqual(bits(tied.states[0].conv!), bits(untied.states[0].conv!))
        XCTAssertEqual(bits(tied.states[0].ssm!), bits(untied.states[0].ssm!))
    }

    /// A prompt window drops the batched states a multirow step left, as the
    /// parent prompt path does.
    func testPromptWindowDropsTheMultirowBatch() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let gdn = try qwen4GDN(seed: 65)
        let rows = (MLXRandom.normal([2, 1, 256], key: MLXRandom.key(650)) * 0.5)
            .asType(.bfloat16)
        let step = Qwen4GDNRowBatch.$enabledOverride.withValue(true) {
            gdn.cbv2Recurrent(rows, states: [nil, nil])
        }
        eval(step.output)
        XCTAssertTrue(gdn.qwen4HoldsRowBatch, "the multirow step records its batch")
        let window = try XCTUnwrap(
            Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
                Qwen4ExpGDNWindowPrefill.recurrent(
                    gdn, makeInput(steps: 4, seed: 651), states: [nil])
            })
        eval(window.output)
        XCTAssertFalse(gdn.qwen4HoldsRowBatch, "the prompt window drops it")
    }

    // MARK: - Decoder dispatch hook and production qwen4_moe tile route

    private func qwen4MoeGDNLayer(seed: UInt64) throws -> (
        Qwen4ExpDecoderLayer, Qwen35GatedDeltaNet
    ) {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe_text"
        c.hiddenSize = 2048
        c.hiddenLayers = 1
        c.layerTypes = ["linear_attention"]
        c.linearNumValueHeads = 32
        c.linearNumKeyHeads = 16
        c.linearKeyHeadDim = 128
        c.linearValueHeadDim = 128
        c.linearConvKernelDim = 4
        c.hcCount = 4
        c.hcLowrank = 64
        c.pleLayerIds = []
        c.pleEmbedDim = 2048
        c.numExperts = 2
        c.numExpertsPerTok = 1
        c.moeIntermediateSize = 32
        c.sharedExpertIntermediateSize = 32
        c.outputGateType = "sigmoid"
        c.rmsNormEps = 1e-6
        let layer = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try Qwen4ExpDecoderLayer(c, layerIdx: 0, mmapPLE: false)
        }
        let gdn = try XCTUnwrap(layer.linearAttn)
        gdn.update(
            parameters: ModuleParameters.unflattened(
                gdn.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        quantize(model: gdn, groupSize: 64, bits: 8)
        eval(gdn)
        return (layer, gdn)
    }

    private func stateSpec(_ gdn: Qwen35GatedDeltaNet) -> CBv2RecurrentStateSpec {
        CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0,
                convShape: [1, gdn.convKernelSize - 1, gdn.convDim], convDType: .bfloat16,
                ssmShape: [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], ssmDType: .float32)
        ])
    }

    private func runLayer(
        _ layer: Qwen4ExpDecoderLayer, hidden: MLXArray, tokens: MLXArray,
        spec: CBv2RecurrentStateSpec, stateCount: Int = 1, windowOn: Bool,
        capture: Bool = false
    ) throws -> (output: MLXArray, states: [[MLXArray]]) {
        var requests: [CBv2RecurrentRequestState] = []
        for _ in 0 ..< stateCount {
            requests.append(try CBv2RecurrentRequestState(spec: spec))
        }
        let transactions = try requests.map { try $0.bind() }
        let output = Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(windowOn) {
            layer.cbv2Forward(
                hidden, inputIds: tokens, modelLayerIndex: 0, attentionCache: nil,
                recurrentState: transactions, positionIds: nil,
                captureRecurrentWindow: capture)
        }
        var states: [[MLXArray]] = []
        for transaction in transactions {
            let arrays = try transaction.evaluate()
            eval(arrays)
            if capture {
                try transaction.commit(keepPositions: hidden.dim(1))
            } else {
                try transaction.commit()
            }
            states.append(arrays)
        }
        eval(output)
        return (output, states)
    }

    private func assertSameBits(
        _ actual: (output: MLXArray, states: [[MLXArray]]),
        _ expected: (output: MLXArray, states: [[MLXArray]]), _ label: String
    ) {
        XCTAssertEqual(bits(actual.output), bits(expected.output), "output \(label)")
        XCTAssertEqual(actual.states.count, expected.states.count, "state rows \(label)")
        for (a, b) in zip(actual.states, expected.states) {
            XCTAssertEqual(bits(a[0]), bits(b[0]), "conv \(label)")
            XCTAssertEqual(bits(a[1]), bits(b[1]), "ssm \(label)")
        }
    }

    /// The decoder layer hook: with the switch off no window call happens and
    /// the parent chain runs; exact 1 routes only single-request 2...16-row
    /// prompt windows; decode S=1, S=17 prefill, capture-verify and
    /// multi-request states stay on parent paths; on the production
    /// qwen4_moe_text tile configuration the window output and states match
    /// the parent chain bits.
    func testDecoderHookRoutesQwen4MoePromptWindowsAndKeepsParentBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let (layer, gdn) = try qwen4MoeGDNLayer(seed: 82)
        XCTAssertTrue(gdn.qwen4Tile, "production qwen4_moe_text selects the tile route")
        XCTAssertTrue(gdn.qwen4NarrowTile)
        let spec = stateSpec(gdn)
        let width = 8192

        for steps in [2, 4, 16] {
            let hidden =
                (MLXRandom.normal(
                    [1, steps, width], key: MLXRandom.key(UInt64(820 + steps))) * 0.5).asType(
                    .bfloat16)
            let tokens = MLXArray.zeros([1, steps], dtype: .int32)
            eval(hidden, tokens)
            Qwen4ExpGDNWindowPrefill.resetForTesting()
            let parent = try runLayer(
                layer, hidden: hidden, tokens: tokens, spec: spec, windowOn: false)
            XCTAssertEqual(
                Qwen4ExpGDNWindowPrefill.windowCallCount(), 0, "switch off S=\(steps)")
            Qwen4ExpGDNWindowPrefill.resetForTesting()
            let window = try runLayer(
                layer, hidden: hidden, tokens: tokens, spec: spec, windowOn: true)
            XCTAssertEqual(
                Qwen4ExpGDNWindowPrefill.windowCallCount(), 1, "window S=\(steps)")
            assertSameBits(window, parent, "prompt S=\(steps)")
        }

        for steps in [1, 17] {
            let hidden =
                (MLXRandom.normal(
                    [1, steps, width], key: MLXRandom.key(UInt64(840 + steps))) * 0.5).asType(
                    .bfloat16)
            let tokens = MLXArray.zeros([1, steps], dtype: .int32)
            eval(hidden, tokens)
            Qwen4ExpGDNWindowPrefill.resetForTesting()
            let parent = try runLayer(
                layer, hidden: hidden, tokens: tokens, spec: spec, windowOn: false)
            let window = try runLayer(
                layer, hidden: hidden, tokens: tokens, spec: spec, windowOn: true)
            XCTAssertEqual(
                Qwen4ExpGDNWindowPrefill.windowCallCount(), 0, "non-prompt S=\(steps)")
            assertSameBits(window, parent, "non-prompt S=\(steps)")
        }

        let captureHidden =
            (MLXRandom.normal(
                [1, 4, width], key: MLXRandom.key(860)) * 0.5).asType(.bfloat16)
        let captureTokens = MLXArray.zeros([1, 4], dtype: .int32)
        eval(captureHidden, captureTokens)
        Qwen4ExpGDNWindowPrefill.resetForTesting()
        let captureParent = try runLayer(
            layer, hidden: captureHidden, tokens: captureTokens, spec: spec, windowOn: false,
            capture: true)
        let captureWindow = try runLayer(
            layer, hidden: captureHidden, tokens: captureTokens, spec: spec, windowOn: true,
            capture: true)
        XCTAssertEqual(Qwen4ExpGDNWindowPrefill.windowCallCount(), 0, "capture-verify")
        assertSameBits(captureWindow, captureParent, "capture-verify")

        let batchHidden =
            (MLXRandom.normal(
                [2, 4, width], key: MLXRandom.key(861)) * 0.5).asType(.bfloat16)
        let batchTokens = MLXArray.zeros([2, 4], dtype: .int32)
        eval(batchHidden, batchTokens)
        Qwen4ExpGDNWindowPrefill.resetForTesting()
        let batchParent = try runLayer(
            layer, hidden: batchHidden, tokens: batchTokens, spec: spec, stateCount: 2,
            windowOn: false)
        let batchWindow = try runLayer(
            layer, hidden: batchHidden, tokens: batchTokens, spec: spec, stateCount: 2,
            windowOn: true)
        XCTAssertEqual(Qwen4ExpGDNWindowPrefill.windowCallCount(), 0, "multi-request")
        assertSameBits(batchWindow, batchParent, "multi-request")
    }
}
