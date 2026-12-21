// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Bench harness and derived launch/traffic model for the opt-in Qwen4 GDN
// short prompt-window launch (`Qwen4ExpGDNWindowPrefill`, 2...16 rows).
// The traffic model test runs on CPU (pure arithmetic). The ABBA timing test
// needs a GPU host and DARKBLOOM_QWEN4_GDN_WINDOW_BENCH=1; it prints receipts
// and never runs in CI by default.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpGDNWindowPrefillBenchTests: XCTestCase {
    /// Per-layer launch and intermediate-write model for the A3B GDN geometry
    /// (16 key heads, 32 value heads of 128, conv kernel 4, 8,192 channels).
    struct LayerModel {
        let parentLaunches: Int
        let windowLaunches: Int
        let parentIntermediateWriteBytes: Int

        var launchSavings: Int { parentLaunches - windowLaunches }
        var intermediateWriteBytesAvoided: Int { parentIntermediateWriteBytes }
    }

    static let a3bKeyHeads = 16
    static let a3bValueHeads = 32
    static let a3bHeadDim = 128
    static let a3bChannels = (2 * a3bKeyHeads + a3bValueHeads) * a3bHeadDim

    /// Launch count and intermediate global writes of one Qwen4 GDN layer's
    /// 2...16-row prompt window. Parent: input projection, fused convolution
    /// (one launch up to 8 rows) or at least concat + conv + silu for 9...16
    /// rows, L2 q/k + gates, stock recurrence, gated norm, output projection.
    /// Window: input projection, one window launch, output projection.
    static func model(steps: Int) -> LayerModel {
        let parentConvLaunches = steps <= 8 ? 1 : 3
        let parentLaunches = 2 + parentConvLaunches + 3
        let convInput = (steps + 3) * a3bChannels * 2
        let convOut = steps * a3bChannels * 2
        let qk = 2 * steps * a3bKeyHeads * a3bHeadDim * 2
        let gates = 2 * steps * a3bValueHeads * 4
        let recurrenceY = steps * a3bValueHeads * a3bHeadDim * 2
        return LayerModel(
            parentLaunches: parentLaunches, windowLaunches: 3,
            parentIntermediateWriteBytes: convInput + convOut + qk + gates + recurrenceY)
    }

    func testPromptWindowPipelineLaunchAndTrafficModel() {
        let at2 = Self.model(steps: 2)
        let at8 = Self.model(steps: 8)
        let at9 = Self.model(steps: 9)
        let at16 = Self.model(steps: 16)
        XCTAssertEqual(Self.a3bChannels, 8192)
        XCTAssertEqual(at2.launchSavings, 3)
        XCTAssertEqual(at8.launchSavings, 3)
        XCTAssertEqual(at9.launchSavings, 5)
        XCTAssertEqual(at16.launchSavings, 5)
        XCTAssertEqual(at16.intermediateWriteBytesAvoided, 839_680)
        XCTAssertEqual(at9.windowLaunches, 3)
        XCTAssertLessThan(at2.intermediateWriteBytesAvoided, at8.intermediateWriteBytesAvoided)
        XCTAssertTrue(
            at16.intermediateWriteBytesAvoided > at9.intermediateWriteBytesAvoided)
    }

    private func qwen4GDN(seed: UInt64) throws -> Qwen35GatedDeltaNet {
        let object: [String: Any] = [
            "model_type": "qwen3_5_text",
            "hidden_size": 512,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "vocab_size": 32,
            "full_attention_interval": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        ]
        let config = try JSONDecoder().decode(
            Qwen35TextConfiguration.self,
            from: try JSONSerialization.data(withJSONObject: object))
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

    private func medianMilliseconds(
        iterations: Int, _ body: () -> MLXArray
    ) -> Double {
        var samples: [Double] = []
        samples.reserveCapacity(iterations)
        for _ in 0 ..< iterations {
            let start = DispatchTime.now().uptimeNanoseconds
            let out = body()
            eval(out)
            samples.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
        }
        let sorted = samples.sorted()
        return sorted[sorted.count / 2]
    }

    /// ABBA timing and bit parity on an assigned GPU host. Opt in with
    /// DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 and
    /// DARKBLOOM_QWEN4_GDN_WINDOW_BENCH=1; prints one receipt line per width
    /// and per layer traffic/launch model lines. Not a CI test.
    func testPromptWindowTimingABBA() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_GDN_WINDOW_BENCH"] == "1")
        let gdn = try qwen4GDN(seed: 71)
        for steps in [2, 4, 8, 9, 16] {
            let input =
                (MLXRandom.normal([1, steps, 512], key: MLXRandom.key(UInt64(710 + steps)))
                * 0.5).asType(.bfloat16)
            eval(input)
            func parent() -> MLXArray {
                Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(false) {
                    gdn.cbv2Recurrent(input, states: [nil]).output
                }
            }
            func window() -> MLXArray {
                Qwen4ExpGDNWindowPrefill.$enabledOverride.withValue(true) {
                    Qwen4ExpGDNWindowPrefill.recurrent(gdn, input, states: [nil])!.output
                }
            }
            let pOut = parent()
            let wOut = window()
            eval(pOut, wOut)
            let pBits = pOut.asType(.float32).asArray(Float.self).map(\.bitPattern)
            let wBits = wOut.asType(.float32).asArray(Float.self).map(\.bitPattern)
            XCTAssertEqual(pBits, wBits, "parity S=\(steps)")
            // Warm-up.
            _ = medianMilliseconds(iterations: 5, parent)
            _ = medianMilliseconds(iterations: 5, window)
            // ABBA: two samples a cell.
            let parent1 = medianMilliseconds(iterations: 30, parent)
            let window1 = medianMilliseconds(iterations: 30, window)
            let window2 = medianMilliseconds(iterations: 30, window)
            let parent2 = medianMilliseconds(iterations: 30, parent)
            let parentMs = (parent1 + parent2) / 2
            let windowMs = (window1 + window2) / 2
            let model = Self.model(steps: steps)
            print(
                "qwen4-gdn-window-bench steps=\(steps) parent_ms=\(String(format: "%.3f", parentMs))"
                    + " window_ms=\(String(format: "%.3f", windowMs))"
                    + " speedup=\(String(format: "%.2f", parentMs / windowMs))"
                    + " launches_per_layer=\(model.parentLaunches)->\(model.windowLaunches)"
                    + " intermediate_write_bytes_saved_per_layer="
                    + "\(model.intermediateWriteBytesAvoided) parity=exact"
                    + " (lab single-layer synthetic GDN, not production throughput)")
        }
    }
}
