// Copyright © 2026 Eigen Labs Inc.
//
// Compiled elementwise chains for the n-gram PLE layer's decode and verify
// windows (lit-fuse-001). The PLE layer is the only layer whose tail is still
// plain MLX ops: its gate chain (`/ sqrt(H)`, two scalar casts, abs, maximum,
// sqrt, sign, multiply, sigmoid, multiply by the values) is ten dispatches and
// its conv tail (silu, `gated + conv`, the caller's `hidden + ple`) three more,
// each on a few KB. MLX `compile` fuses each chain into one kernel and keeps
// every op at its traced dtype (`Qwen4ExpFusions`' argument): the fused
// kernel evaluates the same functors (`Divide`, `AsType`, `Abs`, `Maximum`,
// `Sqrt` = precise::sqrt, `Sign`, `Multiply`, `Sigmoid`, `Add`) on the same
// bfloat16 operands in the same order, rounding to bfloat16 after each op as
// the separate kernels do when they store. No reduction is inside a fused
// region: `(keys * queries).sum(-1)`, the RMS norms and the depthwise conv stay
// the kernels they are today, so every reduction order is unchanged.
//
// Windows of more than `maximumWidth` tokens (prompts) keep today's graph.
// Kill switch: DARKBLOOM_QWEN4_PLE_FUSED_CHAINS=0 (also off with
// DARKBLOOM_QWEN4_FUSE_ELEMENTWISE=0 or when compiled decode is unsupported).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEFusedChains {
    static let envFlag = "DARKBLOOM_QWEN4_PLE_FUSED_CHAINS"

    /// Decode (1) and MTP verify windows (2...8 today); prompts stay unfused.
    static let maximumWidth = 16

    static let enabledByEnvironment: Bool = {
        guard let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }()

    /// Whether a PLE call on `hidden` (`[B, width, hc * H]`) takes the chains.
    static func applies(_ hidden: MLXArray, width: Int) -> Bool {
        enabledByEnvironment && Qwen4ExpFusions.isEnabled
            && width >= 1 && width <= maximumWidth
            && hidden.dtype == .bfloat16
            && Qwen4ExpDecodeProfile.dumpDirectory == nil
    }

    /// Probe at model preparation, before any request. Compare raw output bits
    /// with the separate operations at serial and speculative widths.
    static func check(hiddenSize: Int, hcCount: Int) -> Bool {
        guard enabledByEnvironment, Qwen4ExpFusions.isEnabled,
            Device.defaultDevice().deviceType == .gpu, hiddenSize > 0, hcCount > 0
        else { return false }
        func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
            a.shape == b.shape && a.dtype == .bfloat16 && b.dtype == .bfloat16
                && all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)).item(Bool.self)
        }
        let history = MLXArray([Float(0), 1, 65_537, 248_319]).reshaped(1, 4)
        guard all(context(history) .== history.asType(.int32).asType(.int64)).item(Bool.self)
        else { return false }
        for width in 1...4 {
            let n = width * hcCount
            let dots: [Float] = [-64, 0, 0.00001, 17, -0.00001, 1, 90, -3]
            let dot = MLXArray((0..<n).map { dots[$0 % dots.count] })
                .asType(.bfloat16).reshaped([1, width, hcCount, 1])
            let values = MLXArray((0..<(width * hiddenSize)).map { Float($0 % 127 - 63) / 11 })
                .asType(.bfloat16).reshaped([1, width, 1, hiddenSize])
            var g = dot / sqrt(Float(hiddenSize))
            let floor = MLXArray(Float(1e-6)).asType(g.dtype)
            g = MLX.sign(g) * sqrt(MLX.maximum(MLX.abs(g), floor))
            let reference = sigmoid(g) * values
            let candidate = gate(dot: dot, values4: values, hiddenSize: hiddenSize)
            guard same(candidate, reference) else { return false }
            let gated = reference.reshaped([1, width, hcCount * hiddenSize])
            let hidden = -gated
            let conv = gated * Float(0.75)
            guard same(
                residualTail(hidden: hidden, gated: gated, conv: conv),
                hidden + (gated + MLXNN.silu(conv)))
            else { return false }
        }
        return true
    }

    // MARK: gate: sigmoid(sign(g) * sqrt(max(|g|, 1e-6))) * values, g = dot / sqrt(H)

    /// `dot` is `(keys * queries).sum(-1, keepDims: true)` `[B, T, hc, 1]`;
    /// `values4` is `values.expandedDimensions(axis: -2)` `[B, T, 1, H]`.
    /// Returns `[B, T, hc, H]` (the caller reshapes it to the hidden shape).
    static func gate(dot: MLXArray, values4: MLXArray, hiddenSize: Int) -> MLXArray {
        // The scalars exactly as `mix` builds them: `gate / Float` makes
        // `MLXArray(bfloat16: Float32(v))` (a float32 constant cast to the
        // gate's dtype), and the floor is `MLXArray(Float(1e-6)).asType(...)`.
        // Both casts run inside the fused kernel instead of as two launches.
        let divisor = MLXArray(Float32(sqrt(Float(hiddenSize))))
        let floor = MLXArray(Float(1e-6))
        return gateCompiled([dot, values4, divisor, floor])[0]
    }

    private static let gateCompiled: @Sendable ([MLXArray]) -> [MLXArray] = compile(
        shapeless: true
    ) { args in
        let dot = args[0]
        let values4 = args[1]
        var gate = dot / args[2].asType(dot.dtype)
        let floor = args[3].asType(gate.dtype)
        gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), floor))
        return [sigmoid(gate) * values4]
    }

    // MARK: conv tail + residual: hidden + (gated + silu(conv))

    /// `hidden + (gated + silu(conv))`: the PLE output `gated + shortConv`
    /// and the decoder layer's `hiddenStates + ple(...)`, in that order.
    static func residualTail(hidden: MLXArray, gated: MLXArray, conv: MLXArray) -> MLXArray {
        residualTailCompiled([hidden, gated, conv])[0]
    }

    private static let residualTailCompiled: @Sendable ([MLXArray]) -> [MLXArray] = compile(
        shapeless: true
    ) { args in
        let hidden = args[0]
        let gated = args[1]
        let conv = args[2]
        return [hidden + (gated + MLXNN.silu(conv))]
    }

    // MARK: history: float32 SSM context -> int32 -> int64

    /// `tensor.asType(.int32).asType(.int64)` in one launch (`contextFromSSM`).
    static func context(_ tensor: MLXArray) -> MLXArray {
        contextCompiled([tensor])[0]
    }

    private static let contextCompiled: @Sendable ([MLXArray]) -> [MLXArray] = compile(
        shapeless: true
    ) { args in
        [args[0].asType(.int32).asType(.int64)]
    }
}
