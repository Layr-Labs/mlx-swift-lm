// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Keep special values in separate rows so a NaN reduction cannot hide a
/// signed-zero or subnormal mismatch elsewhere in a probe.
enum Qwen4ExpPromptProbe {
    static func rows(
        _ count: Int, columns: Int, key: MLXArray, scale: Float, special: Bool, atEnd: Bool = false
    ) -> MLXArray {
        let bits: [UInt16] = [0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc1]
        let n = special ? count - bits.count : count
        let random = (MLXRandom.normal([1, n, columns], key: key) * scale).asType(.bfloat16)
        guard special else { return random }
        let edge = broadcast(
            MLXArray(bits).view(dtype: .bfloat16).reshaped(1, -1, 1),
            to: [1, bits.count, columns])
        return concatenated(atEnd ? [random, edge] : [edge, random], axis: 1)
    }
}

// Prompt launches that join or overlap work MLX runs as separate, dependent
// launches. Every one returns the bits of the launches it replaces, is compared
// with them at load on this checkpoint's weights, and stays off when a value
// differs or a launch fails.

/// Qualify all probe shapes before publishing. A newer reset always wins
/// over an in-progress comparison. No input arrays survive preparation.
private final class Qwen4ExpPromptLaunchCheck: @unchecked Sendable {
    private let lock = NSLock()
    private var generation: UInt = 0
    private var stream: StreamOrDevice?

    var enabled: Bool { lock.withLock { stream == StreamOrDevice.default } }

    func qualify(_ name: String, _ compare: (ErrorBox) throws -> Bool) {
        let current = lock.withLock {
            generation &+= 1
            stream = nil
            return generation
        }
        let active = StreamOrDevice.default
        let ok =
            (try? withError { fault -> Bool in
                let passed = try compare(fault)
                try fault.check()
                return passed
            }) ?? false
        let published = lock.withLock { () -> Bool in
            guard generation == current else { return false }
            if ok { stream = active }
            return true
        }
        if published {
            FileHandle.standardError.write(
                Data("[\(name)] load-time comparison \(ok ? "passed" : "declined")\n".utf8))
        }
    }
}

/// The mixer's raw inject rows on `CBv2Qwen4HCInjectDirect`. Kill:
/// `DARKBLOOM_QWEN4_HC_INJECT_DIRECT=0`.
enum Qwen4ExpHCPrefillInject {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_INJECT_DIRECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    private static let check = Qwen4ExpPromptLaunchCheck()

    private static func bank(_ linear: Linear) -> QuantizedLinear? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.groupSize == 64, q.bits == 8,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            q.globalScale == nil, biases.dtype == .bfloat16, q.weight.shape == [4, 2048],
            q.scales.shape == [4, 128], biases.shape == q.scales.shape
        else { return nil }
        return q
    }

    private static func launch(_ x: MLXArray, _ q: QuantizedLinear, width: Int) -> MLXArray? {
        // An explicitly lowered affine floor can select an unsplit K
        // reduction. Keep that implementation for its entire range.
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: width, inputDim: 8192, outputDim: 4, bits: 8, groupSize: 64)
        {
            return nil
        }
        return CBv2Qwen4HCInjectDirect.launch(
            x: x.reshaped([-1, 8192]), weight: q.weight, scales: q.scales, biases: q.biases!,
            partitions: CBv2Qwen4HCInjectDirect.partitions(rows: width, inputs: 8192)
        )?.reshaped([1, -1, 4])
    }

    static func raw(_ normed: MLXArray, injection: Linear) -> MLXArray? {
        guard enabled, normed.ndim == 3, normed.dim(2) == 8192,
            (481 ... 512).contains(normed.dim(1)), check.enabled
        else { return nil }
        let width = normed.dim(1)
        // 8 SIMD groups share 32 partitions: MLX's split at 481 to 512 rows.
        guard normed.dim(0) == 1, normed.dtype == .bfloat16,
            CBv2Qwen4HCInjectDirect.partitions(rows: width, inputs: 8192) == 32,
            let q = bank(injection)
        else { return nil }
        return launch(normed, q, width: width)
    }

    static func preCheck(_ injection: Linear) {
        guard enabled else { return }
        check.qualify("qwen4-hc-inject-direct") { fault in
            guard let q = bank(injection), Qwen4ExpHCPrefillNax.available else { return false }
            for (seed, width) in [481, 496, 512, 512].enumerated() {
                let x = MLXRandom.normal([1, width, 8192], key: MLXRandom.key(UInt64(91 + seed)))
                    .asType(.bfloat16)
                let want = Qwen4ExpAffineQMM.apply(q, x)
                try fault.check()
                guard let got = launch(x, q, width: width) else { return false }
                try fault.check()
                try checkedEval(got, want)
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            return true
        }
    }
}

/// The shared expert of a prompt window. `fuses`: its gate and up projections
/// with their SwiGLU in one launch (`CBv2Qwen4SharedGateUp`, checked at load; kill
/// DARKBLOOM_QWEN4_SHARED_GATE_UP_DIRECT=0). `runsEarly`: the whole expert is
/// encoded among the router's launches (order only; kill
/// DARKBLOOM_QWEN4_SHARED_EARLY=0).
enum Qwen4ExpPrefillShared {
    private static func on(_ key: String) -> Bool {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }
    static let fuses = on("DARKBLOOM_QWEN4_SHARED_GATE_UP_DIRECT")
    static let wideFlag = "DARKBLOOM_QWEN4_SHARED_GATE_UP_WIDE"
    static let runsEarly = on("DARKBLOOM_QWEN4_SHARED_EARLY")
    /// The early shared expert encoded beside the routed gate/up and down
    /// instead of the router (same kernels and bits). Read per window.
    /// `DARKBLOOM_QWEN4_SHARED_BESIDE_EXPERTS`.
    nonisolated(unsafe) static var besideExperts = on("DARKBLOOM_QWEN4_SHARED_BESIDE_EXPERTS")
    private static let check = Qwen4ExpPromptLaunchCheck()

    private static func bank(_ linear: Linear, inputs: Int) -> CBv2Qwen4SharedGateUp.Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 128,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.weight.ndim == 2, q.weight.dim(1) * 4 == inputs,
            q.globalScale == nil, q.weight.dim(0) == 512,
            q.scales.shape == [512, inputs / 128], biases.shape == q.scales.shape
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    private static func fused(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16 else { return nil }
        let (rows, inputs) = (x.dim(1), x.dim(2))
        guard (257 ... 1024).contains(rows), inputs == 2048, Qwen4ExpHCPrefillNax.available,
            let gate = bank(mlp.gateProj, inputs: inputs),
            let up = bank(mlp.upProj, inputs: inputs),
            gate.weight.shape == up.weight.shape
        else { return nil }
        let outputs = gate.weight.dim(0)
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: rows, inputDim: inputs, outputDim: outputs, bits: 8, groupSize: 128)
        {
            return nil
        }
        return CBv2Qwen4SharedGateUp.launch(
            x: x.reshaped([rows, inputs]), gate: gate, up: up, groupSize: 128,
            partitions: CBv2Qwen4SharedGateUp.partitions(
                rows: rows, outputs: outputs, inputs: inputs, groupSize: 128),
            tileRows: 32
        )?.reshaped([1, rows, outputs])
    }

    private static func graph(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        Qwen35DecodeFusions.siluMultiply(
            Qwen4ExpAffineQMM.apply(mlp.gateProj, x), Qwen4ExpAffineQMM.apply(mlp.upProj, x))
    }

    static func act(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return nil }
        let qualified =
            x.ndim == 3 && x.dim(1) > 512
            ? mlp.qwen4WideSharedStream == StreamOrDevice.default : check.enabled
        return (fuses && qualified ? fused(mlp, x) : nil) ?? graph(mlp, x)
    }

    static func output(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        act(mlp, x).map { Qwen4ExpAffineQMM.apply(mlp.downProj, $0) } ?? mlp.qwen4AffinePrefill(x)
    }

    /// The second half of `output`: the shared down projection of `act`.
    static func down(_ mlp: Qwen3NextMLP, _ act: MLXArray) -> MLXArray {
        Qwen4ExpAffineQMM.apply(mlp.downProj, act)
    }

    static func early(_ block: Qwen35SparseMoeBlock, _ x: MLXArray)
        -> (act: MLXArray, output: MLXArray, gate: MLXArray)?
    {
        guard runsEarly, let act = act(block.sharedExpert, x) else { return nil }
        return (
            act, Qwen4ExpAffineQMM.apply(block.sharedExpert.downProj, act),
            Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
        )
    }

    /// 513 to 1,024 rows, where MLX splits K in two. Wider blocks keep the
    /// separate launches: there the two banks run side by side, 24 to 43%
    /// faster than this one launch on an M5 Ultra.
    static func preCheckWide(_ experts: [Qwen3NextMLP], modelType: String) {
        for expert in experts { expert.qwen4WideSharedStream = nil }
        guard fuses, let mlp = experts.first,
            Qwen4ExpInexactOptIn.onM5Ultra(
                wideFlag, modelType: modelType, environment: Qwen4ExpEnvironment.snapshot)
        else { return }
        let wide = Qwen4ExpPromptLaunchCheck()
        wide.qualify("qwen4-shared-gate-up-wide") { fault in
            guard Device.defaultDevice().deviceType == .gpu, Qwen4ExpHCPrefillNax.available,
                Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled(),
                bank(mlp.gateProj, inputs: 2048) != nil, bank(mlp.upProj, inputs: 2048) != nil
            else { return false }
            for rows in [513, 700, 1001, 1024] {
                let x = Qwen4ExpPromptProbe.rows(
                    rows, columns: 2048, key: MLXRandom.key(UInt64(301 + rows)),
                    scale: 3, special: true)
                try fault.check()
                guard let got = fused(mlp, x) else { return false }
                try fault.check()
                let want = graph(mlp, x)
                try fault.check()
                try checkedEval(got, want)
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            return true
        }
        if wide.enabled {
            for expert in experts { expert.qwen4WideSharedStream = StreamOrDevice.default }
        }
    }

    static func preCheck(_ mlp: Qwen3NextMLP) {
        guard fuses else { return }
        check.qualify("qwen4-shared-gate-up") { fault in
            guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return false }
            for (seed, rows) in [257, 320, 384, 448, 512].enumerated() {
                let x =
                    (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(301 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                try fault.check()
                guard let got = fused(mlp, x) else { return false }
                try fault.check()
                let want = graph(mlp, x)
                try fault.check()
                try checkedEval(got, want)
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            return true
        }
    }
}
