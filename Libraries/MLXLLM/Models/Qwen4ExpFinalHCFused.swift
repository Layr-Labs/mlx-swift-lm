// Copyright © 2026 Eigen Labs.
//
// Enables the 2-launch `Qwen4ExpHCFold` + `upmix` (`Qwen4ExpHCFused`) path on
// `useCombine == false` final Hyper-Connection mixers (`target.model.hyperConnectionMixer`
// and `mtp.hyperConnectionMixer`), which run 4 times per MTP decode round.
//
// `useCombine == false` mixers omit `blockInjectWeight` because their dummy
// `ones` injection output is discarded by `mix(_:)`. Storing a cached 4-row
// zero `QuantizedLinear` outside the `Module` hierarchy (keyed on
// `ObjectIdentifier(mixer)` + `down.weight.ctx.ctx`, so `Module` reflection and
// `update(verify: [.all])` never visit it) lets `Qwen4ExpHCFused` run the
// entire final mixer in 2 launches instead of `compiledDecodeForward`'s 5-6
// launches.
//
// Checked bit-for-bit against `projectCanonical` at load time (`T = 1...4`,
// 3 magnitudes); any mismatch keeps `compiledDecodeForward`.
// Kill switch: `DARKBLOOM_QWEN4_FINAL_HC_FUSED=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpFinalHCFused {
    static let envFlag = "DARKBLOOM_QWEN4_FINAL_HC_FUSED"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct Entry {
        let downPtr: UnsafeMutableRawPointer?
        let upPtr: UnsafeMutableRawPointer?
        let zeroInject: QuantizedLinear
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified: [ObjectIdentifier: Entry] = [:]

    static func verifiedInject(for mixer: Qwen4ExpGatedResidual) -> QuantizedLinear? {
        guard enabledByEnvironment, !mixer.useCombine, mixer.blockInjectWeight == nil,
            let down = mixer.inputMixWeightDown as? QuantizedLinear,
            let up = mixer.inputMixWeightUp as? QuantizedLinear
        else { return nil }
        let id = ObjectIdentifier(mixer)
        let dPtr = down.weight.ctx.ctx
        let uPtr = up.weight.ctx.ctx
        return lock.withLock {
            guard let entry = verified[id], entry.downPtr == dPtr, entry.upPtr == uPtr else {
                return nil
            }
            return entry.zeroInject
        }
    }

    static func apply(_ mixer: Qwen4ExpGatedResidual, _ hyperInput: MLXArray) -> MLXArray? {
        guard let zeroInject = verifiedInject(for: mixer),
            let plan = Qwen4ExpHCFused.plan(
                hyper: hyperInput, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                injection: zeroInject, up: mixer.inputMixWeightUp, hcCount: mixer.hcCount,
                hiddenSize: mixer.hiddenSize, foldedRows: false, wideSplit: mixer.wideSplit,
                actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8),
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyperInput, pending: nil, norm: mixer.hcNorm,
                down: mixer.inputMixWeightDown, injection: zeroInject)
        else { return nil }
        return out.1
    }

    @discardableResult
    static func preCheck(_ mixer: Qwen4ExpGatedResidual) -> Bool {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            !mixer.useCombine, mixer.blockInjectWeight == nil,
            let down = mixer.inputMixWeightDown as? QuantizedLinear,
            let up = mixer.inputMixWeightUp as? QuantizedLinear,
            ObjectIdentifier(type(of: down)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: up)) == ObjectIdentifier(QuantizedLinear.self),
            down.mode == .affine, down.bias == nil, down.bits == 8, down.groupSize == 64,
            down.scales.dtype == .bfloat16
        else { return false }
        let width = mixer.hcCount * mixer.hiddenSize
        guard down.weight.ndim == 2, down.weight.dim(1) * 32 == width * down.bits else {
            return false
        }
        let id = ObjectIdentifier(mixer)
        let dPtr = down.weight.ctx.ctx
        let uPtr = up.weight.ctx.ctx
        if lock.withLock({
            if let hit = verified[id], hit.downPtr == dPtr, hit.upPtr == uPtr { return true }
            return false
        }) {
            return true
        }

        let zeroW = MLXArray.zeros([mixer.hcCount, down.weight.dim(1)], dtype: .uint32)
        let zeroS = MLXArray.zeros([mixer.hcCount, width / down.groupSize], dtype: .bfloat16)
        let zeroB = MLXArray.zeros([mixer.hcCount, width / down.groupSize], dtype: .bfloat16)
        eval(zeroW, zeroS, zeroB)
        let zeroInject = QuantizedLinear(
            weight: zeroW, bias: nil, scales: zeroS, biases: zeroB,
            groupSize: down.groupSize, bits: down.bits, mode: .affine)

        if mixer.hcActOnce {
            _ = Qwen4ExpHCFused.preCheckActOnce(
                plans: { tokens, folded in
                    Qwen4ExpHCFused.plan(
                        hyper: MLXArray.zeros([1, tokens, width], dtype: .bfloat16),
                        norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                        injection: zeroInject, up: mixer.inputMixWeightUp,
                        hcCount: mixer.hcCount, hiddenSize: mixer.hiddenSize,
                        foldedRows: folded, wideSplit: mixer.wideSplit,
                        actOnce: mixer.hcActOnce, fold: mixer.hcFold,
                        foldRPT8: mixer.hcFoldRPT8)
                }, norm: mixer.hcNorm, down: mixer.inputMixWeightDown, injection: zeroInject)
        }

        var ok = true
        for (probe, (tokens, scale)) in [
            (1, Float(0.7)), (2, Float(2.5)), (3, Float(0.02)), (4, Float(1.1)),
        ].enumerated() where ok {
            let x = (MLXRandom.normal(
                [1, tokens, width], key: MLXRandom.key(UInt64(0x4648_4330 + probe))) * scale)
                .asType(.bfloat16)
            guard
                let plan = Qwen4ExpHCFused.plan(
                    hyper: x, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                    injection: zeroInject, up: mixer.inputMixWeightUp,
                    hcCount: mixer.hcCount, hiddenSize: mixer.hiddenSize,
                    foldedRows: false, wideSplit: mixer.wideSplit,
                    actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8),
                let cand = Qwen4ExpHCFused.apply(
                    plan, hyper: x, pending: nil, norm: mixer.hcNorm,
                    down: mixer.inputMixWeightDown, injection: zeroInject)
            else {
                ok = false
                break
            }
            let ref = mixer.projectCanonical(x).mixed
            eval(ref, cand.1)
            if !all(ref.view(dtype: .uint16) .== cand.1.view(dtype: .uint16)).item(Bool.self) {
                ok = false
            }
        }

        if ok {
            lock.withLock {
                verified[id] = Entry(downPtr: dPtr, upPtr: uPtr, zeroInject: zeroInject)
            }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-final-hc] load-time self-check: \(ok ? "ok" : "mismatched (off)")\n"
                    .utf8))
        return ok
    }
}
