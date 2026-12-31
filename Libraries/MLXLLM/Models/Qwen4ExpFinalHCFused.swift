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

    // MARK: Rows of several requests

    /// `DARKBLOOM_QWEN4_FINAL_HC_ROWS=1`: the final mixer of two to four
    /// requests' decode or verify rows runs them as one window, in the two
    /// launches a lone request takes. Row by row it ran the canonical chain,
    /// about thirty small launches in ten steps that wait for each other, once
    /// for the target and once for every draft. The mixer looks at no other
    /// row; `preCheckRows` compares each width with the rows alone at load.
    static let rowsRequested =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_FINAL_HC_ROWS"] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var rowsOverride: Bool?
    /// Token rows of a group: up to four requests, up to four tokens each.
    static let rowWidths = [2, 3, 4, 6, 8, 9, 12]

    nonisolated(unsafe) private static var verifiedRows: [ObjectIdentifier: Swift.Set<Int>] = [:]
    nonisolated(unsafe) private static var served = 0
    /// Final mixers of several requests run as one window (graph-path evidence).
    static var servedRows: Int { lock.withLock { served } }

    private static func rowPlan(
        _ mixer: Qwen4ExpGatedResidual, _ window: MLXArray, zeroInject: QuantizedLinear
    ) -> Qwen4ExpHCFused.Plan? {
        Qwen4ExpHCFused.plan(
            hyper: window, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
            injection: zeroInject, up: mixer.inputMixWeightUp, hcCount: mixer.hcCount,
            hiddenSize: mixer.hiddenSize, foldedRows: true, wideSplit: mixer.wideSplit,
            actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8)
    }

    /// `(residual, mixed)` of `hyper` `[B, T, W]` with several requests' rows,
    /// `pending` the last block's branch and injection; nil where a width is
    /// not checked, so the rows run alone.
    static func applyRows(
        _ mixer: Qwen4ExpGatedResidual, _ hyper: MLXArray,
        pending: (branch: MLXArray, injection: MLXArray)? = nil
    ) -> (residual: MLXArray, mixed: MLXArray)? {
        guard rowsOverride ?? rowsRequested, hyper.ndim == 3, hyper.dim(0) > 1,
            let zeroInject = verifiedInject(for: mixer)
        else { return nil }
        let (requests, tokens) = (hyper.dim(0), hyper.dim(1))
        let rows = requests * tokens
        guard lock.withLock({ verifiedRows[ObjectIdentifier(mixer)]?.contains(rows) }) == true
        else { return nil }
        let window = hyper.reshaped(1, rows, hyper.dim(2))
        guard let plan = rowPlan(mixer, window, zeroInject: zeroInject),
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: window,
                pending: pending.map {
                    ($0.branch.reshaped(1, rows, -1), $0.injection.reshaped(1, rows, -1))
                }, norm: mixer.hcNorm, down: mixer.inputMixWeightDown, injection: zeroInject)
        else { return nil }
        lock.withLock { served += 1 }
        CBv2WayCounts.took(.finalMixer, rows)
        return (
            out.0.reshaped(requests, tokens, -1), out.1.reshaped(requests, tokens, -1)
        )
    }

    /// Every width against the rows' own canonical mixers, with and without the
    /// last block's pending injection.
    @discardableResult
    static func preCheckRows(_ mixer: Qwen4ExpGatedResidual) -> Swift.Set<Int> {
        guard rowsOverride ?? rowsRequested, let zeroInject = verifiedInject(for: mixer) else {
            return []
        }
        let start = DispatchTime.now().uptimeNanoseconds
        let width = mixer.hcCount * mixer.hiddenSize
        var good: Swift.Set<Int> = []
        for rows in rowWidths {
            let same =
                (try? withError { fault -> Bool in
                    var checks: [MLXArray] = []
                    for (probe, scale) in [Float(0.02), 1.1, 2.5].enumerated() {
                        func random(_ size: Int, _ salt: Int) -> MLXArray {
                            let seed = UInt64(0x4648_5230 + 64 * rows + 4 * probe + salt)
                            return
                                (MLXRandom.normal([1, rows, size], key: MLXRandom.key(seed)) * scale)
                                .asType(.bfloat16)
                        }
                        let hyper = random(width, 0)
                        let branch = random(mixer.hiddenSize, 1)
                        let injection = random(mixer.hcCount, 2)
                        guard let plan = rowPlan(mixer, hyper, zeroInject: zeroInject) else {
                            return false
                        }
                        for pending in [nil, (branch, injection)] as [(MLXArray, MLXArray)?] {
                            guard
                                let out = Qwen4ExpHCFused.apply(
                                    plan, hyper: hyper, pending: pending, norm: mixer.hcNorm,
                                    down: mixer.inputMixWeightDown, injection: zeroInject)
                            else { return false }
                            for row in 0 ..< rows {
                                let r = row ..< row + 1
                                var alone = hyper[0..., r]
                                if let pending {
                                    let weighted =
                                        pending.0[0..., r].expandedDimensions(axis: -2)
                                        * pending.1[0..., r].expandedDimensions(axis: -1)
                                    alone = Qwen4ExpActivation.keep(
                                        alone + weighted.reshaped(alone.shape))
                                }
                                for (a, b) in [
                                    (out.0[0..., r], alone),
                                    (out.1[0..., r], mixer.projectCanonical(alone).mixed),
                                ] {
                                    guard a.shape == b.shape, a.dtype == b.dtype else {
                                        return false
                                    }
                                    checks.append(
                                        all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)))
                                }
                            }
                        }
                    }
                    try fault.check()
                    try checkedEval(checks)
                    return checks.allSatisfy { $0.item(Bool.self) }
                }) ?? false
            if same { good.insert(rows) }
        }
        lock.withLock { verifiedRows[ObjectIdentifier(mixer)] = good }
        FileHandle.standardError.write(
            Data(
                "[qwen4-final-hc] rows of several requests as one window: \(good.sorted()), \((DispatchTime.now().uptimeNanoseconds - start) / 1_000_000) ms\n"
                    .utf8))
        return good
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
            let x =
                (MLXRandom.normal(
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
            preCheckRows(mixer)
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-final-hc] load-time self-check: \(ok ? "ok" : "mismatched (off)")\n"
                    .utf8))
        return ok
    }
}
