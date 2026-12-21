// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// The stepper's long teacher-forced forward (all prompt tokens in one
/// `cbv2Forward`) reads one row of the last layer's output
/// (`Qwen4ExpPromptTailHead`), but the last layer's K/V and every earlier
/// layer's state must cover every row. So only the last layer's routed MoE (the
/// largest block of that layer) narrows: it runs over the last `tailRows` rows,
/// and the rows above them take zeros, so every later op (the injection, the
/// final mixer) keeps its full-window shape, kernels and tiles, and the kept
/// rows keep their bits. The zero rows are never read.
///
/// Exact where each kept row's MoE bits do not depend on the other rows of the
/// window. The expert GEMMs are row-independent per sorted row inside one
/// kernel family, so `tailRows` keeps at least the sorted rows MLX's NAX
/// kernels take (1024 assignments), and the claim is checked on this GPU at
/// model load with the real last-layer weights (`preCheck`, random windows:
/// the kept rows of a full window against the tail alone, bit for bit); a miss
/// leaves the feature off. Kill: DARKBLOOM_QWEN4_LAST_LAYER_TAIL=0.
enum Qwen4ExpLastLayerTail {
    static let tailRows = 128
    static let minimumWidth = 256
    static let tail320Rows = 320

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Kill switch for attending only the final 128-query block on layer 39
    /// (`DARKBLOOM_QWEN4_LAST_LAYER_ATTN_LAST_BLOCK=0`, 0-ULP by construction).
    static let attnLastBlockEnabled: Bool = {
        guard enabledInProcess else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_ATTN_LAST_BLOCK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Kill switch for trimming layer 39's post-attention MLP mixer, router,
    /// shared expert, and final residual injection (`DARKBLOOM_QWEN4_LAST_LAYER_MLP_TAIL=0`).
    static let mlpTailEnabled: Bool = {
        guard enabledInProcess else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_MLP_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Kill switch for running layer 39's routed experts on the last row only,
    /// repeated over the `tailRows` window (`DARKBLOOM_QWEN4_LAST_LAYER_MOE_ONE_ROW=0`).
    /// The window keeps its row count, so the route sort, the expert-GEMM
    /// schedule and kernels and the combine are the ones the 128-row tail runs;
    /// only the expert weights streamed drop (about 250 experts to 8). The
    /// output head reads the last row only (`Qwen4ExpPromptTailHead`), which
    /// `preCheckOneRowMoE` compares bit for bit against the 128-row tail.
    static let oneRowMoEEnabled: Bool = {
        guard enabledInProcess else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_MOE_ONE_ROW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    nonisolated(unsafe) private static var mixOK = false
    nonisolated(unsafe) private static var tail320OK = false
    nonisolated(unsafe) private static var oneRowMoEOK = false
    /// Only when the stepper's head reads the last row alone: the tail head on,
    /// the final mix over the kept rows, and the 1-row MoE checked.
    static var oneRowMoEVerified: Bool {
        oneRowMoEEnabled && Qwen4ExpPromptTailHead.enabledInProcess
            && lock.withLock { verified && mixOK && oneRowMoEOK }
    }
    static var mixVerified: Bool { lock.withLock { mixOK } }
    static var tail320Verified: Bool {
        mlpTailEnabled && lock.withLock { verified && mixOK && tail320OK }
    }

    /// Rows to keep for a forward of `width` rows, or 0.
    static func rows(width: Int, batch: Int) -> Int {
        guard enabledInProcess, batch == 1, width >= minimumWidth,
            CBv2CertifiedTokenRequest.current == nil,
            lock.withLock({ verified })
        else { return 0 }
        return tailRows
    }

    static func moe(_ x: MLXArray, rows: Int, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        let length = x.dim(1)
        guard rows > 0, rows < length else { return body(x) }
        let y = body(x[0..., (length - rows)..., 0...])
        let zeros = MLXArray.zeros([x.dim(0), length - rows, y.dim(2)], dtype: y.dtype)
        return concatenated([zeros, y], axis: 1)
    }

    static func preCheck(_ layer: Qwen4ExpDecoderLayer?) {
        guard enabledInProcess, let layer else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let width = 512
        // The model's own width (2048 on A3B): another width must not trap at load.
        let hidden = layer.mlpHyperConnection.hiddenSize
        var ok = true
        for seed in 0 ..< 3 {
            let key = MLXRandom.key(UInt64(1234 + seed))
            let x = (MLXRandom.normal([1, width, hidden], key: key) * 0.7).asType(.bfloat16)
            let full = layer.routedMLP(x)
            let tailFull = layer.routedMLP(x, tailRows: tailRows)
            let kept = full[0..., (width - tailRows)..., 0...]
            let tail = tailFull[0..., (width - tailRows)..., 0...]
            let same = arrayEqual(kept.view(dtype: .uint16), tail.view(dtype: .uint16))
            if !same.item(Bool.self) {
                ok = false
                break
            }
        }
        lock.withLock { verified = ok }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-last-layer-tail] load-time self-check: \(ok ? "ok" : "mismatched (off)"), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// The final hyper-connection mix of the kept rows against the same rows
    /// inside a full window, bit for bit (random streams, this GPU).
    static func preCheckMixer(_ mixer: Qwen4ExpGatedResidual) {
        guard enabledInProcess else { return }
        let width = 512
        var ok = true
        for seed in 0 ..< 3 {
            let key = MLXRandom.key(UInt64(4321 + seed))
            let h = (MLXRandom.normal([1, width, mixer.hcCount * mixer.hiddenSize], key: key))
                .asType(.bfloat16)
            let full = mixer.mix(h)[0..., (width - tailRows)..., 0...]
            let tail = mixer.mix(h[0..., (width - tailRows)..., 0...])
            if !arrayEqual(full.view(dtype: .uint16), tail.view(dtype: .uint16)).item(Bool.self) {
                ok = false
                break
            }
        }
        lock.withLock { mixOK = ok }
        FileHandle.standardError.write(
            Data("[qwen4-last-layer-tail] final mix self-check: \(ok ? "ok" : "mismatched (off)")\n".utf8))
    }

    /// End-to-end 0-ULP load-time bit check for trimming layer 39's post-attention
    /// MLP mixer, dense router, shared expert, and residual injection from 512
    /// rows to 320 rows (`DARKBLOOM_QWEN4_LAST_LAYER_MLP_TAIL`).
    static func preCheckTail320(_ layer: Qwen4ExpDecoderLayer?) {
        lock.withLock { tail320OK = false }
        guard mlpTailEnabled, let layer,
            lock.withLock({ verified && mixOK }),
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let width = 512
        let keep = tail320Rows
        let startRow = width - keep
        let tail = tailRows
        let mlpHC = layer.mlpHyperConnection
        var ok = true

        func runPostAttn(
            branch: MLXArray, hyper: MLXArray, inject: MLXArray,
            first: (branch: MLXArray, injection: MLXArray)?
        ) -> MLXArray {
            let mlpMixed: MLXArray
            let mlpHyper: MLXArray
            let mlpInject: MLXArray
            if let first,
                let doubleOut = mlpHC.injectTwoThenProject(
                    firstBranch: first.branch, firstInjection: first.injection,
                    secondBranch: branch, secondInjection: inject, hyper: hyper)
            {
                (mlpHyper, mlpMixed, mlpInject) = doubleOut
            } else {
                let effectiveHyper: MLXArray
                if let first {
                    effectiveHyper = layer.materialize(
                        .pending(branch: first.branch, hyper: hyper, injection: first.injection))
                } else {
                    effectiveHyper = hyper
                }
                if mlpHC.canInjectThenProject(
                    branch: branch, hyper: effectiveHyper, injection: inject)
                {
                    (mlpHyper, mlpMixed, mlpInject) = mlpHC.injectThenProject(
                        branch: branch, hyper: effectiveHyper, injection: inject)
                } else {
                    let h = layer.materialize(
                        .pending(branch: branch, hyper: effectiveHyper, injection: inject))
                    (mlpMixed, mlpHyper, mlpInject) = mlpHC(h)
                }
            }
            let mlpBranch = layer.routedMLP(mlpMixed, tailRows: tail)
            let keepStart = mlpHyper.dim(1) - tail
            return layer.materialize(
                .pending(
                    branch: mlpBranch[0..., keepStart..., 0...],
                    hyper: mlpHyper[0..., keepStart..., 0...],
                    injection: mlpInject[0..., keepStart..., 0...]))
        }

        for seed in 0 ..< 3 {
            let key = MLXRandom.key(UInt64(0x3332_3000 + seed * 16))
            let keys = MLXRandom.split(key: key, into: 5)
            let hyper =
                (MLXRandom.normal([1, width, mlpHC.hcCount * mlpHC.hiddenSize], key: keys[0])
                * 0.5).asType(.bfloat16)
            let branch = (MLXRandom.normal([1, width, mlpHC.hiddenSize], key: keys[1]) * 0.5)
                .asType(.bfloat16)
            let inject = (sigmoid(MLXRandom.normal([1, width, mlpHC.hcCount], key: keys[2])) * 2)
                .asType(.bfloat16)
            let refSingle = runPostAttn(branch: branch, hyper: hyper, inject: inject, first: nil)
            let candSingle = runPostAttn(
                branch: branch[0..., startRow..., 0...],
                hyper: hyper[0..., startRow..., 0...],
                inject: inject[0..., startRow..., 0...],
                first: nil)
            let sameSingle = arrayEqual(
                refSingle.view(dtype: .uint16), candSingle.view(dtype: .uint16))
            if !sameSingle.item(Bool.self) {
                ok = false
                break
            }
            if mlpHC.canPrefillDoubleInject(hyper) {
                let firstBranch =
                    (MLXRandom.normal([1, width, mlpHC.hiddenSize], key: keys[3]) * 0.5)
                    .asType(.bfloat16)
                let firstInject =
                    (sigmoid(MLXRandom.normal([1, width, mlpHC.hcCount], key: keys[4])) * 2)
                    .asType(.bfloat16)
                let refDouble = runPostAttn(
                    branch: branch, hyper: hyper, inject: inject,
                    first: (firstBranch, firstInject))
                let candDouble = runPostAttn(
                    branch: branch[0..., startRow..., 0...],
                    hyper: hyper[0..., startRow..., 0...],
                    inject: inject[0..., startRow..., 0...],
                    first: (firstBranch[0..., startRow..., 0...], firstInject[0..., startRow..., 0...]))
                let sameDouble = arrayEqual(
                    refDouble.view(dtype: .uint16), candDouble.view(dtype: .uint16))
                if !sameDouble.item(Bool.self) {
                    ok = false
                    break
                }
            }
        }
        lock.withLock { tail320OK = ok }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-last-layer-mlp-tail] load-time self-check: \(ok ? "ok" : "mismatched (off)"), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// Load-time 0-ULP check for `oneRowMoEEnabled`: on the real last-layer
    /// weights, the last row of the routed MLP with the last row repeated over
    /// the tail against the last row of the 128-row tail, for the two window
    /// widths serving uses (512, and 320 with the MLP tail), random streams.
    static func preCheckOneRowMoE(_ layer: Qwen4ExpDecoderLayer?) {
        lock.withLock { oneRowMoEOK = false }
        guard oneRowMoEEnabled, let layer, lock.withLock({ verified }),
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var ok = true
        let widths: [Int] = [512, tail320Rows]
        for width in widths {
            for seed in 0 ..< 3 {
                let key: MLXArray = MLXRandom.key(UInt64(0x4F4E_4552_0000 + width * 16 + seed))
                let noise: MLXArray = MLXRandom.normal(
                    [1, width, layer.mlpHyperConnection.hiddenSize], key: key)
                let x: MLXArray = (noise * 0.7).asType(.bfloat16)
                let reference: MLXArray = layer.routedMLP(x, tailRows: tailRows)
                let candidate: MLXArray = layer.routedMLP(
                    x, tailRows: tailRows, replicateLastRow: true)
                guard reference.shape == candidate.shape, reference.dtype == .bfloat16,
                    candidate.dtype == .bfloat16, reference.ndim == 3,
                    reference.dim(1) == width
                else {
                    ok = false
                    break
                }
                let lastRow: Int = width - 1
                let want: MLXArray = reference[0..., lastRow..., 0...]
                let got: MLXArray = candidate[0..., lastRow..., 0...]
                let same: MLXArray = arrayEqual(want.view(dtype: .uint16), got.view(dtype: .uint16))
                if !same.item(Bool.self) {
                    ok = false
                    break
                }
            }
            if !ok { break }
        }
        lock.withLock { oneRowMoEOK = ok }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-last-layer-moe-one-row] load-time self-check: \(ok ? "ok" : "mismatched (off)"), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}
