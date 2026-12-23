// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The hidden state that drafts a head round's second token.
//
// The MTP head is trained on the target's residual (4 streams of 2048 before
// the final mixer). Its second step used to read the head's own residual,
// which lies in the head's space: over 1,142 rounds of ten local prompts its
// mean cosine with the target's next residual was 0.48. The target's last
// residual, unchanged, reaches 0.65. Adding the change the head predicts in
// the mixed output, the one space both models share, reaches 0.68:
//
//     next = last + strength * (headMix(headResidual) - targetMix(last))
//
// Drafts only: the target still verifies every token. The estimate joins the
// fold behind the verification, so the host waits for nothing new.
// `DARKBLOOM_QWEN4_MTP_NEXT_STATE`: 0/off keeps the head's residual, a
// positive number sets the strength.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpMTPNextState {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_NEXT_STATE"
    static let defaultStrength: Float = 0.5

    static func strength(_ raw: String?) -> Float? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty,
            !["0", "false", "no", "off"].contains(raw)
        else { return nil }
        if ["1", "true", "on", "yes"].contains(raw) { return defaultStrength }
        guard let value = Float(raw), value.isFinite, value > 0 else { return nil }
        return value
    }
    static let strength = strength(Qwen4ExpEnvironment.snapshot[envFlag])

    /// Cohort prefold step-2 estimator (`B > 1`): the batched prefold path
    /// keeps the head's own residual (cosine 0.48 with the target's next
    /// residual) unless this default-OFF switch is set; the B=1 path always
    /// uses `estimate`. Read once. `0/off` keeps the prior behavior.
    static let cohortEnvEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COHORT_NEXT_STATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()

    static let reuseTargetMixedEnabled: Bool =
        Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_MTP_REUSE_TARGET_MIXED")

    private static let mixedLock = NSLock()
    nonisolated(unsafe) private static var cachedResidual: MLXArray?
    nonisolated(unsafe) private static var cachedMixed: MLXArray?

    static func recordTargetMixed(residual: MLXArray, mixed: MLXArray) {
        guard strength != nil, reuseTargetMixedEnabled else { return }
        if residual.ndim == 3, residual.dim(0) == 1, residual.dim(1) <= 16 {
            mixedLock.withLock {
                cachedResidual = residual
                cachedMixed = mixed
            }
        } else {
            clearCachedTargetMixed()
        }
    }

    static func clearCachedTargetMixed() {
        guard reuseTargetMixedEnabled else { return }
        mixedLock.withLock {
            cachedResidual = nil
            cachedMixed = nil
        }
    }

    private static func takeTargetMixed(for window: MLXArray) -> MLXArray? {
        guard reuseTargetMixedEnabled else { return nil }
        return mixedLock.withLock {
            guard let m = cachedMixed, cachedResidual?.ctx.ctx == window.ctx.ctx else {
                cachedResidual = nil
                cachedMixed = nil
                return nil
            }
            cachedResidual = nil
            cachedMixed = nil
            return m
        }
    }

    /// - Parameters:
    ///   - window: the target's residual rows `[1, W, 4 * D]`.
    ///   - row: the accepted row, an int32 `[1]`.
    ///   - headMixed: the head's mixed output at that row `[1, 1, D]`.
    /// - Returns: `[1, 1, 4 * D]`, or nil where the estimate does not apply.
    static func estimate(
        window: MLXArray, row: MLXArray, headMixed: MLXArray, targetMixer: Qwen4ExpGatedResidual
    ) -> MLXArray? {
        guard strength != nil, window.ndim == 3, window.dim(0) == 1, window.dtype == .bfloat16,
            headMixed.dtype == .bfloat16, headMixed.shape == [1, 1, targetMixer.hiddenSize],
            window.dim(2) == targetMixer.hcCount * targetMixer.hiddenSize
        else { return nil }
        let reused = reuseTargetMixedEnabled ? takeTargetMixed(for: window) : nil
        let last = window.dim(1) == 1 ? window : take(window, row, axis: 1)
        let baseMixed: MLXArray
        if let reused, reused.dtype == .bfloat16,
            reused.shape == [1, window.dim(1), targetMixer.hiddenSize]
        {
            baseMixed = reused.dim(1) == 1 ? reused : take(reused, row, axis: 1)
        } else {
            baseMixed = targetMixer.mix(last)
        }
        let streams = [1, targetMixer.hcCount, targetMixer.hiddenSize]
        return combine([last.reshaped(streams), headMixed, baseMixed])[0]
            .reshaped(last.shape)
    }

    /// Batched counterpart of `estimate` for the cohort prefold (`B > 1`):
    /// `window` is the target residual `[B, W, 4*D]`, `rows` the accepted row
    /// index `[B]`, `headMixed` the head's mixed output at those rows
    /// `[B, 1, D]`. Returns `[B, 1, 4*D]`, or nil when the switch is off or
    /// the shapes do not match (the caller keeps its current residual).
    static func estimateRows(
        window: MLXArray, rows: MLXArray, headMixed: MLXArray, targetMixer: Qwen4ExpGatedResidual
    ) -> MLXArray? {
        guard
            cohortEnvEnabled
                || Qwen4ExpInlineMTPAssistant.secondDraftFloor(requests: rows.size) != nil,
            let strength = strength
        else { return nil }
        guard window.ndim == 3, window.dtype == .bfloat16,
            headMixed.ndim == 3, headMixed.dtype == .bfloat16,
            headMixed.dim(0) == window.dim(0), headMixed.dim(1) == 1,
            headMixed.dim(2) == targetMixer.hiddenSize,
            window.dim(2) == targetMixer.hcCount * targetMixer.hiddenSize,
            rows.ndim == 1, rows.dim(0) == window.dim(0)
        else { return nil }
        let batch = window.dim(0)
        let index = rows.asType(.int32).reshaped([batch, 1, 1])
        let last = takeAlong(window, index, axis: 1)
        let streams = [batch, targetMixer.hcCount, targetMixer.hiddenSize]
        let mixedLast = targetMixer.mix(last)
        let change = (headMixed.asType(.float32) - mixedLast.asType(.float32)) * strength
        let result = last.reshaped(streams).asType(.float32) + change
        return result.asType(.bfloat16).reshaped(last.shape)
    }

    private static let combine: @Sendable ([MLXArray]) -> [MLXArray] = {
        let scale = strength ?? 0
        return compile { args in
            let change = args[1].asType(.float32) - args[2].asType(.float32)
            return [(args[0].asType(.float32) + scale * change).asType(.bfloat16)]
        }
    }()
}
