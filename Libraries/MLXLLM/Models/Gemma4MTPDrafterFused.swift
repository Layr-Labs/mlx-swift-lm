// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Gemma 4's MTP assistant drafter runs its dense layers through the legacy
// `Gemma4DecoderLayer` path. That path never takes the fused norm chains in
// `Gemma4FusedNorms`, so every draft step launches the post-attention norm,
// residual add, feed-forward input norm, post-feed-forward norm, residual add,
// layer scalar and next-layer input norm as separate dispatches. This helper
// runs the drafter's dense shared-KV layers through `forwardFusedNorms`, folding
// the final norm into the last layer, and returns the post-norm hidden state.
// Outputs keep the parent's bits: the kernels are the same exact ones
// `Gemma4FusedNorms` uses and its readiness check still runs per (width, dtype).
// Opt in with `DARKBLOOM_GEMMA4_MTP_DRAFTER_FUSED=1` (exact `1` only).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Gemma4MTPDrafterFused {
    static let environmentKey = "DARKBLOOM_GEMMA4_MTP_DRAFTER_FUSED"

    static func enabled(_ raw: String?) -> Bool {
        raw == "1"
    }

    static let enabledByEnvironment: Bool = enabled(
        ProcessInfo.processInfo.environment[environmentKey])

    /// Tests only: replaces the environment's choice (nil: the environment's).
    @TaskLocal static var enabledOverride: Bool?

    /// Tests only: reports whether a forward took the fused chain.
    @TaskLocal static var observerForTesting: (@Sendable (Bool) -> Void)?

    static var isEnabled: Bool {
        enabledOverride ?? enabledByEnvironment
    }

    /// The post-norm hidden state when the drafter's layers qualify for the
    /// fused norm chains, or nil where the switch, guards, or readiness checks
    /// decline (the caller then runs its unchanged layer loop and model norm).
    static func forward(
        _ projected: MLXArray, sharedKV: Gemma4SharedKV,
        positionOffset: Gemma4.PositionOffset, masks: Gemma4DrafterMasks,
        model: Gemma4TextModelInner, textConfig: Gemma4TextConfiguration
    ) -> MLXArray? {
        guard isEnabled else { return nil }
        return Gemma4FusedNorms.$enabledOverride.withValue(true) {
            guard
                supportsUnlocked(
                    projected, model: model, textConfig: textConfig)
            else {
                observerForTesting?(false)
                return nil
            }
            var h = projected
            var pending: MLXArray? = nil
            let layers = model.layers
            for (index, layer) in layers.enumerated() {
                let layerType = textConfig.layerTypes[index]
                let (kv, mask) =
                    layerType == "full_attention"
                    ? (sharedKV.fullAttention, masks.full)
                    : (sharedKV.slidingAttention, masks.sliding)
                let isLast = index == layers.count - 1
                let nextNorm: MLXArray =
                    isLast ? model.norm.weight : layers[index + 1].inputLayernorm.weight
                let (out, _, _, next) = layer.forwardFusedNorms(
                    h, normalizedInput: pending, nextNorm: nextNorm, mask: mask,
                    cache: nil,
                    sharedKV: .regular(keys: kv.0, values: kv.1),
                    positionOffset: positionOffset, v2SharedSource: nil,
                    useLastQueryPrefill: false, isExpertPrefill: false)
                h = out
                guard let next else {
                    observerForTesting?(false)
                    return nil
                }
                pending = next
            }
            observerForTesting?(true)
            return pending
        }
    }

    /// Pure dispatch-eligibility seam, also used by tests: only dense,
    /// non-training shared-KV drafter layers in decode-shaped rows, with plain
    /// RMSNorm weights and layer scalars in the activation dtype, and every
    /// `Gemma4FusedNorms` readiness check passing.
    static func supports(
        _ projected: MLXArray, model: Gemma4TextModelInner,
        textConfig: Gemma4TextConfiguration
    ) -> Bool {
        guard isEnabled else { return false }
        return Gemma4FusedNorms.$enabledOverride.withValue(true) {
            supportsUnlocked(projected, model: model, textConfig: textConfig)
        }
    }

    private static func supportsUnlocked(
        _ projected: MLXArray, model: Gemma4TextModelInner,
        textConfig: Gemma4TextConfiguration
    ) -> Bool {
        let layers = model.layers
        let finalNorm = model.norm
        let layerTypes = textConfig.layerTypes
        guard !model.training, !finalNorm.training,
            !layers.isEmpty, layerTypes.count == layers.count,
            projected.ndim == 3, projected.dim(0) > 0,
            projected.dim(1) >= 1,
            projected.dim(1) <= Gemma4DecoderLayer.fusedNormsMaximumWidth,
            type(of: finalNorm) == RMSNorm.self,
            finalNorm.eps == textConfig.rmsNormEps,
            finalNorm.weight.dtype == projected.dtype,
            finalNorm.weight.ndim == 1,
            finalNorm.weight.dim(0) == projected.dim(-1)
        else { return false }
        for (index, layer) in layers.enumerated() {
            let layerType = layerTypes[index]
            guard layerType == "full_attention" || layerType == "sliding_attention",
                !layer.isMoE, layer.selfAttn.usesSharedKV,
                layer.supportsFusedNorms(projected, outputTailRows: nil)
            else { return false }
        }
        return true
    }
}
