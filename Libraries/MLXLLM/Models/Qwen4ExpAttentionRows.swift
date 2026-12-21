// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Final prompt and one-layer assistant projection trims, after dadon's
// 0e323f43. Keep the token geometry of the cache, mixers and MoE unchanged.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Qwen4ExpAttentionRows {
    private static let quiet =
        !Qwen4ExpDecodeProfile.evaluatingHooksArmed && !Qwen4ExpDecodeProfile.coarseEnabled()
        && Qwen4ExpDecodeProfile.dumpDirectory == nil
        && Qwen4ExpDecodeProfile.dumpStagesPosition == nil && Qwen4ExpStageRepeat.spec == nil

    private static let promptEnabled =
        quiet && Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_LAST_LAYER_ATTN_TAIL")
        && Qwen4ExpLastLayerTail.enabledInProcess && Qwen4ExpPromptTailHead.enabledInProcess

    private static let assistantEnabled =
        quiet && Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_EARLY_OUTPUT_ROW")
        && Qwen4ExpMTPModule.selectRowBeforeMoEEnabled && !Qwen4ExpMTPDraftProfile.enabled
        && !Qwen4ExpInlineMTPAssistant.roundLog && !Qwen4ExpInlineMTPAssistant.forceDoubleForward

    // In quantized.cpp, NAX can split K when (N / 64) * ceil(M / 64) <= 128.
    // For N=8192 two 64-row tiles suffice to stay unsplit. For N=2048
    // we need five. In particular, o_proj at 128 rows would split four ways.
    static let queryRows = 128
    static let outputRows = 320

    private var stream: StreamOrDevice?
    private var trimQuery = false
    private var trimOutput = false
    private var assistantWidths = Set<Int>()

    private static func supported(_ linear: Linear, k: Int, n: Int) -> Bool {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bits == 8, q.groupSize == 64,
            q.bias == nil, q.globalScale == nil, let biases = q.biases
        else { return false }
        return q.weight.dtype == .uint32 && q.weight.shape == [n, k / 4]
            && q.scales.dtype == .bfloat16 && q.scales.shape == [n, k / 64]
            && biases.dtype == .bfloat16 && biases.shape == q.scales.shape
    }

    /// The discarded prefix stays in place for Q/K norm, RoPE, SDPA and all
    /// downstream reductions. No K, V, index, mask or offset is sliced.
    static func tail(_ x: MLXArray, rows: Int, project: (MLXArray) -> MLXArray) -> MLXArray {
        let start = x.dim(1) - rows
        let projected = project(x[0..., start..., 0...])
        return padded(projected, widths: [0, .init((start, 0)), 0])
    }

    func prompt(_ x: MLXArray, cache: any CBv2AttendingLayerCache, budget: Int)
        -> (query: Bool, output: Bool)
    {
        guard trimQuery || trimOutput, stream == StreamOrDevice.default,
            x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            x.dim(1) > Self.outputRows, x.dim(1) % 64 == 0,
            x.dim(1) < Qwen4ExpAffineQMM.q8Floor(), x.dim(1) <= budget,
            let paged = cache as? PagedLayerCache, paged.rows.count == 1,
            paged.kind.attention == .full, !paged.kind.isBidirectional,
            paged.acceptsPromptKVWithoutAttention, paged.offset >= 0,
            paged.offset <= budget - x.dim(1), CBv2CertifiedTokenRequest.current == nil,
            Qwen4ExpLastLayerTail.mixVerified
        else { return (false, false) }
        return (trimQuery, trimOutput)
    }

    func assistant(_ x: MLXArray, cache: any CBv2AttendingLayerCache) -> Bool {
        guard x.ndim == 3, assistantWidths.contains(x.dim(1)), x.dim(0) == 1,
            x.dtype == .bfloat16, x.dim(2) == 4096, stream == StreamOrDevice.default,
            let layer = cache as? CBv2LayerCache, layer.rows.count == 1,
            layer.rows[0] is CBv2FullSequenceKV, layer.kind.attention == .full,
            !layer.kind.isBidirectional, !layer.qwen4SerializesRectangularAttention,
            !layer.qwen4HasWriteFault, CBv2CertifiedTokenRequest.current == nil
        else { return false }
        return true
    }

    /// Called only on the last target bank or the single assistant bank,
    /// after weights have loaded. Each choice is checked and timed separately.
    static func prepare(_ attention: Qwen4ExpAttention, assistant: Bool) -> Self {
        var result = Self()
        guard assistant ? assistantEnabled : promptEnabled,
            Qwen4ExpAffineQMM.isEnabled(), Device.defaultDevice().deviceType == .gpu,
            attention.attentionHeads == 16,
            attention.kvHeads == 2, attention.headDim == 256,
            supported(attention.oProj, k: 4096, n: 2048)
        else { return result }
        result.stream = .default
        let output = { (x: MLXArray) in
            Qwen4ExpAffineQMM.apply(
                attention.oProj, x, tile: attention.tileOutProjection ? true : nil)
        }
        if assistant {
            guard attention.tileOutProjection, Qwen4ExpAffineQMV.isEnabled(),
                Qwen4ExpAffineQMM.q8Floor() > 4
            else { return result }
            for width in 2 ... 4 {
                if prefer("assistant o", width: width, k: 4096, keep: 1, project: output) {
                    result.assistantWidths.insert(width)
                }
            }
        } else {
            guard Qwen4ExpHCPrefillNax.available, Qwen4ExpLastLayerTail.mixVerified,
                Qwen4ExpLastLayerTail.rows(width: 512, batch: 1) == queryRows,
                Qwen4ExpAffineQMM.q8Floor() > 512, supported(attention.qProj, k: 2048, n: 8192)
            else { return result }
            result.trimQuery = prefer("prompt q", width: 512, k: 2048, keep: queryRows) {
                Qwen4ExpAffineQMM.apply(attention.qProj, $0)
            }
            result.trimOutput = prefer(
                "prompt o", width: 512, k: 4096, keep: outputRows, project: output)
        }
        return result
    }

    private static func prefer(
        _ label: String, width: Int, k: Int, keep: Int, project: (MLXArray) -> MLXArray
    ) -> Bool {
        (try? withError { fault -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var inputs = [(MLXArray, MLXArray)]()
            for i in 0 ..< max(3, keep == 1 ? width : 0) {
                let key = MLXRandom.key(UInt64(0x4154_5400 + width + k + i))
                let x = MLXRandom.normal([1, width, k], key: key).asType(.bfloat16)
                let row = MLXArray([Int32(i % width)])
                try fault.check()
                let reference = project(x)
                try fault.check()
                let a: MLXArray
                let b: MLXArray
                if keep == 1 {
                    a = take(reference, row, axis: 1)
                    b = project(take(x, row, axis: 1))
                } else {
                    a = reference[0..., (width - keep)..., 0...]
                    let candidate = tail(x, rows: keep, project: project)
                    try fault.check()
                    b = candidate[0..., (width - keep)..., 0...]
                }
                try fault.check()
                guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == a.dtype else {
                    return false
                }
                let same = all(a.view(dtype: .uint16) .== b.view(dtype: .uint16))
                try fault.check()
                try checkedEval(same)
                guard same.item(Bool.self) else { return false }
                inputs.append((x, row))
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "\(label) rows=\(width)->\(keep)", outputs: 1
            ) { alternative, i in
                let (x, row) = inputs[i]
                let y: MLXArray
                if keep == 1 {
                    y =
                        alternative
                        ? project(take(x, row, axis: 1)) : take(project(x), row, axis: 1)
                } else {
                    y = alternative ? tail(x, rows: keep, project: project) : project(x)
                }
                try fault.check()
                return [y]
            }
            try fault.check()
            return faster
        }) ?? false
    }
}
