// Copyright © 2026 Eigen Labs Inc.
//
// The Lightning MTP draft's token embedding in one launch (lit-fuse-003).
// `QuantizedEmbedding` runs `weight[x]`, `scales[x]`, `biases[x]` and then
// `dequantized`: four launches for one 2,048-wide row per draft step. This
// kernel reads the row's bytes, scale and bias in place and writes
// `scale * d + bias` per element: `affine_dequantize`'s 8-bit expression on
// the same bf16 operands, so the values are the same. A load-time probe
// compares it bit for bit with the module call before it is used.
// Kill switch: DARKBLOOM_QWEN4_MTP_EMBED_ROWS=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpEmbedRows: @unchecked Sendable {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_EMBED_ROWS"

    static let enabledByEnvironment: Bool = {
        guard let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }()

    private let lock = NSLock()
    /// The embedding (and its weight handle) the probe passed for, with its
    /// banks bound as leading-row views at their own addresses
    /// (`Qwen4ExpPLEShardGather.boundRows`), so a launch does not add the
    /// whole table to the command buffer's input bytes.
    private var checked: (ObjectIdentifier, UnsafeMutableRawPointer?, Bound)?

    struct Bound {
        let scalesHandle: UnsafeMutableRawPointer?
        let biasesHandle: UnsafeMutableRawPointer?
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
    }

    /// `embed(ids)` for `[B, T]` int ids, or nil where the probe has not
    /// passed for this embedding or its layout is not 8-bit affine bf16.
    func apply(_ embed: Embedding, _ ids: MLXArray) -> MLXArray? {
        guard ids.ndim == 2, ids.dim(1) <= 16,
            Self.enabledByEnvironment, let quantized = embed as? QuantizedEmbedding,
            let bound = lock.withLock({ () -> Bound? in
                guard let checked, checked.0 == ObjectIdentifier(quantized),
                    checked.1 == quantized.weight.ctx.ctx,
                    checked.2.scalesHandle == quantized.scales.ctx.ctx,
                    checked.2.biasesHandle == quantized.biases?.ctx.ctx
                else { return nil }
                return checked.2
            })
        else { return nil }
        return Self.launch(quantized, bound: bound, ids)
    }

    /// Load time: enable the launch only if it matches the module bit for bit
    /// on the first, a middle and the last vocabulary rows.
    @discardableResult
    func prepare(_ embed: Embedding) -> Bool {
        lock.withLock { checked = nil }
        guard Self.enabledByEnvironment, let quantized = embed as? QuantizedEmbedding
        else { return false }
        guard let biases = quantized.biases, quantized.weight.ndim == 2,
            quantized.scales.ndim == 2, biases.shape == quantized.scales.shape,
            quantized.scales.dim(0) == quantized.weight.dim(0),
            let weight = Qwen4ExpPLEShardGather.boundRows(quantized.weight),
            let scales = Qwen4ExpPLEShardGather.boundRows(quantized.scales),
            let boundBiases = Qwen4ExpPLEShardGather.boundRows(biases)
        else { return false }
        let bound = Bound(
            scalesHandle: quantized.scales.ctx.ctx, biasesHandle: biases.ctx.ctx,
            weight: weight, scales: scales, biases: boundBiases)
        let vocab = quantized.weight.dim(0)
        let ids = MLXArray([Int32(0), Int32(vocab / 2), Int32(vocab - 1)]).reshaped(1, 3)
        guard let candidate = Self.launch(quantized, bound: bound, ids) else { return false }
        let reference = quantized(ids)
        guard reference.shape == candidate.shape, reference.dtype == candidate.dtype else {
            return false
        }
        let same = all(reference.view(dtype: .uint16) .== candidate.view(dtype: .uint16))
            .item(Bool.self)
        if same {
            lock.withLock {
                checked = (ObjectIdentifier(quantized), quantized.weight.ctx.ctx, bound)
            }
        }
        return same
    }

    private struct LaunchKey: Hashable {
        let vocab: Int
        let width: Int
        let groups: Int
        let groupSize: Int
        let tokens: Int
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func launch(
        _ embed: QuantizedEmbedding, bound: Bound, _ ids: MLXArray
    ) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu, embed.mode == .affine,
            embed.bits == 8, embed.globalScale == nil, let biases = embed.biases,
            embed.scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            embed.weight.dtype == .uint32, embed.weight.ndim == 2,
            ids.ndim == 2, ids.size >= 1
        else { return nil }
        let words = embed.weight.dim(1)
        let width = words * 4
        let groups = embed.scales.dim(1)
        let vocab = embed.weight.dim(0)
        guard groups * embed.groupSize == width,
            biases.shape == embed.scales.shape
        else { return nil }
        let tokens = ids.size
        let flat = ids.reshaped(tokens).asType(.int32)
        let key = LaunchKey(
            vocab: vocab, width: width, groups: groups, groupSize: embed.groupSize, tokens: tokens)
        let prepared = launchLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = launchCache[key] { return cached }
            let built = kernel.prepare(
                template: [
                    ("VOCAB", vocab), ("T", DType.bfloat16),
                    ("WIDTH", width), ("GROUPS", groups),
                    ("GS", embed.groupSize),
                ],
                grid: (width, tokens, 1),
                threadGroup: (min(width, 256), 1, 1),
                outputShapes: [[tokens, width]],
                outputDTypes: [.bfloat16])
            if launchCache.count < 64 { launchCache[key] = built }
            return built
        }
        let out = prepared([flat, bound.weight, bound.scales, bound.biases])[0]
        return out.reshaped(ids.dim(0), ids.dim(1), width)
    }

    /// One thread per output element. MLX's 8-bit `affine_dequantize`:
    /// `uint8_t d = w[offset]; out = scale * d + bias`.
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_embed_rows_q8",
        inputNames: ["ids", "w", "scales", "biases"],
        outputNames: ["out"],
        source: """
                const uint e = thread_position_in_grid.x;
                const uint t = thread_position_in_grid.y;
                int64_t row = int64_t(ids[t]);
                if (row < 0) row += VOCAB;
                if (row < 0 || row >= VOCAB) {
                    out[int64_t(t) * WIDTH + e] = T(0);
                    return;
                }
                const device uint8_t* wb = (const device uint8_t*)w;
                const T scale = scales[row * GROUPS + e / GS];
                const T bias = biases[row * GROUPS + e / GS];
                uint8_t d = wb[row * WIDTH + e];
                out[int64_t(t) * WIDTH + e] = scale * d + bias;
            """,
        ensureRowContiguous: true)
}
