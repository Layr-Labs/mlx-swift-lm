// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Default-OFF, exact-scope GQA 8 QSA half-warp and score-bank de-padding
/// (`DARKBLOOM_QWEN4_QSA_GQA8_DEPAD`, reviewed value `1` only). The parent
/// kernels pad the eight GQA 8 query rows to `H_PAD = 16` and run two warps
/// (`WM = 2`): warp 1 zeroes its queries, runs zero MMA and stores nothing.
/// Active, the same kernels run `H_PAD = 8`, `WM = 1`, `tgp_size = 32` and an
/// 8-row score bank. Only `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra
/// (`applegpu_g17d`) qualify; every other model, GPU name, architecture,
/// value or geometry runs the parent kernels byte for byte.
enum Qwen4ExpQSAGQA8Depad {
    static let key = Qwen4ExpProductionArms.qsaGQA8DepadKey
    static let qualifiedArchitecture = Qwen4ExpProductionArms.qualifiedArchitecture
    /// Tests only (nil: the running GPU).
    @TaskLocal static var architectureOverride: String?
    private static let runningArchitecture = GPU.deviceInfo().architecture
    static var currentArchitecture: String {
        architectureOverride ?? runningArchitecture
    }

    static func active(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        architecture: String = Qwen4ExpQSAGQA8Depad.currentArchitecture
    ) -> Bool {
        Qwen4ExpProductionArms.qsaGQA8DepadActive(
            environment: environment, modelType: modelType, gpu: gpu, architecture: architecture)
    }

    /// Exact geometry the de-padded kernels cover: GQA 8 (16 query heads over
    /// two KV heads) and head dimension 256.
    static func geometryGuard(gqa: Int, kvHeads: Int, headDim: Int) -> Bool {
        gqa == 8 && kvHeads == 2 && headDim == 256
    }

    /// Whether the helper prefix exposes the single `H_PAD`/`WM` definitions
    /// the rewrite requires. Checked once (no GPU work); a mismatch leaves
    /// every path on the parent geometry and parent kernels.
    static let steelPrefixRewrites: Bool = {
        let hPadLine = "constexpr int H_PAD = 16;"
        let warpsLine = "constexpr int WM = 2;"
        for qkOnly in [false, true] {
            let parent = qwen4SparseGQASteelPrefix(qkOnly: qkOnly, gqa: 8)
            guard parent.components(separatedBy: hPadLine).count == 2,
                parent.components(separatedBy: warpsLine).count == 2
            else { return false }
        }
        return true
    }()

    /// Active GQA 8 geometry only when the caller's gate is on and the prefix
    /// rewrite is available.
    static func enabled(gqa: Int, depad: Bool) -> Bool {
        depad && gqa == 8 && steelPrefixRewrites
    }

    static func geometryActive(gqa: Int, kvHeads: Int, headDim: Int, depad: Bool) -> Bool {
        enabled(gqa: gqa, depad: depad)
            && geometryGuard(gqa: gqa, kvHeads: kvHeads, headDim: headDim)
    }

    /// Padded query rows per key tile / warps: 8 / 1 only for active GQA 8;
    /// the parent 16 / 2 otherwise.
    static func hPad(gqa: Int, enabled: Bool) -> Int {
        enabled && gqa == 8 && steelPrefixRewrites ? 8 : 16
    }

    static func warps(gqa: Int, enabled: Bool) -> Int {
        hPad(gqa: gqa, enabled: enabled) / 8
    }

    /// The parent `qwen4SparseGQASteelPrefix` source with only its single
    /// `H_PAD` and `WM` definitions changed to 8 and 1 for active GQA 8. A
    /// missing or duplicated definition returns the parent prefix unchanged
    /// (never a partially rewritten source).
    static func steelPrefix(qkOnly: Bool, gqa: Int, depad: Bool) -> String {
        let parent = qwen4SparseGQASteelPrefix(qkOnly: qkOnly, gqa: gqa)
        guard depad, gqa == 8, steelPrefixRewrites else { return parent }
        let hPadLine = "constexpr int H_PAD = 16;"
        let warpsLine = "constexpr int WM = 2;"
        guard parent.components(separatedBy: hPadLine).count == 2,
            parent.components(separatedBy: warpsLine).count == 2
        else { return parent }
        return parent
            .replacingOccurrences(of: hPadLine, with: "constexpr int H_PAD = 8;")
            .replacingOccurrences(of: warpsLine, with: "constexpr int WM = 1;")
    }
}
