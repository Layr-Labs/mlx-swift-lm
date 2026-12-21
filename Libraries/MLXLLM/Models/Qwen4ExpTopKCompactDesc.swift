// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Opt-in descending-output variant of the compact top-512 kernel for the
/// parent (legacy) selector order: `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC=1`.
///
/// It runs the 256-thread coalesced stride-1 3-pass 11-bit radix source of
/// `qwen4IndexerTopKCompactKernel` (3 score-row reads on the common path
/// instead of the parent compact kernel's 4) and reverses its ascending
/// bitonic-sorted block IDs into the parent's strictly descending uint32
/// order. The selected set and `(key desc, index desc)` tie rule are the
/// same bit for bit.
///
/// Exact-`1` opt-in, default off; with the switch off, `v2: true`, or
/// `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0`, `Qwen4ExpNativeIndexer.topKIndices`
/// takes its parent kernel unchanged. Kill:
/// `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC=0`.
enum Qwen4ExpTopKCompactDesc {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC"
    static let threads = 256

    static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    /// Whether the legacy selector's top-512 launch takes the descending
    /// compact kernel: compact kernel on, parent (non-V2) order, at least 512
    /// blocks, and the exact-`1` switch.
    static func applies(
        columns: Int, v2: Bool, compact: Bool,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        !v2 && compact && columns >= 512 && isEnabled(environment: environment)
    }

    private static let outputAnchor =
        "    device uint* row_out = indices + size_t(row) * size_t(TOPK);\n"
        + "    row_out[tid] = sel_idx[tid];\n"
        + "    row_out[tid + uint(THREADS)] = sel_idx[tid + uint(THREADS)];"

    private static let reversedOutput =
        "    device uint* row_out = indices + size_t(row) * size_t(TOPK);\n"
        + "    row_out[tid] = sel_idx[uint(TOPK) - 1u - tid];\n"
        + "    row_out[tid + uint(THREADS)] = sel_idx[uint(TOPK) - 1u - (tid + uint(THREADS))];"

    private static let source: String = {
        precondition(
            Qwen4ExpIndexerTopKSources.compactV2.components(separatedBy: outputAnchor).count == 2,
            "Qwen4 compact descending top-k: the compact top-k source moved")
        return Qwen4ExpIndexerTopKSources.compactV2.replacingOccurrences(
            of: outputAnchor, with: reversedOutput)
    }()

    static let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_compact_desc",
        inputNames: ["scores"],
        outputNames: ["indices"],
        source: source,
        header: Qwen4ExpIndexerTopKSources.compactV2Header,
        ensureRowContiguous: true)
}

/// Launches the descending compact top-512 kernel (tests and benches).
enum Qwen4ExpTopKCompactDescInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    static func reset() { lock.withLock { calls = 0 } }
    static func record() { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }
}
