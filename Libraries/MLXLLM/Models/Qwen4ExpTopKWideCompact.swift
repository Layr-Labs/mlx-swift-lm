// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Opt-in 1,024-thread register-cached variant of the parent (descending
/// order) top-512 kernel for rows of at most 8,192 blocks (32K tokens at
/// ratio 4): `DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT=1`.
///
/// It runs the coalesced stride-1 3-pass 11-bit radix of
/// `qwen4WideAscendingTopKSource` (the decode selector's kernel) on the
/// legacy selector's rows. The key is cached in registers for at most eight
/// blocks per thread, so a row is read once instead of the parent compact
/// kernel's four times. Its ascending bitonic sort writes the selected block
/// IDs reversed, preserving the parent kernel's strictly descending order,
/// selected set, and `(key desc, index desc)` tie rule bit for bit.
///
/// Exact-`1` opt-in, default off; with the switch off, or `columns > 8,192`,
/// or `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0`, `Qwen4ExpNativeIndexer
/// .topKIndices` takes its parent kernel unchanged. Kill:
/// `DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT=0`.
enum Qwen4ExpTopKWideCompact {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT"
    static let threads = 1_024
    static let maxCachedBlocks = 8_192

    static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    /// Whether the legacy selector's top-512 launch takes the wide compact
    /// kernel: compact kernel on, parent (non-V2) order, at most eight blocks
    /// per thread, and the exact-`1` switch.
    static func applies(
        columns: Int, v2: Bool, compact: Bool,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        !v2 && compact && columns <= maxCachedBlocks && isEnabled(environment: environment)
    }

    private static let outputAnchor =
        "        qsa_bitonic_sort_512_1024(sel_idx, tid);\n"
        + "        device int* row_out = indices + size_t(row) * size_t(TOPK);\n"
        + "        if (tid < uint(TOPK)) {\n"
        + "            row_out[tid] = int(sel_idx[tid]);\n"
        + "        }"

    private static let reversedOutput =
        "        qsa_bitonic_sort_512_1024(sel_idx, tid);\n"
        + "        device uint* row_out = indices + size_t(row) * size_t(TOPK);\n"
        + "        if (tid < uint(TOPK)) {\n"
        + "            row_out[tid] = sel_idx[uint(TOPK) - 1u - tid];\n"
        + "        }"

    private static let source: String = {
        precondition(
            qwen4WideAscendingTopKSource.components(separatedBy: outputAnchor).count == 2,
            "Qwen4 wide compact top-k: the wide top-k source moved")
        return qwen4WideAscendingTopKSource.replacingOccurrences(
            of: outputAnchor, with: reversedOutput)
    }()

    static let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_wide_compact_descending",
        inputNames: ["scores"],
        outputNames: ["indices"],
        source: source,
        header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
        ensureRowContiguous: true)
}

/// Launches the wide compact top-512 kernel (tests and benches).
enum Qwen4ExpTopKWideCompactInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    static func reset() { lock.withLock { calls = 0 } }
    static func record() { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }
}
