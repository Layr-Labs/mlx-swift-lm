// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Draft list size per draft depth, and exact rescoring of the best 4-bit
// candidates with the pinned head's own rows. Drafts only: the target
// verifies every draft, so committed tokens and target values are unchanged.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpDraftDepthList {
    private static func env(_ key: String) -> String? {
        ProcessInfo.processInfo.environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// `DARKBLOOM_QWEN4_MTP_LIST_ROWS=a,b,c`: leading 4-bit rows a draft list
    /// scores at drafts 1, 2 and 3 (multiples of 1,024). Default
    /// 49152 at every depth; a longer first list gained on our texts and lost on
    /// the judge.
    nonisolated(unsafe) static var rows: [Int] = {
        guard let raw = env("DARKBLOOM_QWEN4_MTP_LIST_ROWS") else { return [49_152, 49_152, 49_152] }
        let values = raw.split(separator: ",").compactMap { Int($0) }
        return values.count == 3 && values.allSatisfy({ $0 >= 1024 && $0 % 1024 == 0 }) ? values : []
    }()

    /// `DARKBLOOM_QWEN4_MTP_RESCORE_K=<k>`: the draft is the pinned head's
    /// exact argmax over the k best 4-bit candidates (default 0: off, the 4-bit
    /// argmax). The confidence the width gate reads stays the 4-bit one.
    /// `block`: instead the best 4-bit candidate of every 1,024-row block of
    /// the leading rows plus every listed id (no sort), then the exact argmax.
    /// Unset: `moeDefaultRescoreK` for `qwen4_moe` targets, 0 otherwise.
    nonisolated(unsafe) static var rescoreKOverride: Int? = {
        guard let raw = env("DARKBLOOM_QWEN4_MTP_RESCORE_K")?.lowercased() else { return nil }
        if raw == "block" { return blockMode }
        return Int(raw).map { max(0, min($0, 64)) } ?? 0
    }()
    static let blockMode = -1

    /// Exact rescoring of the best 4-bit candidates with the pinned head's
    /// own rows for `qwen4_moe` targets when the environment switch is unset.
    /// Drafts only: the target verifies every draft, so committed tokens and
    /// target values are unchanged.
    static let moeDefaultRescoreK: Int =
        Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_DRAFT_MOE_RESCORE_K16") ? 16 : 0

    static func resolvedRescoreK(modelType: String) -> Int {
        if let override = rescoreKOverride { return override }
        return modelType.hasPrefix("qwen4_moe") ? moeDefaultRescoreK : 0
    }

    /// `DARKBLOOM_QWEN4_MTP_RESCORE_DEPTHS=1,2`: the draft depths rescored
    /// (default all three).
    nonisolated(unsafe) static var rescoreDepths: Set<Int> = {
        guard let raw = env("DARKBLOOM_QWEN4_MTP_RESCORE_DEPTHS") else { return [1, 2, 3] }
        return Set(raw.split(separator: ",").compactMap { Int($0) })
    }()

    static func rescores(depth: Int, modelType: String) -> Int {
        rescoreDepths.contains(depth) ? resolvedRescoreK(modelType: modelType) : 0
    }

    /// `DARKBLOOM_QWEN4_MTP_LIST_IDS=<n>`: committed ids a list may carry
    /// past its leading rows (a multiple of 64, at least 64). Unset: 4,096, so
    /// a long prompt keeps a list sized to its ids instead of drafting from the
    /// head-row prefix; 64 with `DARKBLOOM_QWEN4_MTP_LIST_PRUNE` on (the pruned
    /// list keeps the fused one-block path). `64` restores the one-block cap.
    static let maximumIDsOverride: Int? = parsedMaximumIDs(env("DARKBLOOM_QWEN4_MTP_LIST_IDS"))
    static let defaultMaximumIDs = 4096
    static let prunedDefaultMaximumIDs = 64

    static func parsedMaximumIDs(_ raw: String?) -> Int? {
        raw.flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }.flatMap {
            $0 >= 64 && $0 % 64 == 0 ? $0 : nil
        }
    }

    static func resolvedMaximumIDs(override: Int?, pruned: Bool) -> Int {
        override ?? (pruned ? prunedDefaultMaximumIDs : defaultMaximumIDs)
    }

    static let maximumIDs: Int = resolvedMaximumIDs(
        override: maximumIDsOverride,
        pruned: Qwen4ExpInlineMTPAssistant.draftListPruneMode != .off)

    /// The rows a compact draft list carries past its leading rows for
    /// `distinct` listed ids (at most `maximumIDs`): whole 64-row blocks, the
    /// last id repeating.
    static func paddedRows(distinct: Int) -> Int {
        (max(0, distinct) + 63) / 64 * 64
    }

    static func leading(depth: Int, default fallback: Int) -> Int {
        guard rows.count == 3, (1 ... 3).contains(depth) else { return fallback }
        return rows[depth - 1]
    }

    // Witness: per depth, the leading rows used last and the steps rescored.
    private static let lock = NSLock()
    nonisolated(unsafe) private static var lastLeading = [0, 0, 0]
    nonisolated(unsafe) private static var rescored = [0, 0, 0]
    static func record(depth: Int, leading: Int, rescoredStep: Bool) {
        guard (1 ... 3).contains(depth) else { return }
        lock.withLock {
            lastLeading[depth - 1] = leading
            if rescoredStep { rescored[depth - 1] += 1 }
        }
    }
    public static func snapshot() -> (leading: [Int], rescored: [Int]) {
        lock.withLock { (lastLeading, rescored) }
    }
}

/// One draft list (leading rows plus committed ids past them) per leading size.
final class Qwen4ExpDraftListCache {
    var version = -1
    var prefix: (weight: MLXArray, scales: MLXArray, biases: MLXArray)?
    var rows: (weight: MLXArray, scales: MLXArray, biases: MLXArray, entries: MLXArray)?
    var columns: MLXArray?
    var distinctColumns = 0
    var exceededCap = false
    var listedIDs: [Int]?
}
