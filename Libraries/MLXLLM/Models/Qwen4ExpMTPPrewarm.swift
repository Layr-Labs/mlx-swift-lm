// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Load-time row-width prewarm policy for the Qwen4 MTP verify envelope.
//
// The audited 3-concurrent 300K verify cell runs at B=3 rows with width 2
// (6 token rows), inside the envelope `width <= 6` and
// `decodeRows * width <= 16` (the fused MoE decode folds and TileQMV limit).
// The load-time warm-ups predate that envelope: they cover widths 1...4 and,
// for hyper-connections, only (1,1), (1,2), (2,1) and (2,2). This file is the
// pure shape table for the opt-in extension; when the switch is off none of
// it runs and the parent warm-up calls are unchanged.
//
// Default OFF. `DARKBLOOM_QWEN4_MTP_PREWARM_ENVELOPE` on word
// (`1`/`true`/`yes`/`on`, trimmed, case-insensitive) on a verified M5 Ultra
// (`applegpu_g17d`) exact multirow `qwen4_moe` target warms the extra shapes
// the envelope permits: target GDN (B=1...4, steps 1...width), PLE, MoE,
// hyper-connections (solo and folded windows), `CBv2TopTwo`, and the MTP
// module forward plus cohort acceptance selection. Warm-up only: every draft
// and verify value is unchanged.

import Foundation
import MLXLMCommon

public enum Qwen4ExpMTPPrewarm: Sendable {
    public static let environmentKey = "DARKBLOOM_QWEN4_MTP_PREWARM_ENVELOPE"
    /// `Qwen4ExpBatchedSparseQSA.batches(width:verify:)` caps batched sparse
    /// verify at 6 query rows.
    public static let maxVerifyWidth = 6
    /// `Qwen4ExpMoEDecodeFolds.multirowRows` / `Qwen4ExpTileQMV.maxRows`.
    public static let maxVerifyTokenRows = 16
    /// The parent warm-ups cover widths 1...4 at each decode-row count.
    public static let parentMaxWidth = 4

    public struct Shape: Hashable, Sendable {
        public let rows: Int
        public let width: Int

        public var tokenRows: Int { rows * width }
    }

    /// Whether the switch is on for this process: model type, verified
    /// architecture and the environment's on word all have to agree.
    public static func applies(
        modelType: String?,
        architectureVerified: @autoclosure () -> Bool,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_moe") else { return false }
        let raw = environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ["1", "true", "yes", "on"].contains(raw ?? "") else { return false }
        // The architecture query is lazy: with the switch off it never runs.
        return architectureVerified()
    }

    /// Verify widths 1...`min(6, 16 / decodeRows)` for a decode-row count:
    /// the W15-07 cohort verify envelope `depth + 1`. Empty past 16 rows,
    /// where no width fits the 16-token-row cliff.
    public static func widths(decodeRows: Int) -> [Int] {
        guard decodeRows > 0, decodeRows <= maxVerifyTokenRows else { return [] }
        let width = min(maxVerifyWidth, maxVerifyTokenRows / decodeRows)
        guard width > 0 else { return [] }
        return Array(1...width)
    }

    /// Every `(rows, width)` pair in the envelope for cohorts 1...`cohortRows`.
    public static func shapes(cohortRows: Int) -> [Shape] {
        guard cohortRows > 0 else { return [] }
        return (1...cohortRows).flatMap { rows in
            widths(decodeRows: rows).map { Shape(rows: rows, width: $0) }
        }
    }

    /// Folded hyper-connection token counts (`rows * width`) the envelope
    /// reaches; `Qwen4ExpHCFused.plan` folded windows accept up to
    /// `Qwen4ExpHCHybrid.maxFoldedTokens`.
    public static func foldedTokenRows(cohortRows: Int) -> [Int] {
        Array(Set(shapes(cohortRows: cohortRows).map(\.tokenRows))).sorted()
    }

    /// Shapes with widths 5 and 6: the extra MoE, PLE and MTP module windows.
    public static func extendedWidthShapes(cohortRows: Int) -> [Shape] {
        shapes(cohortRows: cohortRows).filter { $0.width > parentMaxWidth }
    }

    /// Shapes with a width above 4 for one decode-row count.
    public static func extraWidths(decodeRows: Int) -> [Int] {
        widths(decodeRows: decodeRows).filter { $0 > parentMaxWidth }
    }

    /// Hyper-connection shapes the parent does not warm: everything outside
    /// `(1,1)`, `(1,2)`, `(2,1)`, `(2,2)`.
    public static func extraHyperConnectionShapes(cohortRows: Int) -> [Shape] {
        shapes(cohortRows: cohortRows).filter { !($0.rows <= 2 && $0.width <= 2) }
    }

    /// GDN fused-step shapes the parent does not warm: everything outside
    /// batch 1...2 x steps 1...4.
    public static func extraGDNShapes(cohortRows: Int) -> [Shape] {
        shapes(cohortRows: cohortRows).filter { !($0.rows <= 2 && $0.width <= parentMaxWidth) }
    }

    /// `CBv2TopTwo` batches the parent does not warm: the parent covers only
    /// 1 and 2.
    public static func extraTopTwoBatches(cohortRows: Int) -> [Int] {
        guard cohortRows > 2 else { return [] }
        return Array(3...cohortRows)
    }

    /// Fixed-cardinality log summary for the load-time activation line.
    public static func summary(cohortRows: Int) -> String {
        guard cohortRows > 0 else { return "rows=none widths=none shapes=0" }
        let widths = (1...cohortRows)
            .map { String(nextWidth(decodeRows: $0)) }
            .joined(separator: ",")
        return "rows=1...\(cohortRows) widths=\(widths) shapes=\(shapes(cohortRows: cohortRows).count)"
    }

    private static func nextWidth(decodeRows: Int) -> Int {
        widths(decodeRows: decodeRows).last ?? 0
    }
}

/// Activation counter for the opt-in envelope prewarm (tests and diagnostics).
/// Each record counts one warmed shape of a fixed subsystem.
public enum Qwen4ExpMTPPrewarmInvocation: Sendable {
    public enum Function: String, CaseIterable, Sendable {
        case targetGDN = "target.gdn"
        case targetPLE = "target.ple"
        case targetHyperConnection = "target.hc"
        case targetMoE = "target.moe"
        case targetTopTwo = "target.top_two"
        case mtpModule = "mtp.module"
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts: [Function: Int] = [:]

    static func record(_ function: Function, shapes: Int = 1) {
        guard shapes > 0 else { return }
        lock.withLock { counts[function, default: 0] += shapes }
    }

    public static func snapshot() -> [String: Int] {
        lock.withLock {
            Dictionary(
                uniqueKeysWithValues: counts.map { ($0.key.rawValue, $0.value) })
        }
    }

    static func reset() {
        lock.withLock { counts = [:] }
    }
}
