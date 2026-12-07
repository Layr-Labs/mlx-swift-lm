// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Qwen4 A3B dense multirow rows: the bank call of an exact multirow decode
/// step (two or more rows below the QSA budget, one token each) attends through
/// `PagedLayerCache.qwen4AttendRowsDense` instead of `updateAndAttend`. It is
/// the same sequence with one difference, the transfers: every row's new
/// column is written, and every row's range read, in one launch per segment
/// binding batch (`PagedBoundRowsTransfer`), where today's shared row
/// transfers launch once per segment the rows touch and copy the transposed
/// K/V for every write launch. The same slots, bytes, zero tail, completion
/// witness and fence publication; the same rows SDPA. BIT-IDENTICAL.
/// `qwen4_moe` by default; an on word extends it to Flash-Next;
/// `DARKBLOOM_QWEN4_DENSE_ROWS_READ=0` (also `false/no/off`, read once) keeps
/// `updateAndAttend`.
enum Qwen4ExpDenseRowsRead {
    static let environmentKey = "DARKBLOOM_QWEN4_DENSE_ROWS_READ"

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride && modelType.hasPrefix("qwen4_moe") }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }
}
