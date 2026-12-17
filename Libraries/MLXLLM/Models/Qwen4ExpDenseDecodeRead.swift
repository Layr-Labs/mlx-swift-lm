// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Qwen4 A3B dense decode reads: a one-request QSA window below the budget
/// (a decode token, or an MTP verify window on the causal vector call)
/// attends through `PagedLayerCache.qwen4AttendDense` instead of
/// `updateAndAttend`. It is the same sequence with one difference, the read:
/// the attended range is gathered with no zero-filled destination (the first
/// segment pass writes every column) and K and V are views of the one
/// gather instead of two copies. The same rows, completion witness and fence
/// publication; the same SDPA. BIT-IDENTICAL. Three fewer launches per QSA
/// layer. `qwen4_moe` by default; an on word extends it to Flash-Next;
/// `DARKBLOOM_QWEN4_DENSE_DECODE_READ=0` (also `false/no/off`, read once)
/// keeps `updateAndAttend`.
enum Qwen4ExpDenseDecodeRead {
    static let environmentKey = "DARKBLOOM_QWEN4_DENSE_DECODE_READ"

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
