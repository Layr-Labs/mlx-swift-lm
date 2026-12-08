// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Qwen4 A3B asynchronous indexer release: the paged caches Qwen4's attention
/// writes its QSA index side-state to are marked `qwen4AsyncIndexerRelease`, so
/// clearing that side-state (the engine's idle branch unbinding a finished row,
/// a batch scope ending) drops the arrays on a utility queue
/// (`CBv2Qwen4IndexerRelease`) instead of the engine queue. A long row's
/// side-state took ~13 ms to free there, and the next request's enqueue waited
/// behind it (QUAL / PROVIDER's case (A)). Frees only: every step computes what
/// it did, so tokens are identical. `qwen4_moe` by default; an on word extends it
/// to Flash-Next; `DARKBLOOM_QWEN4_ASYNC_INDEXER_RELEASE=0` (also
/// `false/no/off`, read once) keeps the frees on the caller's queue.
enum Qwen4ExpAsyncIndexerRelease {
    static let environmentKey = "DARKBLOOM_QWEN4_ASYNC_INDEXER_RELEASE"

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
