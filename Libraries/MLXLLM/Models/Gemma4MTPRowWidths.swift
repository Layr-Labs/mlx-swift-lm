// Copyright © 2026 Eigen Labs.

import Foundation

/// `DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS`: a multi-row Gemma 4 MTP verification
/// round commits each row's own accepted prefix instead of cutting every row
/// to the shortest row's emitted count. The target tokens are unchanged;
/// one row rejecting an early draft no longer holds back the other rows.
/// Unset or anything other than `1`, `true`, `yes`, `on` keeps the common
/// width. Read once per process.
enum Gemma4MTPRowWidths {
    static let environmentKey = "DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS"

    static func enabled(environment: [String: String]) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    static let enabledInProcess = enabled(environment: ProcessInfo.processInfo.environment)

    /// Tests only: replaces the environment's choice. Set it only while no
    /// engine runs, and do not run tests reading the environment in parallel.
    nonisolated(unsafe) static var overrideForTesting: Bool?

    static var enabled: Bool { overrideForTesting ?? enabledInProcess }
}
