// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Release builds refuse the Qwen4 opt-ins that change the rounding.

import Foundation
import os

/// Qwen4 opt-ins whose output is not bit-identical to the default path:
/// `DARKBLOOM_QWEN4_QSA_NAX`, `DARKBLOOM_QWEN4_QSA_INDEXER_NAX` and
/// `DARKBLOOM_QWEN4_GDN_PIPELINED`. Debug builds, and builds compiled with
/// `-DDARKBLOOM_QWEN4_ALLOW_INEXACT`, honour them. A release build refuses
/// them (one log line per refused flag), so it serves the exact path
/// whatever the environment sets.
package enum Qwen4ExpInexactOptIn: Sendable {
    package static var honoredInThisBuild: Bool {
        #if DEBUG || DARKBLOOM_QWEN4_ALLOW_INEXACT
        return true
        #else
        return false
        #endif
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var refused: Set<String> = []
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4InexactOptIn")

    /// Whether `flag` is on ("1", "true", "yes" or "on") and this build
    /// honours it.
    package static func isEnabled(_ flag: String, environment: [String: String]) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ["1", "true", "yes", "on"].contains(raw ?? "") else { return false }
        if honoredInThisBuild { return true }
        if lock.withLock({ refused.insert(flag).inserted }) {
            logger.notice(
                "\(flag, privacy: .public)=1 refused: not bit-exact; release builds honour it only with -DDARKBLOOM_QWEN4_ALLOW_INEXACT"
            )
        }
        return false
    }
}
