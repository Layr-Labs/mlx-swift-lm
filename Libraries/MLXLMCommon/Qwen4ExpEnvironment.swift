// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Process-wide snapshot of the environment for Qwen4 runtime flags.
//
// `ProcessInfo.processInfo.environment` rebuilds a ~60-entry dictionary on
// every access (~43 µs on the M3 Ultra). The Qwen4 hot path used it as a
// default argument on `Qwen4ExpActivation.keep`, `Qwen4ExpAffineQMM.apply`
// and the QSA / GDN / PLE kill-switch checks, which are called several
// hundred times per decode token — measured at ~40 ms of a 70 ms lazy graph
// build (`DARKBLOOM_QWEN4_DECODE_PROFILE=build`). All Qwen4 flags are fixed
// at launch, so one snapshot is exact. Tests keep passing `environment:`
// explicitly; `refresh()` exists for a caller that mutates the environment
// after first use.

import Foundation

public enum Qwen4ExpEnvironment: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var cached: [String: String]?

    /// The environment as of first access (or the last `refresh()`).
    public static var snapshot: [String: String] {
        modelSnapshot?.values ?? processSnapshot
    }

    // Cache hot dispatch choices once per model, with no process mutations.
    package final class ModelSnapshot: Sendable {
        fileprivate let values: [String: String]
        package let deferredState: Bool
        package let multirowDeferred: Bool

        package init(_ input: [String: String]) {
            let values = Qwen4ExpEnvironment.applyingGDNKill(input)
            self.values = values
            func word(_ name: String) -> String {
                values["DARKBLOOM_QWEN4_" + name]?.trimmingCharacters(in: .whitespacesAndNewlines)
                    .lowercased() ?? ""
            }
            deferredState = !["0", "false", "no", "off"].contains(word("GDN_DEFERRED_STATE"))
            multirowDeferred = ["1", "true", "yes", "on"].contains(word("GDN_MULTIROW_DEFERRED"))
        }
    }

    @TaskLocal package static var modelSnapshot: ModelSnapshot?

    // A rollback must also apply outside the model scope (including load-time
    // checks) and when a selector or chip guard declines profile additions.
    package static func applyingGDNKill(_ input: [String: String]) -> [String: String] {
        guard input["DARKBLOOM_QWEN4_KERNEL_PROFILE"] == "P3:gdn-off" else { return input }
        var values = input
        values["DARKBLOOM_QWEN4_GDN_DEFERRED_STATE"] = "0"
        values["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] = "0"
        return values
    }

    package static var processSnapshot: [String: String] {
        lock.lock()
        defer { lock.unlock() }
        if let cached { return cached }
        let fresh = applyingGDNKill(ProcessInfo.processInfo.environment)
        cached = fresh
        return fresh
    }

    /// Re-read the process environment on the next `snapshot` access.
    public static func refresh() {
        lock.lock()
        cached = nil
        lock.unlock()
    }
}
