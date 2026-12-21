import Foundation

/// Omit indexer banks from ordinary evaluation roots only on explicit opt-in.
/// Accounting and the write fences for suspended prompts remain unchanged.
package enum Qwen4ExpQsaBankRoots: Sendable {
    package static let skipFlag = "DARKBLOOM_QWEN4_QSA_SKIP_BANK_ROOTS"

    package static func skip(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[skipFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return raw == "1" || raw == "true" || raw == "yes" || raw == "on"
    }
}
