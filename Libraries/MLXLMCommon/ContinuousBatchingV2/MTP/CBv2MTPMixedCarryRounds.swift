import Foundation

/// Opt-in policy for a plan that mixes carry-ready rows with rows that must
/// seed. Without it, one carry-missing row forces the whole plan into one
/// synchronized seed step (`CBv2MTPRoundDriver.forceSynchronizedSeed`).
/// `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS=1/true/yes/on` keeps the selected
/// positive depth: carry-ready rows verify their round while carry-missing
/// rows decode as seeds in the same step. Every emitted token stays the
/// target's: rounds verify target-authoritatively and seeds are ordinary
/// hidden-returning decodes. Only which rows verify or seed changes.
/// Unset or any other value restores the parent path byte for byte.
enum CBv2MTPMixedCarryRounds {
    static let environmentKey = "DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS"

    static let envEnabled: Bool = parse(ProcessInfo.processInfo.environment[environmentKey])

    static func parse(_ raw: String?) -> Bool {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    /// Whether a positive-depth plan keeps its selected depth instead of
    /// forcing a synchronized seed. Only a genuinely mixed plan qualifies: at
    /// least one eligible row holds a valid carry (so it can round) and at
    /// least one lacks one (so it seeds). A plan where every eligible row
    /// lacks a carry keeps the parent seed plan; a plan where every eligible
    /// row holds one never enters the fallback.
    static func defersSynchronizedSeed(
        enabled: Bool, carryReadyRows: Int, carryMissingRows: Int
    ) -> Bool {
        enabled && carryReadyRows > 0 && carryMissingRows > 0
    }
}
