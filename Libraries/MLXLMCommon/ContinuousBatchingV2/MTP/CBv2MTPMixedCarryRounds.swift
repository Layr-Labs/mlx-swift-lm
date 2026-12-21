import Foundation

/// Default-on `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS` (0/false/no/off disables):
/// a positive-depth plan with both carry-ready and carry-missing rows keeps
/// its depth instead of forcing a synchronized seed of every row.
enum CBv2MTPMixedCarryRounds {
    static let environmentKey = "DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS"

    static let envEnabled: Bool = parse(ProcessInfo.processInfo.environment[environmentKey])

    static func parse(_ raw: String?) -> Bool {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "false", "no", "off"].contains(raw)
    }

    static func defersSynchronizedSeed(
        enabled: Bool, carryReadyRows: Int, carryMissingRows: Int
    ) -> Bool {
        enabled && carryReadyRows > 0 && carryMissingRows > 0
    }

    /// Under the opt-in, a mixed verify+seed step is not a pure verify round
    /// cost sample; the parent predicate is unchanged when off.
    static func costEligible(
        parentEligible: Bool, enabled: Bool, hasVerify: Bool, hasSeedRows: Bool
    ) -> Bool {
        parentEligible && !(enabled && hasVerify && hasSeedRows)
    }
}
