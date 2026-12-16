import Foundation

/// Opt-in: a resident publication whose token prefix and every checkpoint
/// position are already covered by a resident entry drops its duplicate copy
/// instead of allocating a second KV backing. Text and media scopes stay
/// separate because the scope includes the bound media identity.
///
/// `DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP`: `1`, `true`, `yes` or `on` (trimmed,
/// any case) enable; unset, empty or anything else stays off. Read once per
/// process.
public enum CBv2HybridPrefixPublicationDedup {
    public static let environmentKey = "DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP"

    public static func parse(_ value: String?) -> Bool {
        guard let word = value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !word.isEmpty
        else { return false }
        return ["1", "true", "yes", "on"].contains(word)
    }

    public static let current = parse(ProcessInfo.processInfo.environment[environmentKey])
}
