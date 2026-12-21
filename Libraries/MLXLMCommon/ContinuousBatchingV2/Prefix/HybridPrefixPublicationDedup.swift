import Foundation

/// Default-on: a resident publication whose token prefix and every checkpoint
/// position are already covered by a resident entry drops its duplicate copy
/// instead of allocating a second KV backing. Text and media scopes stay
/// separate because the scope includes the bound media identity.
///
/// `DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP`: `0`, `false`, `no` or `off` (trimmed,
/// any case) disable; unset, empty or any other value stays on. Read once per
/// process.
public enum CBv2HybridPrefixPublicationDedup {
    public static let environmentKey = "DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP"

    public static func parse(_ value: String?) -> Bool {
        guard let word = value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !word.isEmpty
        else { return true }
        return !["0", "false", "no", "off"].contains(word)
    }

    public static let current = parse(ProcessInfo.processInfo.environment[environmentKey])
}
