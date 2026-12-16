import Foundation

/// Opt-in prefix-cache behavior gates. Environment values are read once per
/// process; tests may override a gate explicitly and reset it afterwards.
public enum CBv2PrefixFeatureFlag: String, CaseIterable, Sendable {
    case mediaBlockKeys
    case sharedMediaPrefix
    case recurrentPromptEnd
    case requireTenantSalt
}

public enum CBv2PrefixFeatureFlags {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var overrides: [CBv2PrefixFeatureFlag: Bool] = [:]
    private static let environmentDefaults: [CBv2PrefixFeatureFlag: Bool] = [
        .mediaBlockKeys: CBv2BlockHasher.mediaBlockKeysEnabled(),
        .sharedMediaPrefix: CBv2Request.sharedMediaPrefixEnabled(),
        .recurrentPromptEnd: CBv2HybridPrefixCache.promptEndSubBlockEnabled(),
        .requireTenantSalt: CBv2Request.requireTenantSaltEnabled(),
    ]

    public static func isEnabled(_ flag: CBv2PrefixFeatureFlag) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return overrides[flag] ?? environmentDefaults[flag] ?? false
    }

    public static func setTestingOverride(_ flag: CBv2PrefixFeatureFlag, _ value: Bool?) {
        lock.lock()
        if let value {
            overrides[flag] = value
        } else {
            overrides.removeValue(forKey: flag)
        }
        lock.unlock()
    }

    public static func resetTestingOverrides() {
        lock.lock()
        overrides.removeAll()
        lock.unlock()
    }
}
