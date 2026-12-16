// CBv2PackedPrefillBatching.swift
//
// Opt-in grouping rule for packed prompt prefill (`EngineLoopV2.executeMixed`):
// equal-length prompt chunks may run in one rectangular `[B, L]` forward even
// when only some of them sample this step.

import Foundation

public enum CBv2PackedPrefillBatching {
    public static let mixedSampleFlag = "DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE"

    /// `1`, `true`, `yes` or `on` (trimmed, any case) turns mixed-sample
    /// packing on; unset or any other value leaves it off. Read once per
    /// process.
    public static let configuredMixesSamples = mixesSamples(
        environment: ProcessInfo.processInfo.environment)

    static func mixesSamples(environment: [String: String]) -> Bool {
        guard let raw = environment[mixedSampleFlag] else { return false }
        return ["1", "true", "yes", "on"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }
}
