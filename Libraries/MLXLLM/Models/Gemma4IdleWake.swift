// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon

/// Gemma 4's opt-in CBv2 idle wake (`CBv2IdleWakeModel`): an enqueue on an
/// idle loop starts a step at once and a truly idle loop backs its recheck
/// off (25 ms after 100 ms; 200 ms after 1 s with the long-backoff switch).
/// Scheduling only: every step computes what it computed.
///
/// All switches are off unless set to an on word (`1`, `true`, `yes`, `on`):
/// `DARKBLOOM_GEMMA4_IDLE_WAKE` turns on the kick and 25 ms stage;
/// `DARKBLOOM_GEMMA4_IDLE_WAKE_LONG_BACKOFF` and
/// `DARKBLOOM_GEMMA4_IDLE_WAKE_COALESCE` extend it (the latter sharing
/// Qwen4's 0.4 ms quiet window / 1.5 ms cap burst coalescing).
enum Gemma4IdleWake {
    static let environmentKey = "DARKBLOOM_GEMMA4_IDLE_WAKE"
    static let longBackoffKey = "DARKBLOOM_GEMMA4_IDLE_WAKE_LONG_BACKOFF"
    static let coalesceKey = "DARKBLOOM_GEMMA4_IDLE_WAKE_COALESCE"

    static func isOn(_ raw: String?) -> Bool {
        guard
            let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(value)
    }

    static func applies(
        modelType: String?, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("gemma4") else { return false }
        return isOn(environment[environmentKey])
    }

    static func longBackoff(
        modelType: String?, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        applies(modelType: modelType, environment: environment)
            && isOn(environment[longBackoffKey])
    }

    static func coalesce(
        modelType: String?, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        applies(modelType: modelType, environment: environment)
            && isOn(environment[coalesceKey])
    }

    /// Tests only: task-scoped replacements for the environment's choices.
    @TaskLocal static var overrideForTesting: Bool?
    @TaskLocal static var longBackoffOverrideForTesting: Bool?
    @TaskLocal static var coalesceOverrideForTesting: Bool?

    static var enabled: Bool { overrideForTesting ?? applies(modelType: "gemma4_text") }
    static var longBackoffEnabled: Bool {
        guard enabled else { return false }
        return longBackoffOverrideForTesting
            ?? isOn(ProcessInfo.processInfo.environment[longBackoffKey])
    }
    static var coalesceEnabled: Bool {
        guard enabled else { return false }
        return coalesceOverrideForTesting
            ?? isOn(ProcessInfo.processInfo.environment[coalesceKey])
    }
}

extension Gemma4Model: CBv2IdleWakeModel {
    public var cbv2WakesIdleEngine: Bool { textModel.cbv2WakesIdleEngine }
    public var cbv2IdleWakeLongBackoff: Bool { textModel.cbv2IdleWakeLongBackoff }
    public var cbv2IdleWakeCoalesce: Bool { textModel.cbv2IdleWakeCoalesce }
}

extension Gemma4TextModel: CBv2IdleWakeModel {
    public var cbv2WakesIdleEngine: Bool { Gemma4IdleWake.enabled }
    public var cbv2IdleWakeLongBackoff: Bool { Gemma4IdleWake.longBackoffEnabled }
    public var cbv2IdleWakeCoalesce: Bool { Gemma4IdleWake.coalesceEnabled }
}
