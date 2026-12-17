// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Whether calls in the Qwen XML dialect (`<function=…><parameter=…>`: Qwen 3.5
/// and later, Qwen4, Nemotron, and cross-dialect recovery) keep their arguments
/// in the order the model wrote them.
///
/// On (the default), `QwenXMLPayloadScanner.Payload.toolCall` builds
/// `ToolCall.Function(name:argumentPairs:)`, so `encodedArguments(using:)`, the
/// streamed argument fragments and the history the call is replayed into all
/// carry generation order. `DARKBLOOM_TOOL_ARGUMENT_ORDER=0` (or `false`, `no`,
/// `off`; read once per process) builds the dictionary instead, and the members
/// leave key-sorted as before. Output only: tokens, drafts and caches are the
/// same either way.
public enum ToolArgumentOrder {
    public static let environmentKey = "DARKBLOOM_TOOL_ARGUMENT_ORDER"

    /// The process's setting.
    public static let enabledInProcess = enabled(in: ProcessInfo.processInfo.environment)

    static func enabled(in environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the process's setting).
    @TaskLocal static var override: Bool?

    static var isEnabled: Bool { override ?? enabledInProcess }
}
