// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon

/// `DARKBLOOM_GEMMA4_PARALLEL_ARGMAX`: the engine takes Gemma 4's argmaxes
/// (sampled draws, greedy rows beside sampled ones, MTP verify windows) and
/// decode/verify non-finite flags through `CBv2ParallelArgMax` (MLX's
/// comparator and the same flag, on many threadgroups a row) instead of MLX's
/// single-threadgroup reductions. The same tokens and flags. Unset or
/// anything other than `1`, `true`, `yes`, `on` keeps MLX's ops. Read once.
enum Gemma4ParallelArgMax {
    static let environmentKey = "DARKBLOOM_GEMMA4_PARALLEL_ARGMAX"

    static func enabled(environment: [String: String]) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    static let enabledInProcess = enabled(environment: ProcessInfo.processInfo.environment)

    /// Tests only: a task-scoped replacement for the environment's choice.
    @TaskLocal static var overrideForTesting: Bool?

    static var enabled: Bool { overrideForTesting ?? enabledInProcess }
}

extension Gemma4Model: CBv2ModelCapabilityProviding {
    public var cbv2Capabilities: CBv2ModelCapabilities { textModel.cbv2Capabilities }
}

extension Gemma4TextModel: CBv2ModelCapabilityProviding {
    public var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = CBv2ModelCapabilities.attentionOnly
        capabilities.parallelArgMaxSampling = Gemma4ParallelArgMax.enabled
        return capabilities
    }
}
