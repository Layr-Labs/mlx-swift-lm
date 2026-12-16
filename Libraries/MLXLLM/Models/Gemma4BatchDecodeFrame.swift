// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// `DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE`: runs ordinary CBv2 decode
/// forwards (`tokens [B, 1]`, `B` in 2...8) inside `Gemma4BatchDecodeScope`,
/// so every row keeps its singleton projection arithmetic and the rows share
/// each dispatch. Unset or anything other than `1`, `true`, `yes`, `on` keeps
/// the parent path and runs none of this scope. Read once per process.
enum Gemma4BatchDecodeFrame {
    static let environmentKey = "DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE"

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

extension Gemma4Model: CBv2BatchDecodeFrameModel {
    public func cbv2BatchDecodeFrame<R>(tokens: MLXArray, _ body: () throws -> R) rethrows -> R {
        try textModel.cbv2BatchDecodeFrame(tokens: tokens, body)
    }
}

extension Gemma4TextModel: CBv2BatchDecodeFrameModel {
    public func cbv2BatchDecodeFrame<R>(tokens: MLXArray, _ body: () throws -> R) rethrows -> R {
        guard Gemma4BatchDecodeFrame.enabled else { return try body() }
        return try Gemma4BatchDecodeScope.withDecodeFrame(tokens: tokens, enabled: true) {
            try body()
        }
    }
}
