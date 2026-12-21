// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Command-buffer limits for Gemma 4's plain decode steps (every row one token)
/// and its MTP rounds whose rows each carry at most 8 tokens (decode and
/// verification rows, or a short prompt chunk; see
/// `MLXLMCommon.CBv2DecodeCommandBufferLimitsProviding`). MLX's defaults commit
/// every 40-50 operations or 40-50 M distinct input elements. A step's inputs
/// include the weights and each 64 MiB KV segment the history reads, so decode
/// committed many times per step, reached MLX's limit of ten command buffers in
/// flight, and waited inside evaluation instead of encoding ahead of the GPU.
/// These steps commit by operation count only: weights and segments add no
/// memory. Longer prefill chunks, and MTP rounds with a longer row, keep the
/// defaults. Results do not depend on the partitioning.
enum Gemma4DecodeCommandBuffers {
    /// `DARKBLOOM_GEMMA4_CB_OPS`: operations per command buffer for those
    /// steps and rounds. A whole number (surrounding whitespace ignored); 0 or
    /// less keeps MLX's defaults; unset or anything else is
    /// `defaultOperations`. Read once per process.
    static let operationsKey = "DARKBLOOM_GEMMA4_CB_OPS"

    /// Keep the parent limit until co-hosted Gemma runs qualify `DARKBLOOM_GEMMA4_CB_OPS=400`.
    static let defaultOperations = 100
    static let trialOperations = 400

    static let configuredOperations = operations(
        ProcessInfo.processInfo.environment[operationsKey])

    static func operations(_ raw: String?) -> Int? {
        guard let raw, let value = Int(raw.trimmingCharacters(in: .whitespaces)) else {
            return defaultOperations
        }
        return value > 0 ? value : nil
    }

    /// Limits for a raw `DARKBLOOM_GEMMA4_CB_OPS` value: nil when
    /// `operations(raw)` is nil, else that many operations per command buffer
    /// and the 1 TiB input bound (never triggers). Pure, so tests can check it
    /// without the environment read.
    static func limit(operations raw: String?) -> GPU.CommandBufferLimits? {
        guard let value = operations(raw) else { return nil }
        return GPU.CommandBufferLimits(operations: value, megabytes: 1 << 20)
    }

    private static let defaultLimit = GPU.CommandBufferLimits(
        operations: defaultOperations, megabytes: 1 << 20)

    /// `operations` per command buffer; the input bound (1 TiB) never
    /// triggers. With `configuredOperations` nil the steps keep MLX's
    /// defaults (`configuredLimits` is nil) and this keeps the default count.
    static func limits(for operations: Int) -> GPU.CommandBufferLimits {
        GPU.CommandBufferLimits(operations: operations, megabytes: 1 << 20)
    }

    static let limits = limits(for: configuredOperations ?? defaultOperations)

    /// The limits steps take: nil when `DARKBLOOM_GEMMA4_CB_OPS` is 0 or less.
    static let configuredLimits: GPU.CommandBufferLimits? =
        configuredOperations.flatMap { limit(operations: String($0)) }

    /// MTP rounds take `configuredLimits` unless
    /// `DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS` is set to something other than
    /// 1, true, yes or on.
    static let speculativeEnabled = speculativeEnabled(
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS"])

    static func speculativeEnabled(_ raw: String?) -> Bool {
        guard let raw else { return true }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }

    /// Tests only: replaces the environment's choice for MTP rounds (nil: the
    /// environment's). The engine reads it on its own queue at each round; a
    /// test sets it only while no engine runs, and test runs that read the
    /// environment's value must not run in parallel with it (CI runs shards
    /// with `--no-parallel`).
    nonisolated(unsafe) static var speculativeOverrideForTesting: Bool?
}

extension Gemma4TextModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        Gemma4DecodeCommandBuffers.configuredLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        let enabled =
            Gemma4DecodeCommandBuffers.speculativeOverrideForTesting
            ?? Gemma4DecodeCommandBuffers.speculativeEnabled
        return enabled ? Gemma4DecodeCommandBuffers.configuredLimits : nil
    }
}
