// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Command-buffer limits for GLM's plain decode steps and MTP rounds of
/// decode and verification rows (see `MLXLMCommon.CBv2DecodeCommandBufferLimitsProviding`).
/// MLX's defaults commit every 50 operations or 50 M distinct input elements.
/// A step's inputs include the expert banks and, for paged rows, each 64 MiB
/// KV segment the history reads, so decode committed after almost every MoE
/// layer and every few segment reads. These steps commit by operation count
/// only: weights and segments add no memory, and their temporaries are priced
/// by the step-scratch envelope. Prefill chunks, and MTP rounds that carry
/// one, keep the defaults. Results do not depend on the partitioning.
public enum GLM5NextDecodeCommandBuffers {
    /// Nemotron Super's measured value: 100 operations per command buffer; the
    /// input bound (1 TiB) never triggers.
    public static let parentOperations = 100

    /// `DARKBLOOM_GLM5NEXT_DECODE_CB_OPS`: operations per command buffer for
    /// plain decode steps. A positive integer sets the limit; unset,
    /// unparseable, zero or negative keeps `parentOperations`. Read once per
    /// process.
    public static let decodeOperationsKey = "DARKBLOOM_GLM5NEXT_DECODE_CB_OPS"
    /// `DARKBLOOM_GLM5NEXT_MTP_CB_OPS`: operations per command buffer for MTP
    /// rounds (decode and verification rows). A positive integer sets the
    /// limit; unset, unparseable, zero or negative keeps `parentOperations`.
    /// Read once per process.
    public static let speculativeOperationsKey = "DARKBLOOM_GLM5NEXT_MTP_CB_OPS"

    static func resolvedDecodeOperations(environment: [String: String]) -> Int? {
        FamilyInferenceTuning.commandBufferOperations(
            environment[decodeOperationsKey], parent: parentOperations)
    }

    static func resolvedSpeculativeOperations(environment: [String: String]) -> Int? {
        FamilyInferenceTuning.commandBufferOperations(
            environment[speculativeOperationsKey], parent: parentOperations)
    }

    public static let decodeOperations = resolvedDecodeOperations(
        environment: ProcessInfo.processInfo.environment)
    public static let speculativeOperations = resolvedSpeculativeOperations(
        environment: ProcessInfo.processInfo.environment)

    /// The parent limit, kept for callers that name it directly.
    public static let limits = GPU.CommandBufferLimits(
        operations: parentOperations, megabytes: FamilyInferenceTuning.commandBufferInputMegabytes)

    /// Limits plain decode steps take; nil leaves MLX's defaults.
    public static let decodeLimits: GPU.CommandBufferLimits? = decodeOperations.map {
        GPU.CommandBufferLimits(
            operations: $0, megabytes: FamilyInferenceTuning.commandBufferInputMegabytes)
    }

    /// Limits MTP rounds take; nil leaves MLX's defaults.
    public static let speculativeLimits: GPU.CommandBufferLimits? = speculativeOperations.map {
        GPU.CommandBufferLimits(
            operations: $0, megabytes: FamilyInferenceTuning.commandBufferInputMegabytes)
    }
}
