// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Default-off command-buffer tuning for MiMo V2.6's CBv2 adapter. The parent
/// path has no decode command-buffer conformance, so MLX's per-device defaults
/// commit the decode step (about every 40 to 50 operations or 40 to 50 M input
/// elements; MoE expert banks cross the size bound every layer). Both switches
/// are unset by default and return nil, which leaves the parent path.
public enum MiMoV26DecodeCommandBuffers {
    /// `DARKBLOOM_MIMO_V26_DECODE_CB_OPS`: positive operations per command
    /// buffer for plain decode steps; unset or non-positive keeps the parent
    /// path (MLX's defaults). Read once per process.
    public static let decodeOperationsKey = "DARKBLOOM_MIMO_V26_DECODE_CB_OPS"
    /// `DARKBLOOM_MIMO_V26_MTP_CB_OPS`: positive operations per command buffer
    /// for MTP rounds (decode and verification rows); unset or non-positive
    /// keeps the parent path (MLX's defaults). Read once per process.
    public static let speculativeOperationsKey = "DARKBLOOM_MIMO_V26_MTP_CB_OPS"

    static func resolvedDecodeOperations(environment: [String: String]) -> Int? {
        FamilyInferenceTuning.commandBufferOperations(
            environment[decodeOperationsKey], parent: nil)
    }

    static func resolvedSpeculativeOperations(environment: [String: String]) -> Int? {
        FamilyInferenceTuning.commandBufferOperations(
            environment[speculativeOperationsKey], parent: nil)
    }

    public static let decodeOperations = resolvedDecodeOperations(
        environment: ProcessInfo.processInfo.environment)
    public static let speculativeOperations = resolvedSpeculativeOperations(
        environment: ProcessInfo.processInfo.environment)

    /// Limits plain decode steps take; nil keeps the parent path (MLX's
    /// defaults).
    public static let decodeLimits: GPU.CommandBufferLimits? = decodeOperations.map {
        GPU.CommandBufferLimits(
            operations: $0, megabytes: FamilyInferenceTuning.commandBufferInputMegabytes)
    }

    /// Limits MTP rounds take; nil keeps the parent path (MLX's defaults).
    public static let speculativeLimits: GPU.CommandBufferLimits? = speculativeOperations.map {
        GPU.CommandBufferLimits(
            operations: $0, megabytes: FamilyInferenceTuning.commandBufferInputMegabytes)
    }
}

extension MiMoV26CBv2Adapter: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        MiMoV26DecodeCommandBuffers.decodeLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        MiMoV26DecodeCommandBuffers.speculativeLimits
    }
}
