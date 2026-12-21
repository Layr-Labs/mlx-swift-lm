// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Command-buffer limits for plain decode steps (every row one token). MLX's
/// per-device defaults commit after 40 to 50 operations or once a buffer's
/// inputs pass a size bound that one projection's weight read already crosses,
/// so the CPU cannot encode ahead of the GPU. A decode step's temporaries are
/// small, so the scope commits by operation count only: the value Nemotron
/// Super and Flint use. Prefill chunks keep MLX's defaults. The partitioning
/// never changes a kernel or its arithmetic.
public enum MuseGlimmerDecodeCommandBuffers {
    /// The parent value: 100 operations per decode command buffer; the input
    /// bound (1 TiB) never triggers.
    public static let parentOperations = 100

    /// `DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS`: operations per command buffer
    /// for plain decode steps. A positive integer sets the limit; unset,
    /// unparseable, zero or negative keeps `parentOperations`. Read once per
    /// process.
    public static let decodeOperationsKey = "DARKBLOOM_MUSE_GLIMMER_DECODE_CB_OPS"
    /// `DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS`: positive operations per command
    /// buffer for speculative rounds. Unset or non-positive keeps the parent
    /// path, which gives speculative rounds no limits (MLX's defaults). Read
    /// once per process.
    public static let speculativeOperationsKey = "DARKBLOOM_MUSE_GLIMMER_MTP_CB_OPS"

    static func resolvedDecodeOperations(environment: [String: String]) -> Int? {
        FamilyInferenceTuning.commandBufferOperations(
            environment[decodeOperationsKey], parent: parentOperations)
    }

    static func resolvedSpeculativeOperations(environment: [String: String]) -> Int? {
        FamilyInferenceTuning.commandBufferOperations(
            environment[speculativeOperationsKey], parent: nil)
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

    /// Limits speculative rounds take; nil keeps the parent path (MLX's
    /// defaults).
    public static let speculativeLimits: GPU.CommandBufferLimits? = speculativeOperations.map {
        GPU.CommandBufferLimits(
            operations: $0, megabytes: FamilyInferenceTuning.commandBufferInputMegabytes)
    }
}

extension MuseGlimmerTextModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        MuseGlimmerDecodeCommandBuffers.decodeLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        MuseGlimmerDecodeCommandBuffers.speculativeLimits
    }
}
