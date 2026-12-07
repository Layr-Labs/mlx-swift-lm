// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Command-buffer limits for the native Qwen4 stack's plain decode steps and
/// short MTP rounds (see `MLXLMCommon.CBv2DecodeCommandBufferLimitsProviding`).
///
/// MLX's defaults commit after 40-50 kernel dispatches or 40-50 MB of distinct
/// inputs. A Qwen4 layer's routed expert banks exceed that on every MoE
/// projection (the 35B-A3B fused 4-bit gate/up bank alone is about 270 MB; the
/// Flash-Next banks are larger), so a decode step committed after almost every
/// expert projection and waited on MLX's ten command buffers in flight instead
/// of encoding ahead of the GPU. These steps commit by dispatch count only:
/// weights and KV segments add no memory. Prefill chunks keep MLX's defaults.
/// Results do not depend on the partitioning (each dispatch encodes the same
/// kernel with the same inputs; only the commit boundaries move).
enum Qwen4ExpDecodeCommandBuffers {
    static let decodeKey = "DARKBLOOM_QWEN4_DECODE_CB_OPS"
    static let mtpKey = "DARKBLOOM_QWEN4_MTP_CB_OPS"

    /// Dispatches per command buffer unless overridden: Inkling2's measured
    /// value for a hybrid model whose expert banks pass MLX's input bound.
    static let defaultOperations = 400

    /// A whole number of operations; 0 or less is nil (MLX's defaults); unset
    /// or anything else is `defaultOperations`.
    static func operations(_ raw: String?) -> Int? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw)
        else { return defaultOperations }
        return value > 0 ? value : nil
    }

    static func limits(_ raw: String?) -> GPU.CommandBufferLimits? {
        operations(raw).map { GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20) }
    }

    /// Read once per process. `DARKBLOOM_QWEN4_DECODE_CB_OPS=0` restores MLX's
    /// defaults for plain decode; `DARKBLOOM_QWEN4_MTP_CB_OPS=0` for MTP rounds.
    static let decode = limits(ProcessInfo.processInfo.environment[decodeKey])
    static let mtp = limits(ProcessInfo.processInfo.environment[mtpKey])

    /// Tests only: replaces the environment's choice for both kinds of step
    /// (`.some(nil)` keeps MLX's defaults). Set it only from a serialized test
    /// while no engine runs.
    nonisolated(unsafe) static var overrideForTesting: GPU.CommandBufferLimits??

    static var currentDecode: GPU.CommandBufferLimits? { overrideForTesting ?? decode }
    static var currentMTP: GPU.CommandBufferLimits? { overrideForTesting ?? mtp }
}

extension Qwen4ExpTextModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        Qwen4ExpDecodeCommandBuffers.currentDecode
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        Qwen4ExpDecodeCommandBuffers.currentMTP
    }
}

extension Qwen4ExpModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        languageModel.decodeCommandBufferLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        languageModel.speculativeCommandBufferLimits
    }
}
