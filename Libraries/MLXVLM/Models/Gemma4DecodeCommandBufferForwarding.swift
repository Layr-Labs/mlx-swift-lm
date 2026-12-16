// Copyright © 2026 Eigen Labs.

import MLX
import MLXLLM
import MLXLMCommon

/// The VLM wrapper forwards the inner text model's command-buffer limits for
/// decode steps and short MTP rounds; results never depend on them.
extension Gemma4: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        textModel.decodeCommandBufferLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        textModel.speculativeCommandBufferLimits
    }

    public func prepare() throws {
        try textModel.prepare()
    }
}
