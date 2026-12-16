// Copyright © 2026 Eigen Labs.

import MLX
import MLXLMCommon

/// The LLM wrapper (`gemma4` / `gemma4_unified`) forwards the inner text
/// model's command-buffer limits so direct callers get the same decode and
/// MTP-round limits as `gemma4_text`.
extension Gemma4Model: CBv2DecodeCommandBufferLimitsProviding {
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
