// Copyright © 2026 Eigen Labs.

import MLX
import MLXLLM
import MLXLMCommon

/// The Gemma4 wrapper forwards the LanguageModel prepare() lifecycle hook so the
/// gated Gemma4FusedNorms load-time warm-up runs when that gate is enabled.
extension Gemma4 {
    public func prepare() throws {
        try textModel.prepare()
    }
}
