// Copyright © 2026 Eigen Labs.

import MLX
import MLXLMCommon

/// The Gemma4Model wrapper forwards the LanguageModel prepare() lifecycle hook so the
/// gated Gemma4FusedNorms load-time warm-up runs when that gate is enabled.
extension Gemma4Model {
    public func prepare() throws {
        try textModel.prepare()
    }
}
