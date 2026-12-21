// Copyright © 2026 Eigen Labs.

import MLX

/// A model that opts into its own arithmetic scope for ordinary CBv2 decode
/// forwards (`tokens [B, 1]`). The steppable adapter wraps only its plain
/// forward; the model's frame decides whether the shape and its switch apply,
/// and returns the body unchanged otherwise.
public protocol CBv2BatchDecodeFrameModel: AnyObject {
    func cbv2BatchDecodeFrame<R>(tokens: MLXArray, _ body: () throws -> R) rethrows -> R
}
