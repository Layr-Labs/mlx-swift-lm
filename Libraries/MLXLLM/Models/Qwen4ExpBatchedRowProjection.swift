// Copyright © 2026 Eigen Labs / Darkbloom.
//
// One dispatch for a dense projection whose rows must keep one-row (M=1)
// arithmetic: the Qwen4 router at Lightning verify width. MLX folds a batch of
// one-row products against one broadcast matrix into an M=rows GEMM, which
// rounds differently from the M=1 GEMV (enough to change a top-k expert at a
// tie), so verify columns were projected one GEMV per column. Here each row
// is a batch element whose batch stride is twice the row length (every other
// row of a two-row buffer): MLX then keeps M=1 and runs the very GEMV kernel
// of the one-row call over a batch grid, instead of one dispatch per column.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpBatchedRowProjection {
    /// `DARKBLOOM_QWEN4_BATCHED_ROUTER=0/false/no/off` projects verify columns
    /// one GEMV per column again. Read once.
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_BATCHED_ROUTER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `linear` applied to every row of `x` (`[..., rows, K]`) with the
    /// arithmetic of `linear` on that row alone, in one GEMV dispatch, or nil
    /// when `linear` is not a plain unquantized `Linear` without bias.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, linear.weight.ndim == 2, x.ndim >= 2
        else { return nil }
        let inputs = x.dim(-1)
        let outputs = linear.weight.dim(0)
        guard linear.weight.dim(1) == inputs else { return nil }
        let rows = x.size / inputs
        guard rows > 1 else { return linear(x) }
        // [rows, 2, K] → every row's first copy: a [rows, 1, K] view whose
        // batch stride (2K) differs from M*K, so MLX neither folds the batch
        // into M nor copies the vector rows.
        let single = x.reshaped([rows, 1, inputs])
        let strided = concatenated([single, single], axis: 1)[0..., 0 ..< 1, 0...]
        let matrix = linear.weight.T.expandedDimensions(axis: 0)
        let y = matmul(strided, matrix)
        return y.reshaped(Array(x.shape.dropLast()) + [outputs])
    }
}
