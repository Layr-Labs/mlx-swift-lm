import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Preserve singleton router arithmetic when independent decode rows join a
/// Qwen4 cohort. Dense bf16 M>1 matmul can round differently from M1; the
/// resulting router-score difference may change expert selection or weights.
/// Only the small router projection is rowwise. Attention projections and
/// routed/shared expert execution remain batched; no precision is changed.
func qwen4CanonicalBatchedRouterProjection(_ linear: Linear, _ input: MLXArray) -> MLXArray {
    precondition(input.ndim == 3 && input.dim(1) == 1)
    if let rows = qwen4RowExactRouterProjection(linear, input) { return rows }
    return concatenated(
        (0 ..< input.dim(0)).map { row in
            linear(input[row ..< row + 1, 0..., 0...])
        }, axis: 0)
}

/// Exact multirow router rows (`Qwen4ExpMultirow`): `[B, S, H]` decode rows
/// or cohort verify windows, every vector with the bits of its own M = 1
/// GEMV, in one dispatch instead of B·S.
///
/// A dense half-precision `[M, K] × [K, N]ᵀ` with M > 1 takes MLX's wide GEMV
/// or the GEMM tile, which round differently from the M = 1 GEMV. A gathered
/// product whose every vector is its own M = 1 matrix (`gatherMM` over
/// `[V, 1, K]` with one shared bank) takes MLX's gather GEMV: the same tile
/// choice and per-vector arithmetic as the M = 1 GEMV, one grid slice per
/// vector. `DARKBLOOM_QWEN4_ROUTER_WIDE=0` keeps one projection per vector.
/// Nil when the bank is not a plain dense half-precision `Linear` (quantized
/// or adapted banks keep their own path).
func qwen4RowExactRouterProjection(_ linear: Linear, _ input: MLXArray) -> MLXArray? {
    guard Qwen4ExpRouterWide.enabled, type(of: linear) == Linear.self, linear.bias == nil,
        linear.weight.ndim == 2,
        linear.weight.dtype == .bfloat16 || linear.weight.dtype == .float16,
        input.dtype == linear.weight.dtype, input.ndim == 3
    else { return nil }
    let (rows, columns, hidden) = (input.dim(0), input.dim(1), input.dim(2))
    let vectors = rows * columns
    let bank = linear.weight.swappedAxes(-1, -2).expandedDimensions(axis: 0)
    let projected = MLX.gatherMM(
        input.reshaped(vectors, 1, hidden), bank,
        rhsIndices: Qwen4ExpRouterWide.sharedBank(vectors))
    return projected.reshaped(rows, columns, -1)
}

enum Qwen4ExpRouterWide {
    static let flag = "DARKBLOOM_QWEN4_ROUTER_WIDE"
    static var enabled: Bool {
        let raw = Qwen4ExpEnvironment.snapshot[flag]?.trimmingCharacters(in: .whitespaces)
            .lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var indices: [Int: MLXArray] = [:]

    /// `[vectors]` zeros: every vector reads bank 0. Built once per count.
    static func sharedBank(_ vectors: Int) -> MLXArray {
        lock.withLock {
            if let cached = indices[vectors] { return cached }
            let zeros = MLXArray.zeros([vectors], dtype: .uint32)
            eval(zeros)
            indices[vectors] = zeros
            return zeros
        }
    }
}
