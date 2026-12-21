import Foundation
import MLX

/// Default-on gather of the Gemma 4 vision tower's 2D position embeddings from
/// `position_embedding_table` instead of multiplying a one-hot position matrix
/// (shape `[B, n, 2, positionEmbeddingSize]`) by the table.
/// `DARKBLOOM_GEMMA4_VISION_POS_GATHER=0` (also `false`, `no`, `off`) disables.
enum Gemma4VisionPositionEmbeddingGather {
    static let environmentKey = "DARKBLOOM_GEMMA4_VISION_POS_GATHER"

    static func parse(_ raw: String?) -> Bool {
        guard let raw else { return true }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return true }
        switch normalized {
        case "0", "false", "no", "off":
            return false
        default:
            return true
        }
    }

    static let enabledByEnvironment: Bool = parse(
        ProcessInfo.processInfo.environment[environmentKey])

    @TaskLocal static var enabledOverride: Bool?

    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// The one-hot matmul's exact result: each table row contributes when its
    /// coordinate is in range, and padded positions are zero.
    static func positionEmbedding(
        patchPos: MLXArray, padPos: MLXArray, posTable: MLXArray
    ) -> MLXArray {
        let zero = MLXArray(Float(0), dtype: posTable.dtype)
        let tableSize = posTable.dim(1)
        let lower = MLXArray(Int32(0))
        let upper = MLXArray(Int32(tableSize))
        let lastIndex = MLXArray(Int32(max(0, tableSize - 1)))
        let xRaw = patchPos[.ellipsis, 0]
        let yRaw = patchPos[.ellipsis, 1]
        let xValid = (xRaw .>= lower) .&& (xRaw .< upper)
        let yValid = (yRaw .>= lower) .&& (yRaw .< upper)
        let xIndex = minimum(maximum(xRaw, lower), lastIndex)
        let yIndex = minimum(maximum(yRaw, lower), lastIndex)
        let xRows = take(posTable[0, 0..., 0...], xIndex, axis: 0)
        let yRows = take(posTable[1, 0..., 0...], yIndex, axis: 0)
        let sum =
            MLX.where(expandedDimensions(xValid, axis: -1), xRows, zero)
            + MLX.where(expandedDimensions(yValid, axis: -1), yRows, zero)
        let masked = MLX.where(expandedDimensions(padPos, axis: -1), zero, sum)
        return masked.asType(posTable.dtype)
    }
}
