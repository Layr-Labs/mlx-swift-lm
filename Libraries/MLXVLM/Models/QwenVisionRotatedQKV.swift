// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// `DARKBLOOM_QWEN4_VISION_ROTATED_QKV=1` (off by default): in Qwen4's vision tower one kernel
/// takes a block's joint Q/K/V projection apart, rotates Q and K and lays all three out for the
/// attention, instead of the split, two rotations of six steps each, and six copies.
/// `RotaryTable.apply`'s arithmetic in its order, in float32 and without contraction, so the
/// same bits. Read once.
enum QwenVisionRotatedQKV {
    static let environmentKey = "DARKBLOOM_QWEN4_VISION_ROTATED_QKV"
    static let enabledInProcess =
        ProcessInfo.processInfo.environment[environmentKey] == "1"
    /// Tests only (nil: the process's setting).
    @TaskLocal static var override: Bool?
    static var enabled: Bool { override ?? enabledInProcess }

    static func supports(visionModelType: String) -> Bool {
        visionModelType == Qwen35VisionFastPath.qwen4VisionModelType
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen_vision_rotated_qkv", inputNames: ["qkv", "cosines", "sines"],
        outputNames: ["queries", "keys", "values"],
        source: """
            #pragma clang fp contract(off)
            const uint d = thread_position_in_grid.x, h = thread_position_in_grid.y;
            const uint row = thread_position_in_grid.z, rows = qkv_shape[0];
            const uint to = (h * rows + row) * WIDTH + d;
            if (d >= DIM) {
                queries[to] = T(0);
                keys[to] = T(0);
                values[to] = T(0);
                return;
            }
            const uint q = (row * 3 * HEADS + h) * DIM, k = q + HEADS * DIM, v = k + HEADS * DIM;
            const uint other = d < DIM / 2 ? d + DIM / 2 : d - DIM / 2;
            const float sign = d < DIM / 2 ? -1.0f : 1.0f;
            const float c = cosines[row * DIM + d], s = sines[row * DIM + d];
            const float qa = float(qkv[q + d]) * c, qb = (sign * float(qkv[q + other])) * s;
            const float ka = float(qkv[k + d]) * c, kb = (sign * float(qkv[k + other])) * s;
            queries[to] = T(qa + qb);
            keys[to] = T(ka + kb);
            values[to] = qkv[v + d];
            """)

    /// Q, K and V as `[1, heads, rows, width]`, zeros past `headDim`; `qkv` is
    /// `[rows, 3 * heads * headDim]`.
    static func layout(
        _ qkv: MLXArray, table: Qwen35VisionFastPathRuntime.RotaryTable, heads: Int,
        headDim: Int, width: Int
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        let rows = qkv.dim(0)
        let made = kernel(
            [qkv, table.cosValues, table.sinValues],
            template: [("T", qkv.dtype), ("HEADS", heads), ("DIM", headDim), ("WIDTH", width)],
            grid: (width, heads, rows), threadGroup: (width, min(heads, max(1, 1024 / width)), 1),
            outputShapes: Array(repeating: [1, heads, rows, width], count: 3),
            outputDTypes: Array(repeating: qkv.dtype, count: 3))
        return (made[0], made[1], made[2])
    }
}
