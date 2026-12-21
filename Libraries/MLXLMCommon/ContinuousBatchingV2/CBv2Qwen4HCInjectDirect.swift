// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// The raw inject rows of a Qwen4 hyper-connection mixer (8,192 -> 4, 8-bit g64)
// in one launch at prompt widths. MLX sends this shape to its split-K steel
// matmul: 32-wide output tiles of which 28 columns are padding, 32 partitions
// of K for a 512-row window, then a second launch for their sum. Here one
// threadgroup owns 8 rows; its SIMD groups share the partitions, one 8 x 8
// matrix chain each, and the partial sums meet in threadgroup memory.
//
// Same bits: the same `simdgroup_multiply_accumulate` chain over the same
// 8-column K steps per partition (the padding columns of its 8-wide result are
// zero-filled as MLX fills them), MLX's dequantization, the partition sum in
// fp32 in ascending order, one rounding. Checked at load against MLX.

import Foundation
import MLX

package enum CBv2Qwen4HCInjectDirect {
    /// `qmm_splitk`'s partitions for `rows` x 4 outputs (`quantized.cpp`).
    package static func partitions(rows: Int, inputs k: Int) -> Int {
        var split = min(max(1, 512 / ((rows + 31) / 32)), k / 64)
        while split > 1, k % (split * 64) != 0 { split -= 1 }
        return split
    }

    package static func launch(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray, partitions: Int,
        simdGroups: Int = 8
    ) -> MLXArray? {
        let (m, k) = (x.dim(0), x.dim(1))
        precondition(partitions % simdGroups == 0 && weight.dim(0) == 4)
        return kernel(
            [x, weight, scales, biases],
            template: [
                ("T", x.dtype), ("P", partitions), ("S", simdGroups), ("K", k),
            ],
            grid: ((m + 7) / 8 * 32 * simdGroups, 1, 1), threadGroup: (32 * simdGroups, 1, 1),
            outputShapes: [[m, 4]], outputDTypes: [x.dtype]).first
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_hc_inject_direct", inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
            const int M = int(x_shape[0]);
            const int row0 = int(threadgroup_position_in_grid.x) * 8;
            const uint sg = simdgroup_index_in_threadgroup;
            const short lane = short(thread_index_in_simdgroup);
            const short qid = lane / 4;
            const short fm = (qid & 4) + ((lane / 2) % 4);
            const short fn = (qid & 2) * 2 + (lane % 2) * 2;
            constexpr int KP = K / P;
            constexpr int EACH = P / S;
            alignas(16) threadgroup float park[P][32];
            const int row = row0 + fm;
            const bool live = row < M;
            const device T* xr = x + size_t(live ? row : 0) * size_t(K) + fn;
            const device uint8_t* wb = (const device uint8_t*)w;
            for (int e = 0; e < EACH; e++) {
                const int part = int(sg) * EACH + e;
                const int k0 = part * KP;
                float2 C = float2(0.0f);
                for (int g = 0; g < KP / 64; g++) {
                    float2 s = float2(0.0f);
                    float2 b = float2(0.0f);
                    if (fn < 4) {
                        for (short j = 0; j < 2; j++) {
                            s[j] = float(scales[(fn + j) * (K / 64) + k0 / 64 + g]);
                            b[j] = float(biases[(fn + j) * (K / 64) + k0 / 64 + g]);
                        }
                    }
                    for (int kk = 0; kk < 64; kk += 8) {
                        const int k = k0 + g * 64 + kk;
                        float2 A = float2(0.0f);
                        if (live) {
                            A = float2(float(xr[k]), float(xr[k + 1]));
                        }
                        float2 B = float2(0.0f);
                        if (fn < 4) {
                            for (short j = 0; j < 2; j++) {
                                B[j] = float(static_cast<T>(
                                    s[j] * float(wb[(fn + j) * K + k + fm]) + b[j]));
                            }
                        }
                        mat_t Am, Bm, Cm, Dm;
                        reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
                        reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
                        reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
                        simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
                        C = reinterpret_cast<thread float2&>(Dm.thread_elements());
                    }
                }
                if (fn < 4) {
                    park[part][fm * 4 + fn] = C[0];
                    park[part][fm * 4 + fn + 1] = C[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const int r = row0 + lane / 4;
                if (r < M) {
                    float total = 0;
                    for (int p = 0; p < P; p++) {
                        total += park[p][lane];
                    }
                    y[r * 4 + lane % 4] = static_cast<T>(total);
                }
            }
            \(KernelScratch.clear("park"))
            """,
        header: "#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensureRowContiguous: true)
}
