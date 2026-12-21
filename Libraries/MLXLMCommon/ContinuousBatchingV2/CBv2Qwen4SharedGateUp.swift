// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// The Qwen4 shared expert's `silu(gate(x)) * up(x)` at prompt widths in one
// launch instead of five (two split-K tensor-unit matmuls, their two partition
// sums, the compiled SwiGLU). One threadgroup owns a tile of rows and 16
// outputs; SIMD group p computes partition p of K for both projections.
//
// Same bits: MLX's dequantization, its 16x32x16 multiply-accumulates in
// ascending K inside a partition, its partition sum (fp32, from 0, ascending),
// one rounding to T, then the SwiGLU at T. Fragment 0 of a tile holds gate
// rows and fragment 1 the up rows of the same 16 outputs.

import Foundation
import MLX

package enum CBv2Qwen4SharedGateUp {
    package typealias Bank = (weight: MLXArray, scales: MLXArray, biases: MLXArray)

    /// MLX's split of K for its tensor-unit quantized matmul (`quantized.cpp`,
    /// `use_qmm_nax_splitk` and `qmm_nax_k_partitions`), 1 where it does not split.
    package static func partitions(rows m: Int, outputs n: Int, inputs k: Int, groupSize: Int)
        -> Int
    {
        let tiles32 = (n / 64) * ((m + (m <= 32 ? 31 : 63)) / (m <= 32 ? 32 : 64))
        guard n % 64 == 0, k % 64 == 0, k % groupSize == 0, tiles32 * 2 <= 256,
            k % (2 * max(64, groupSize)) == 0
        else { return 1 }
        let tiles = (n / 64) * ((m + 63) / 64)
        var split = 1
        while split < 4, tiles * split * 2 <= 256, k % (split * 2 * max(64, groupSize)) == 0,
            k / (split * 2) >= 256
        { split *= 2 }
        return split
    }

    /// `x` `[M, K]`, two 8-bit banks `[N, K / 4]`; `[M, N]`.
    package static func launch(
        x: MLXArray, gate: Bank, up: Bank, groupSize: Int, partitions: Int, tileRows: Int
    ) -> MLXArray? {
        let (m, k) = (x.dim(0), x.dim(1))
        let n = gate.weight.dim(0)
        precondition(n % 16 == 0 && k % (64 * partitions) == 0 && tileRows % 16 == 0)
        return kernel(
            [x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases],
            template: [
                ("T", x.dtype), ("TM", tileRows / 16), ("P", partitions), ("N", n), ("K", k),
                ("GS", groupSize),
            ],
            grid: (n / 16 * 32 * partitions, (m + tileRows - 1) / tileRows, 1),
            threadGroup: (32 * partitions, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype]).first
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up_direct",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub"],
        outputNames: ["y"], source: source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n",
        ensureRowContiguous: true)

    private static let header = #"""
        using namespace metal;
        using namespace mlx::steel;

        struct HCDownSigmoid {
          template <typename T>
          T operator()(T x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """#

    private static let source = #"""
        typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
        const int M = int(x_shape[0]);
        const int col = int(threadgroup_position_in_grid.x) * 16;
        const int row = int(threadgroup_position_in_grid.y) * 16 * TM;
        const int part = int(simdgroup_index_in_threadgroup);
        const int rows = min(16 * TM, M - row);
        const short m_frags = short((rows + 15) / 16);
        const short2 sc = BaseNAXFrag::get_coord();
        constexpr int KP = K / P;
        const int k0 = part * KP;

        const device T* xp[TM][2];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < TM; i++) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const int r = min(int(i * 16 + sc.y + h * 8), rows - 1);
            xp[i][h] = x + size_t(row + r) * size_t(K) + k0 + sc.x;
          }
        }
        const device uint* wp[2][2];
        const device T* sp[2][2];
        const device T* bp[2][2];
        STEEL_PRAGMA_UNROLL
        for (short n = 0; n < 2; n++) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const size_t wr = size_t(col + sc.y + h * 8);
            const size_t wo = wr * size_t(K / 4) + (k0 + sc.x) / 4;
            const size_t go = wr * size_t(K / GS) + k0 / GS;
            wp[n][h] = (n == 0 ? (const device uint*)gw : (const device uint*)uw) + wo;
            sp[n][h] = (n == 0 ? gs : us) + go;
            bp[n][h] = (n == 0 ? gb : ub) + go;
          }
        }
        NAXTile<float, TM, 2> D;
        D.clear();
        STEEL_PRAGMA_NO_UNROLL
        for (int g = 0; g < KP / 64; g++) {
          float s[2][2];
          float b[2][2];
          STEEL_PRAGMA_UNROLL
          for (short n = 0; n < 2; n++) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; h++) {
              s[n][h] = float(sp[n][h][g / (GS / 64)]);
              b[n][h] = float(bp[n][h][g / (GS / 64)]);
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 4; kk++) {
            frag_t B[2];
            STEEL_PRAGMA_UNROLL
            for (short n = 0; n < 2; n++) {
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; h++) {
                const uint q = wp[n][h][g * 16 + kk * 4];
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  B[n][h * 4 + c] = static_cast<T>(
                      s[n][h] * float((q >> (8 * c)) & 0xffu) + b[n][h]);
                }
              }
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TM; i++) {
              if (i < m_frags) {
                frag_t A;
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < 2; h++) {
                  // A row-contiguous slice can start at any BF16 element.
                  STEEL_PRAGMA_UNROLL
                  for (short c = 0; c < 4; c++) {
                    A[h * 4 + c] = xp[i][h][g * 64 + kk * 16 + c];
                  }
                }
                BaseNAXFrag::mma(
                    D.frag_at(i, 0), D.frag_at(i, 1), A, metal::bool_constant<false>{},
                    B[0], B[1], metal::bool_constant<true>{});
              }
            }
          }
        }

        // Partition sums: lane-owned elements, so each partition parks its
        // registers and SIMD group 0 adds them in ascending order.
        constexpr int E = TM * 2 * 8;
        alignas(16) threadgroup float park[P > 1 ? P - 1 : 1][P > 1 ? 32 * E : 1];
        const uint lane = thread_index_in_simdgroup;
        if (P > 1) {
          if (part > 0) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < E; e++) {
              park[part - 1][int(lane) * E + e] = D.val_frags[e / 8][e % 8];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (part == 0) {
          NAXTile<T, TM, 1> Y;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < TM; i++) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 8; e++) {
              T value[2];
              STEEL_PRAGMA_UNROLL
              for (short n = 0; n < 2; n++) {
                const int at = (i * 2 + n) * 8 + e;
                float total = D.val_frags[i * 2 + n][e];
                if (P > 1) {
                  total = 0.0f + total;
                  STEEL_PRAGMA_UNROLL
                  for (short p = 1; p < P; p++) {
                    total += park[p - 1][int(lane) * E + at];
                  }
                }
                value[n] = static_cast<T>(total);
              }
              const T act = value[0] * HCDownSigmoid()(value[0]);
              Y.frag_at(i, 0)[e] = act * value[1];
            }
          }
          device T* yb = y + size_t(row) * size_t(N) + col;
          Y.store_safe(yb, N, short2(16, short(rows)));
        }
        \#(KernelScratch.clear("park"))
        """#
}
