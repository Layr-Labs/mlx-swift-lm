// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// QSA indexer block scores on the tensor units (Neural Accelerators) for
// prefill query tiles: `sum_h relu(q_h · k_n) / sqrt(128)` over the four
// indexer heads, with the pooled causal mask, as the JIT score kernel writes
// them. A threadgroup stages one 64-block key tile once for all four heads
// and runs 16x32x16 tensor ops over 16-deep K slices; consecutive
// threadgroups walk the query tiles of one key tile, so each key tile is read
// from memory once. The fp32 dot products accumulate in the tensor unit's
// order instead of the 8x8 simdgroup MMA's, so a score can differ from the
// JIT kernel's in its last bits and the top-512 selection can differ at a
// near tie. Enabled by default for prefill query tiles (>= 32 rows) on GPUs
// with Neural Accelerators; kill with DARKBLOOM_QWEN4_QSA_INDEXER_NAX=0.

import Foundation
import MLX
import MLXLMCommon

public enum Qwen4ExpQSAIndexerNaxInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    static func record() { lock.withLock { calls += 1 } }
    public static func snapshot() -> Int { lock.withLock { calls } }
}

enum Qwen4ExpQSAIndexerNax {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_INDEXER_NAX"
    static let minimumQueries = 32

    /// Default-OFF lab arm: fuse the top-11-bit score-key histogram into the
    /// prefill score kernel (`DARKBLOOM_QWEN4_QSA_SCORE_HIST=1`) so
    /// `QSA_TOPK_TWO_PASS` reads the score matrix once instead of twice. The
    /// score kernel writes the same fp32 scores and atomically increments the
    /// pre-zeroed `hist` input `[1, M, 2048]` with `ordered_key(score) >> 21`
    /// for every score including the masked sentinel. Unset or any other
    /// value keeps the parent score path, with no histogram allocation or
    /// atomics.
    static let scoreHistEnvFlag = "DARKBLOOM_QWEN4_QSA_SCORE_HIST"
    static let scoreHistBins = 2048

    static func scoreHistEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let value = environment[scoreHistEnvFlag] else { return false }
        let raw = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw)
    }

    /// Default-OFF lab arm: prefill score tiles 96 blocks wide with six
    /// simdgroups (192 threads), `DARKBLOOM_QWEN4_QSA_INDEXER_NAX_BN=96`.
    /// Each score keeps the same per-head tensor-unit MMA chain and order;
    /// only the query/key tile geometry changes. Unset or any other value
    /// keeps the 64-block kernel.
    static let wideTileEnvFlag = "DARKBLOOM_QWEN4_QSA_INDEXER_NAX_BN"

    static func wideTileEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        environment[wideTileEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines) == "96"
    }

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        Qwen4ExpInexactOptIn.isEnabled(envFlag, environment: environment)
    }

    static func supportsCompression(_ ratio: Int) -> Bool {
        ratio == Qwen4ExpNativeIndexer.maskRatio
    }

    /// `[1, M, N]` fp32 for queries `[1, 4, M, 128]` and pooled keys
    /// `[1, 1, N, 128]` of one 16-bit dtype; nil where it does not apply.
    static func scores(
        queries: MLXArray, pooled: MLXArray, maskQOffset: MLXArray, compressRatio: Int,
        environment: [String: String]
    ) -> MLXArray? {
        guard supportsCompression(compressRatio), isEnabled(environment: environment),
            NAXKernelEnablement.provenForHost(.qwen4QSAIndexerNAX),
            Qwen4ExpHCPrefillNax.available,
            queries.ndim == 4, queries.dim(0) == 1, queries.dim(1) == 4, queries.dim(3) == 128,
            pooled.ndim == 4, pooled.dim(0) == 1, pooled.dim(1) == 1, pooled.dim(3) == 128,
            queries.dtype == pooled.dtype,
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            queries.dim(2) >= minimumQueries, pooled.dim(2) > 0
        else { return nil }
        let m = queries.dim(2)
        let n = pooled.dim(2)
        let skipMasked = environment["DARKBLOOM_QWEN4_QSA_INDEXER_NAX_SKIP_MASKED"] == "1"
        let output: MLXArray
        if !skipMasked, wideTileEnabled(environment: environment) {
            output = wideKernel(
                [queries, pooled, maskQOffset],
                template: [("T", queries.dtype)],
                grid: (((m + 63) / 64) * 192, (n + 95) / 96, 1),
                threadGroup: (192, 1, 1),
                outputShapes: [[1, m, n]],
                outputDTypes: [.float32])[0]
        } else {
            output = kernel(
                [queries, pooled, maskQOffset],
                template: [("T", queries.dtype), ("SKIP_MASKED", skipMasked)],
                grid: (((m + 63) / 64) * 128, (n + 63) / 64, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[1, m, n]],
                outputDTypes: [.float32])[0]
        }
        Qwen4ExpQSAIndexerNaxInvocation.record()
        return output
    }

    /// `[1, M, N]` fp32 scores plus the `[1, M, 2048]` uint32 top-11-bit
    /// score-key histogram when `DARKBLOOM_QWEN4_QSA_SCORE_HIST` is enabled
    /// on the 64-block NAX kernel and `N > 512`; otherwise the parent scores
    /// with a nil histogram. `hist` is a mutable input: the score kernel
    /// atomically increments its pre-zeroed buffer, and the caller orders the
    /// consumer after the scores output. `scores` entries and the histogram
    /// include every score, masked sentinels included.
    static func scoresWithHistogram(
        queries: MLXArray, pooled: MLXArray, maskQOffset: MLXArray, compressRatio: Int,
        environment: [String: String]
    ) -> (scores: MLXArray, histogram: MLXArray?)? {
        guard supportsCompression(compressRatio), isEnabled(environment: environment),
            NAXKernelEnablement.provenForHost(.qwen4QSAIndexerNAX),
            Qwen4ExpHCPrefillNax.available,
            queries.ndim == 4, queries.dim(0) == 1, queries.dim(1) == 4, queries.dim(3) == 128,
            pooled.ndim == 4, pooled.dim(0) == 1, pooled.dim(1) == 1, pooled.dim(3) == 128,
            queries.dtype == pooled.dtype,
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            queries.dim(2) >= minimumQueries, pooled.dim(2) > 0
        else { return nil }
        guard scoreHistEnabled(environment: environment),
            environment["DARKBLOOM_QWEN4_QSA_INDEXER_NAX_SKIP_MASKED"] != "1",
            !wideTileEnabled(environment: environment),
            pooled.dim(2) > Qwen4ExpNativeIndexer.topK
        else {
            guard
                let parent = scores(
                    queries: queries, pooled: pooled, maskQOffset: maskQOffset,
                    compressRatio: compressRatio, environment: environment)
            else { return nil }
            return (scores: parent, histogram: nil)
        }
        let m = queries.dim(2)
        let n = pooled.dim(2)
        let hist = MLXArray.zeros([1, m, scoreHistBins], dtype: .uint32)
        let output = histKernel(
            [queries, pooled, maskQOffset, hist],
            template: [("T", queries.dtype)],
            grid: (((m + 63) / 64) * 128, (n + 63) / 64, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, m, n]],
            outputDTypes: [.float32])[0]
        Qwen4ExpQSAIndexerNaxInvocation.record()
        return (output, hist)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_indexer_score_nax",
        inputNames: ["queries", "pooled", "mask_q_offset"],
        outputNames: ["scores"],
        source: source,
        // Ends in a newline (MLX appends the template line after it).
        header: Qwen4ExpHCPrefillNax.header,
        ensureRowContiguous: true)

    private static let wideKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_indexer_score_nax_bn96",
        inputNames: ["queries", "pooled", "mask_q_offset"],
        outputNames: ["scores"],
        source: wideSource,
        header: Qwen4ExpHCPrefillNax.header,
        ensureRowContiguous: true)

    private static let histKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_indexer_score_nax_hist",
        inputNames: ["queries", "pooled", "mask_q_offset", "hist"],
        outputNames: ["scores"],
        source: histSource,
        header: Qwen4ExpHCPrefillNax.header + histHeader,
        ensureRowContiguous: true,
        mutableInputs: ["hist"])

    private static let wideSource = #"""
                constexpr int D = 128;
                constexpr int KLD = D + 8;
                const float kInvSqrtD = 0.08838834764831845f;
                const float kSentinel = as_type<float>(uint(0xFF7FFFFF));
                alignas(16) threadgroup T Ks[96 * KLD];
                const int M = int(queries_shape[2]);
                const int N = int(pooled_shape[2]);
                const uint t = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const ushort lane = ushort(thread_index_in_simdgroup);
                const int c_row = int(threadgroup_position_in_grid.x) * 64;
                const int c_col = int(threadgroup_position_in_grid.y) * 96;
                for (int i = int(t); i < 96 * (D / 8); i += 192) {
                    const int r = i / (D / 8);
                    const int c8 = (i % (D / 8)) * 8;
                    vec<T, 8> v = vec<T, 8>(0);
                    if (c_col + r < N) {
                        v = *(const device vec<T, 8>*)(pooled + (size_t)(c_col + r) * D + c8);
                    }
                    *(threadgroup vec<T, 8>*)(Ks + r * KLD + c8) = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const short tm = 32 * short(sg / 3);
                const short tn = 32 * short(sg % 3);
                const short2 fc = hcn_frag_coord(lane);
                const int rows = M - (c_row + tm);
                hcn_acc acc[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                for (int h = 0; h < 4; ++h) {
                    const device T* qa = queries + ((size_t)h * M + (size_t)(c_row + tm)) * D;
                    hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                    for (int k = 0; k < D; k += 16) {
                        vec<T, 8> A[2];
                        vec<T, 8> B[2];
                        if (c_row + tm + 32 <= M) {
                            A[0] = hcn_load_a<T, true>(qa + k, D, fc, rows);
                            A[1] = hcn_load_a<T, true>(qa + 16 * D + k, D, fc, rows - 16);
                        } else {
                            A[0] = hcn_load_a<T, false>(qa + k, D, fc, rows);
                            A[1] = hcn_load_a<T, false>(qa + 16 * D + k, D, fc, rows - 16);
                        }
                        B[0] = hcn_load_b<T, KLD>(Ks + tn * KLD + k, fc);
                        B[1] = hcn_load_b<T, KLD>(Ks + (tn + 16) * KLD + k, fc);
                        hcn_mma<T>(C[0][0], C[0][1], A[0], B[0], B[1]);
                        hcn_mma<T>(C[1][0], C[1][1], A[1], B[0], B[1]);
                    }
                    for (short mm = 0; mm < 2; ++mm) {
                        for (short nn = 0; nn < 2; ++nn) {
                            for (short e = 0; e < 8; ++e) {
                                acc[mm][nn][e] += metal::max(C[mm][nn][e], 0.0f);
                            }
                        }
                    }
                }
                const int mask_off = int(mask_q_offset[0]);
                for (short mm = 0; mm < 2; ++mm) {
                    for (short r = 0; r < 2; ++r) {
                        const int row = c_row + tm + mm * 16 + fc.y + r * 8;
                        if (row >= M) continue;
                        for (short nn = 0; nn < 2; ++nn) {
                            for (short c = 0; c < 4; ++c) {
                                const int col = c_col + tn + nn * 16 + fc.x + c;
                                if (col >= N) continue;
                                const bool masked = col >= (mask_off + row + 1) / 4;
                                scores[(size_t)row * (size_t)N + (size_t)col] =
                                    masked ? kSentinel : acc[mm][nn][r * 4 + c] * kInvSqrtD;
                            }
                        }
                    }
                }
        \#(KernelScratch.clear("Ks"))
        """#

    // Threadgroup (query tile x, key tile y): 64 queries x 64 blocks, 2x2
    // simdgroups of 32x32. The key tile is staged once for the four heads.
    static let source = #"""
                constexpr int D = 128;
                constexpr int KLD = D + 8;
                const float kInvSqrtD = 0.08838834764831845f;
                const float kSentinel = as_type<float>(uint(0xFF7FFFFF));
                alignas(16) threadgroup T Ks[64 * KLD];
                const int M = int(queries_shape[2]);
                const int N = int(pooled_shape[2]);
                const uint t = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const ushort lane = ushort(thread_index_in_simdgroup);
                const int c_row = int(threadgroup_position_in_grid.x) * 64;
                const int c_col = int(threadgroup_position_in_grid.y) * 64;
                const int mask_off = int(mask_q_offset[0]);
                const int row_end = c_row + 64 < M ? c_row + 64 : M;
                if (SKIP_MASKED && c_col >= (mask_off + row_end) / 4) {
                    const int col_end = c_col + 64 < N ? c_col + 64 : N;
                    for (int r = c_row + int(t); r < row_end; r += 128) {
                        for (int col = c_col; col < col_end; ++col) {
                            scores[(size_t)r * (size_t)N + (size_t)col] = kSentinel;
                        }
                    }
                    // The whole threadgroup returns here, before it uses threadgroup memory.
                    return;
                }
                for (int i = int(t); i < 64 * (D / 8); i += 128) {
                    const int r = i / (D / 8);
                    const int c8 = (i % (D / 8)) * 8;
                    vec<T, 8> v = vec<T, 8>(0);
                    if (c_col + r < N) {
                        v = *(const device vec<T, 8>*)(pooled + (size_t)(c_col + r) * D + c8);
                    }
                    *(threadgroup vec<T, 8>*)(Ks + r * KLD + c8) = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const short tm = 32 * short(sg / 2);
                const short tn = 32 * short(sg % 2);
                const short2 fc = hcn_frag_coord(lane);
                const int rows = M - (c_row + tm);
                hcn_acc acc[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                for (int h = 0; h < 4; ++h) {
                    const device T* qa = queries + ((size_t)h * M + (size_t)(c_row + tm)) * D;
                    hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                    for (int k = 0; k < D; k += 16) {
                        vec<T, 8> A[2];
                        vec<T, 8> B[2];
                        if (c_row + tm + 32 <= M) {
                            A[0] = hcn_load_a<T, true>(qa + k, D, fc, rows);
                            A[1] = hcn_load_a<T, true>(qa + 16 * D + k, D, fc, rows - 16);
                        } else {
                            A[0] = hcn_load_a<T, false>(qa + k, D, fc, rows);
                            A[1] = hcn_load_a<T, false>(qa + 16 * D + k, D, fc, rows - 16);
                        }
                        B[0] = hcn_load_b<T, KLD>(Ks + tn * KLD + k, fc);
                        B[1] = hcn_load_b<T, KLD>(Ks + (tn + 16) * KLD + k, fc);
                        hcn_mma<T>(C[0][0], C[0][1], A[0], B[0], B[1]);
                        hcn_mma<T>(C[1][0], C[1][1], A[1], B[0], B[1]);
                    }
                    for (short mm = 0; mm < 2; ++mm) {
                        for (short nn = 0; nn < 2; ++nn) {
                            for (short e = 0; e < 8; ++e) {
                                acc[mm][nn][e] += metal::max(C[mm][nn][e], 0.0f);
                            }
                        }
                    }
                }
                for (short mm = 0; mm < 2; ++mm) {
                    for (short r = 0; r < 2; ++r) {
                        const int row = c_row + tm + mm * 16 + fc.y + r * 8;
                        if (row >= M) continue;
                        for (short nn = 0; nn < 2; ++nn) {
                            for (short c = 0; c < 4; ++c) {
                                const int col = c_col + tn + nn * 16 + fc.x + c;
                                if (col >= N) continue;
                                const bool masked = col >= (mask_off + row + 1) / 4;
                                scores[(size_t)row * (size_t)N + (size_t)col] =
                                    masked ? kSentinel : acc[mm][nn][r * 4 + c] * kInvSqrtD;
                            }
                        }
                    }
                }
                threadgroup_clear(thread_index_in_threadgroup, threads_per_threadgroup.x, Ks);
        """#
    private static let histSource = #"""
                constexpr int D = 128;
                constexpr int KLD = D + 8;
                const float kInvSqrtD = 0.08838834764831845f;
                const float kSentinel = as_type<float>(uint(0xFF7FFFFF));
                alignas(16) threadgroup T Ks[64 * KLD];
                const int M = int(queries_shape[2]);
                const int N = int(pooled_shape[2]);
                const uint t = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const ushort lane = ushort(thread_index_in_simdgroup);
                const int c_row = int(threadgroup_position_in_grid.x) * 64;
                const int c_col = int(threadgroup_position_in_grid.y) * 64;
                for (int i = int(t); i < 64 * (D / 8); i += 128) {
                    const int r = i / (D / 8);
                    const int c8 = (i % (D / 8)) * 8;
                    vec<T, 8> v = vec<T, 8>(0);
                    if (c_col + r < N) {
                        v = *(const device vec<T, 8>*)(pooled + (size_t)(c_col + r) * D + c8);
                    }
                    *(threadgroup vec<T, 8>*)(Ks + r * KLD + c8) = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const short tm = 32 * short(sg / 2);
                const short tn = 32 * short(sg % 2);
                const short2 fc = hcn_frag_coord(lane);
                const int rows = M - (c_row + tm);
                hcn_acc acc[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                for (int h = 0; h < 4; ++h) {
                    const device T* qa = queries + ((size_t)h * M + (size_t)(c_row + tm)) * D;
                    hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                    for (int k = 0; k < D; k += 16) {
                        vec<T, 8> A[2];
                        vec<T, 8> B[2];
                        if (c_row + tm + 32 <= M) {
                            A[0] = hcn_load_a<T, true>(qa + k, D, fc, rows);
                            A[1] = hcn_load_a<T, true>(qa + 16 * D + k, D, fc, rows - 16);
                        } else {
                            A[0] = hcn_load_a<T, false>(qa + k, D, fc, rows);
                            A[1] = hcn_load_a<T, false>(qa + 16 * D + k, D, fc, rows - 16);
                        }
                        B[0] = hcn_load_b<T, KLD>(Ks + tn * KLD + k, fc);
                        B[1] = hcn_load_b<T, KLD>(Ks + (tn + 16) * KLD + k, fc);
                        hcn_mma<T>(C[0][0], C[0][1], A[0], B[0], B[1]);
                        hcn_mma<T>(C[1][0], C[1][1], A[1], B[0], B[1]);
                    }
                    for (short mm = 0; mm < 2; ++mm) {
                        for (short nn = 0; nn < 2; ++nn) {
                            for (short e = 0; e < 8; ++e) {
                                acc[mm][nn][e] += metal::max(C[mm][nn][e], 0.0f);
                            }
                        }
                    }
                }
                const int mask_off = int(mask_q_offset[0]);
                for (short mm = 0; mm < 2; ++mm) {
                    for (short r = 0; r < 2; ++r) {
                        const int row = c_row + tm + mm * 16 + fc.y + r * 8;
                        if (row >= M) continue;
                        for (short nn = 0; nn < 2; ++nn) {
                            for (short c = 0; c < 4; ++c) {
                                const int col = c_col + tn + nn * 16 + fc.x + c;
                                if (col >= N) continue;
                                const bool masked = col >= (mask_off + row + 1) / 4;
                                const float score =
                                    masked ? kSentinel : acc[mm][nn][r * 4 + c] * kInvSqrtD;
                                scores[(size_t)row * (size_t)N + (size_t)col] = score;
                                const uint key = qsa_score_hist_key(score);
                                atomic_fetch_add_explicit(
                                    reinterpret_cast<device atomic_uint*>(hist)
                                        + (size_t)row * 2048u + size_t(key >> 21),
                                    1u, memory_order_relaxed);
                            }
                        }
                    }
                }
        \#(KernelScratch.clear("Ks"))
        """#

    private static let histHeader = #"""

    inline uint qsa_score_hist_key(float x) {
        uint bits = as_type<uint>(x);
        if ((bits & 0x7fffffffu) == 0u) {
            bits = 0u;
        }
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }

    """#

}
