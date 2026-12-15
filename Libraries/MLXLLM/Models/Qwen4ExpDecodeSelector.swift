// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// The `qwen4_moe` sparse-QSA block selector for narrow query windows (a
/// decode token, an MTP verify window or a batched row: at most eight query
/// rows) past the 2,048-key budget, in two launches instead of four.
///
/// - `scores`: the indexer score kernel (`Qwen4ExpNativeIndexer.scores`'
///   JIT kernel) for at most eight query rows. The JIT kernel pads the rows
///   to a 64-row tile of four SIMD groups and restages the pooled keys per
///   head and 16-wide chunk; here one 8-row strip of two SIMD groups stages
///   the queries and the tile's keys once. Every (query, block) score runs
///   the same 8 x 8 MMA sequence over the same operands (rows past the
///   window are zero in both), the same head order and the same mask and
///   scale, so it has the same bits.
/// - `ascendingTopK`: the indexer top-k kernel (`topKIndices`) writing the
///   selected blocks in ascending order as `int32`. The radix kernel emits
///   its winners in strictly descending block order (thread 0 owns the top
///   segment and walks down), so writing slot `511 - position` is
///   `sorted(topKIndices(scores), axis: -1).asType(.int32)` with no sort or
///   cast launch. Its histogram passes read coalesced (integer counts do not
///   depend on order) and the 256-bucket walk is a SIMD suffix scan (the same
///   threshold); the counting and emitting passes keep the segment walk, so
///   ties resolve as before.
///
/// Used only where today's path would take those two kernels (the JIT score
/// kernel: native scores on, the opt-in Steel scorer off; the native top-k
/// on). `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR=0` (also `false/no/off`, read
/// once) keeps the four-launch selector.
enum Qwen4ExpDecodeSelector {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR"
    /// Widest query window the score strip holds (one 8-row MMA fragment).
    static let maxQueries = 8
    static let topK = 512
    static let scoreBlocksPerThreadgroup = 64
    static let scoreThreads = 64
    static let topKThreads = 256

    /// `environmentKey` as this process started with it.
    static let enabledInProcess: Bool = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a target of `modelType` takes the narrow selector.
    static func applies(modelType: String, enabled: Bool = enabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// `Qwen4ExpNativeIndexer.scores` for `queries` `[1, M, 4, 128]` (M <= 8)
    /// and `pooledKeys` `[1, N, 128]`: fp32 `[1, M, N]`, the same bits. Nil
    /// where today's path would not take the JIT score kernel.
    static func scores(
        queries: MLXArray, pooledKeys: MLXArray, maskQOffset: Int,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        guard Qwen4ExpNativeIndexer.scoresEnabled(environment: environment),
            !Qwen4ExpSteelIndexer.isEnabled(environment: environment)
        else { return nil }
        guard maskQOffset >= 0, queries.ndim == 4, queries.dim(0) == 1,
            queries.dim(2) == Qwen4ExpNativeIndexer.indexerHeads,
            queries.dim(3) == Qwen4ExpNativeIndexer.headDim,
            pooledKeys.ndim == 3, pooledKeys.dim(0) == 1,
            pooledKeys.dim(2) == Qwen4ExpNativeIndexer.headDim
        else { return nil }
        let queryTokens = queries.dim(1)
        let blocks = pooledKeys.dim(1)
        guard (1 ... maxQueries).contains(queryTokens), blocks > 0 else { return nil }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(queries.dtype)
        guard Qwen4ExpNativeSparseGQA.matchesDtype(dtype),
            Qwen4ExpNativeSparseGQA.matchesDtype(
                Qwen4ExpNativeSparseGQA.activationType(pooledKeys.dtype))
        else { return nil }
        // The JIT path's operands exactly (`Qwen4ExpNativeIndexer.scores`).
        let q = queries.transposed(0, 2, 1, 3).asType(dtype)
        let k = pooledKeys.reshaped([1, 1, blocks, Qwen4ExpNativeIndexer.headDim]).asType(dtype)
        let offset = MLXArray([Int32(clamping: maskQOffset)])
        let tiles = (blocks + scoreBlocksPerThreadgroup - 1) / scoreBlocksPerThreadgroup
        return narrowScoreKernel(
            [q, k, offset],
            template: [("T", dtype)],
            grid: (tiles * scoreThreads, 1, 1),
            threadGroup: (scoreThreads, 1, 1),
            outputShapes: [[1, queryTokens, blocks]],
            outputDTypes: [.float32])[0]
    }

    /// `sorted(Qwen4ExpNativeIndexer.topKIndices(scores)!, axis: -1)
    /// .asType(.int32)` in one launch: fp32 `[1, M, N >= 512]` to int32
    /// `[1, M, 512]`, each row ascending. Nil where today's path would not
    /// take the native top-k.
    static func ascendingTopK(_ scores: MLXArray) -> MLXArray? {
        guard Qwen4ExpNativeIndexer.topKEnabled() else { return nil }
        guard scores.ndim == 3, scores.dim(0) == 1, scores.dtype == .float32 else { return nil }
        let rows = scores.dim(1)
        guard rows >= 1, scores.dim(2) >= topK else { return nil }
        return ascendingTopKKernel(
            [scores],
            grid: (topKThreads * rows, 1, 1),
            threadGroup: (topKThreads, 1, 1),
            outputShapes: [[1, rows, topK]],
            outputDTypes: [.int32])[0]
    }
}

/// `narrowScoreKernel`'s source (also the batched sparse rows' score
/// kernel's, `Qwen4ExpBatchedSparseSelect`).
let qwen4NarrowScoreSource = """
        constexpr int BN = 64;
        constexpr int H = 4;
        constexpr int D = 128;
        constexpr int LDA = H * D + 8;
        constexpr int LDB = D + 8;
        constexpr float kInvSqrtD = 0.08838834764831845f;
        const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tile_n = threadgroup_position_in_grid.x;
        const int M = int(queries_shape[2]);
        const int N = int(pooled_shape[2]);
        const int tiles_n = (N + BN - 1) / BN;
        // The dispatch has exactly 64 threads (`scoreThreads`).
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if (int(tile_n) >= tiles_n) {
            return;
        }

        const int c_col = int(tile_n) * BN;
        const int sg_n = int(sg) * 32;
        const int mask_off = int(mask_q_offset[0]);
        const ulong q_h = ulong(queries_strides[1]);
        const ulong q_m = ulong(queries_strides[2]);
        const ulong q_d = ulong(queries_strides[3]);
        const ulong k_n = ulong(pooled_strides[2]);
        const ulong k_d = ulong(pooled_strides[3]);

        // Query rows 0 ..< M of every head (rows M ..< 8 zero, as the JIT
        // kernel's padded rows) and the tile's 64 pooled keys, all of D.
        alignas(16) threadgroup T As[8 * LDA];
        alignas(16) threadgroup T Bs[BN * LDB];
        for (int i = int(tid); i < 8 * H * D; i += 64) {
            const int r = i / (H * D);
            const int c = i - r * (H * D);
            const int h = c / D;
            const int d = c - h * D;
            As[r * LDA + c] = r < M
                ? queries[ulong(h) * q_h + ulong(r) * q_m + ulong(d) * q_d]
                : T(0);
        }
        if (c_col + BN <= N && k_d == 1) {
            for (int i = int(tid); i < BN * (D / 8); i += 64) {
                const int r = i / (D / 8);
                const int d8 = i - r * (D / 8);
                *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                    *((const device uint4*)(pooled + ulong(c_col + r) * k_n) + d8);
            }
        } else {
            for (int i = int(tid); i < BN * D; i += 64) {
                const int r = i / D;
                const int d = i - r * D;
                const int gn = c_col + r;
                Bs[r * LDB + d] = gn < N ? pooled[ulong(gn) * k_n + ulong(d) * k_d] : T(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        using Frag = QsaBaseMMAFrag<float>;
        QsaMMATile<float, 1, 4> Acc;
        Acc.clear();
        const short2 coord = Frag::get_coord(ushort(lane));

        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < H; ++h) {
            QsaMMATile<float, 1, 4> Ctile;
            Ctile.clear();
            // The JIT kernel's chunk order: d0 += 16, then kk = 0, 8.
            STEEL_PRAGMA_UNROLL
            for (int d = 0; d < D; d += 8) {
                QsaMMATile<float, 1, 1> Atile;
                QsaMMATile<float, 1, 4> Btile;
                Atile.template load<T, 1, 1, LDA, 1>(
                    &As[coord.y * LDA + h * D + d + coord.x]);
                Btile.template load<T, 1, 1, 1, LDB>(
                    &Bs[(sg_n + coord.x) * LDB + d + coord.y]);
                qsa_tile_matmad<float, 1, 4, 1>(Ctile, Atile, Btile, Ctile);
            }
            STEEL_PRAGMA_UNROLL
            for (int t = 0; t < 8; ++t) {
                Acc.elems()[t] += metal::max(Ctile.elems()[t], 0.0f);
            }
        }

        const short sm = coord.y;
        const short sn = coord.x;
        const int row = sm;
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            const thread auto& frag = Acc.frag_at(0, j);
            STEEL_PRAGMA_UNROLL
            for (int e = 0; e < 2; ++e) {
                const int col = c_col + sg_n + j * 8 + sn + e;
                const bool masked = col >= (mask_off + row + 1) / 4;
                if (row < M && col < N) {
                    scores[size_t(row) * size_t(N) + size_t(col)] =
                        masked ? kSentinel : frag[e] * kInvSqrtD;
                }
            }
        }
        threadgroup_clear(tid, 64u, As, Bs);
    """

/// `ascendingTopKKernel`'s source (also the batched sparse rows' top-k
/// kernel's, `Qwen4ExpBatchedSparseSelect`).
let qwen4AscendingTopKSource = """
        constexpr int TOPK = 512;
        constexpr int THREADS = 256;
        constexpr uint kSimdgroups = THREADS / 32;

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.x;
        const uint rows = uint(scores_shape[1]);
        const uint K = uint(scores_shape[2]);
        // The dispatch has exactly THREADS threads.
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if (row >= rows || K < uint(TOPK)) {
            return;
        }

        alignas(16) threadgroup atomic_uint hist[256];
        alignas(16) threadgroup uint state[2];
        alignas(16) threadgroup uint partial_a[kSimdgroups];
        alignas(16) threadgroup uint partial_b[kSimdgroups];

        if (tid == 0) {
            state[0] = 0;
            state[1] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        const uint logical_tid = THREADS - 1 - tid;
        const uint segment = (K + THREADS - 1) / THREADS;
        const uint start = logical_tid * segment;
        const uint stop = metal::min(start + segment, K);
        const uint count = start < K ? stop - start : 0u;
        const device float* row_scores =
            scores + size_t(row) * size_t(scores_strides[1]);

        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint prefix = state[0];
            const uint greater_before = state[1];
            // Integer counts: any visiting order gives the same histogram.
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                const bool prefix_match = shift == 24 ||
                    (key >> uint(shift + 8)) == (prefix >> uint(shift + 8));
                if (prefix_match) {
                    atomic_fetch_add_explicit(
                        &hist[(key >> uint(shift)) & 255u],
                        1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // The top-k kernel's walk from byte 255 down as a suffix scan:
            // thread t owns byte 255 - t; `above` counts the higher bytes.
            const uint byte = 255u - tid;
            const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
            uint above = metal::simd_prefix_exclusive_sum(bucket);
            if (lane == 31) {
                partial_a[simd] = above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0; s < simd; ++s) {
                above += partial_a[s];
            }
            if (greater_before + above < uint(TOPK)
                && greater_before + above + bucket >= uint(TOPK))
            {
                state[0] = prefix | (byte << uint(shift));
                state[1] = greater_before + above;
            } else if (tid == uint(THREADS) - 1u
                && greater_before + above + bucket < uint(TOPK))
            {
                // No byte reached TOPK: the walk ends at byte 0 with every
                // bucket counted (as the top-k kernel's loop does).
                state[1] = greater_before + above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint threshold = state[0];
        const uint greater_total = state[1];
        uint local_greater = 0;
        uint local_ties = 0;
        for (uint step = 0; step < count; ++step) {
            const uint index = stop - 1 - step;
            const uint key = qwen4_ordered_key_32(row_scores[index]);
            local_greater += key > threshold ? 1u : 0u;
            local_ties += key == threshold ? 1u : 0u;
        }

        uint pre_greater = metal::simd_prefix_exclusive_sum(local_greater);
        uint pre_ties = metal::simd_prefix_exclusive_sum(local_ties);
        if (lane == 31) {
            partial_a[simd] = pre_greater + local_greater;
            partial_b[simd] = pre_ties + local_ties;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            const uint group_greater = lane < kSimdgroups ? partial_a[lane] : 0u;
            const uint group_ties = lane < kSimdgroups ? partial_b[lane] : 0u;
            const uint group_pre_greater =
                metal::simd_prefix_exclusive_sum(group_greater);
            const uint group_pre_ties =
                metal::simd_prefix_exclusive_sum(group_ties);
            if (lane < kSimdgroups) {
                partial_a[lane] = group_pre_greater;
                partial_b[lane] = group_pre_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pre_greater += partial_a[simd];
        pre_ties += partial_b[simd];

        const uint tie_budget = uint(TOPK) - greater_total;
        const uint selected_ties = pre_ties >= tie_budget
            ? 0u
            : metal::min(local_ties, tie_budget - pre_ties);
        const uint local_selected = local_greater + selected_ties;

        uint pre_selected = metal::simd_prefix_exclusive_sum(local_selected);
        if (lane == 31) {
            partial_a[simd] = pre_selected + local_selected;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            const uint group_selected = lane < kSimdgroups ? partial_a[lane] : 0u;
            const uint group_pre_selected =
                metal::simd_prefix_exclusive_sum(group_selected);
            if (lane < kSimdgroups) {
                partial_a[lane] = group_pre_selected;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Positions run in strictly descending block order; slot
        // TOPK - 1 - position is the ascending order.
        uint output_pos = partial_a[simd] + pre_selected;
        uint ties_seen = pre_ties;
        device int* row_out = indices + size_t(row) * size_t(TOPK);
        for (uint step = 0; step < count; ++step) {
            const uint index = stop - 1 - step;
            const uint key = qwen4_ordered_key_32(row_scores[index]);
            bool selected = key > threshold;
            if (key == threshold) {
                selected = ties_seen < tie_budget;
                ties_seen++;
            }
            if (selected) {
                row_out[uint(TOPK) - 1u - output_pos] = int(index);
                output_pos++;
            }
        }
        threadgroup_clear(tid, uint(THREADS), hist, state, partial_a, partial_b);
    """

/// `qwen4IndexerScoreKernel` for an 8-row query strip: two SIMD groups of 32
/// blocks each per 64-block tile; queries and keys staged once per tile.
private let narrowScoreKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_narrow",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: qwen4NarrowScoreSource,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

/// `qwen4IndexerTopKKernel` writing each row's winners ascending as int32.
private let ascendingTopKKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending",
    inputNames: ["scores"],
    outputNames: ["indices"],
    source: qwen4AscendingTopKSource,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)
