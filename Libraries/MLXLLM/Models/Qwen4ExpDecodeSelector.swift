// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// The `qwen4_moe` sparse-QSA block selector for narrow query windows (a
/// decode token, an MTP verify window or a batched row: at most eight query
/// rows) past the 2,048-key budget, in two launches instead of four.
///
/// - `scores`: the indexer score kernel (`Qwen4ExpNativeIndexer.scores`'
///   JIT kernel) for at most eight query rows. Four SIMD groups per
///   threadgroup (128 threads, 8.3 KB threadgroup memory) share one staging
///   of the 8-row query strip and stream 32-block pooled-key subtiles straight
///   from device memory, running the exact same 8 x 8 MMA chain over the same
///   operands (rows past the window are zero in both), the same head order,
///   and the same mask and scale, so every score has the same bits.
/// - `ascendingTopK`: 1,024-thread coalesced stride-1 3-pass 11-bit radix
///   (`shift = 21, 10, 0`, 2,048 bins in 8 KB TG mem) + coalesced gather +
///   in-TG bitonic sort emitting ascending int32 block IDs, preserving exact
///   `(key desc, index desc)` tie-breaking. For `N > 8,192` (>32K context),
///   2-stage multi-TG parallel Top-K (`P = min(32, (N + 2047) / 2048)` TGs
///   per row, runtime grid dimension) computes exact local top-512 pairs per
///   slice in Stage 1 and exact global top-512 ascending IDs in Stage 2.
///
/// Used only where today's path would take those two kernels (the JIT score
/// kernel: native scores on, the opt-in Steel scorer off; the native top-k
/// on). `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR=0` (also `false/no/off`, read
/// once) keeps the four-launch selector.
enum Qwen4ExpDecodeSelector {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR"
    static let versionKey = "DARKBLOOM_QWEN4_QSA_SELECTOR_V2"
    /// Exact-`1` opt-in (default off): forward the resolved selector flags into
    /// verify and crossover/canonical-column selection. Off keeps the parent
    /// call sites' `false, false` exactly.
    static let forwardingKey = "DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD"

    static func forwardingEnabled(environment: [String: String]) -> Bool {
        environment[forwardingKey] == "1"
    }

    static let forwardingEnabledInProcess = forwardingEnabled(
        environment: Qwen4ExpEnvironment.snapshot)
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var forwardingOverride: Bool?
    static var isForwardingEnabled: Bool { forwardingOverride ?? forwardingEnabledInProcess }

    /// The flags the verify / crossover / canonical-column call sites forward:
    /// the parent arm (`forwarding` off) always takes `(false, false)`.
    static func forwardedFlags(
        decodeSelector: Bool, selectorV2: Bool, forwarding: Bool? = nil
    ) -> (decodeSelector: Bool, selectorV2: Bool) {
        guard forwarding ?? isForwardingEnabled else { return (false, false) }
        return (decodeSelector, selectorV2)
    }

    static func usesV2(
        modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        gpu == "Apple M5 Ultra" && Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu)
            && enabled(environment: environment)
            && Qwen4ExpInexactOptIn.isEnabled(versionKey, environment: environment)
    }
    /// Widest query window the score strip holds (one 8-row MMA fragment).
    static let maxQueries = 8
    static let topK = 512
    /// Legacy narrow scorer & 256-thread top-k geometry (used by `Qwen4ExpBatchedSparseSelect`).
    static let scoreBlocksPerThreadgroup = 64
    static let scoreThreads = 64
    static let topKThreads = 256
    /// Wide 4-SIMD-group decode scorer (8.3 KB TG mem) & 1,024-thread radix top-k geometry.
    static let wideScoreSubtileBlocks = 32
    static let wideScoreSimdgroups = 4
    static let wideScoreThreads = 32 * wideScoreSimdgroups
    static let wideTopKThreads = 1_024
    static let twoStageTopKThreshold = 8_192
    static let maxTopKPartitions = 32
    static let topKPartitionBlocks = 2_048

    static func topKPartitions(blocks: Int) -> Int {
        guard blocks > twoStageTopKThreshold else { return 1 }
        return min(maxTopKPartitions, (blocks + topKPartitionBlocks - 1) / topKPartitionBlocks)
    }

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
        v2: Bool = false,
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
        if !v2 {
            let tiles = (blocks + scoreBlocksPerThreadgroup - 1) / scoreBlocksPerThreadgroup
            return narrowScoreKernel(
                [q, k, offset], template: [("T", dtype)],
                grid: (tiles * scoreThreads, 1, 1), threadGroup: (scoreThreads, 1, 1),
                outputShapes: [[1, queryTokens, blocks]], outputDTypes: [.float32])[0]
        }
        let subtiles = (blocks + wideScoreSubtileBlocks - 1) / wideScoreSubtileBlocks
        let groupsOne = (subtiles + wideScoreSimdgroups - 1) / wideScoreSimdgroups
        let groups =
            groupsOne <= 128
            ? groupsOne
            : max(128, (subtiles + 2 * wideScoreSimdgroups - 1) / (2 * wideScoreSimdgroups))
        return decodeWideScoreKernel(
            [q, k, offset],
            template: [("T", dtype)],
            grid: (groups * wideScoreThreads, 1, 1),
            threadGroup: (wideScoreThreads, 1, 1),
            outputShapes: [[1, queryTokens, blocks]],
            outputDTypes: [.float32])[0]
    }

    /// `sorted(Qwen4ExpNativeIndexer.topKIndices(scores)!, axis: -1)
    /// .asType(.int32)`: fp32 `[1, M, N >= 512]` to int32 `[1, M, 512]`,
    /// each row ascending. Single-TG 1,024-thread 3-pass 11-bit radix for
    /// `N <= 8,192`; 2-stage multi-TG parallel Top-K (`P = min(32, ceil(N/2048))`)
    /// for `N > 8,192`. Nil where today's path would not take the native top-k.
    static func ascendingTopK(_ scores: MLXArray, v2: Bool = false) -> MLXArray? {
        guard Qwen4ExpNativeIndexer.topKEnabled() else { return nil }
        guard scores.ndim == 3, scores.dim(0) == 1, scores.dtype == .float32 else { return nil }
        let rows = scores.dim(1)
        let blocks = scores.dim(2)
        guard rows >= 1, blocks >= topK else { return nil }
        if !v2 {
            return ascendingTopKKernel(
                [scores], grid: (topKThreads * rows, 1, 1), threadGroup: (topKThreads, 1, 1),
                outputShapes: [[1, rows, topK]], outputDTypes: [.int32])[0]
        }
        let partitions = topKPartitions(blocks: blocks)
        if partitions == 1 {
            return wideAscendingTopKKernel(
                [scores],
                grid: (wideTopKThreads * rows, 1, 1),
                threadGroup: (wideTopKThreads, 1, 1),
                outputShapes: [[1, rows, topK]],
                outputDTypes: [.int32])[0]
        }
        let stage1 = twoStageTopKStage1Kernel(
            [scores],
            grid: (partitions * wideTopKThreads, rows, 1),
            threadGroup: (wideTopKThreads, 1, 1),
            outputShapes: [[1, rows, partitions * topK], [1, rows, partitions * topK]],
            outputDTypes: [.uint32, .uint32])
        return qwen4TwoStageTopKStage2Kernel(
            [stage1[0], stage1[1]],
            grid: (wideTopKThreads * rows, 1, 1),
            threadGroup: (wideTopKThreads, 1, 1),
            outputShapes: [[1, rows, topK]],
            outputDTypes: [.int32])[0]
    }
}

/// Legacy 64-thread narrow score kernel source, kept for the batched sparse
/// rows' score kernel (`Qwen4ExpBatchedSparseSelect`).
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
        if (int(tile_n) >= tiles_n || int(tid) >= 64) {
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
        threadgroup T As[8 * LDA];
        threadgroup T Bs[BN * LDB];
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
    """

/// Legacy 256-thread ascending top-k kernel source, kept for the batched
/// sparse rows' top-k kernel (`Qwen4ExpBatchedSparseSelect`).
let qwen4AscendingTopKSource = """
        constexpr int TOPK = 512;
        constexpr int THREADS = 256;
        constexpr uint kSimdgroups = THREADS / 32;

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.x;
        const uint rows = uint(scores_shape[1]);
        const uint K = uint(scores_shape[2]);
        if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
            return;
        }

        threadgroup atomic_uint hist[256];
        threadgroup uint state[2];
        threadgroup uint partial_a[kSimdgroups];
        threadgroup uint partial_b[kSimdgroups];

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
    """

private let narrowScoreKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_narrow",
    inputNames: ["queries", "pooled", "mask_q_offset"], outputNames: ["scores"],
    source: qwen4NarrowScoreSource, header: qwen4IndexerScoreHeader, ensureRowContiguous: true)

private let ascendingTopKKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending",
    inputNames: ["scores"], outputNames: ["indices"],
    source: qwen4AscendingTopKSource, header: qwen4IndexerScoreHeader, ensureRowContiguous: true)

/// Wide 4-SIMD-group (128-thread, 8.3 KB TG mem) 8x8 MMA scorer for 1...8
/// query rows: exact same MMA chain, head-order ReLU sum, mask and scale as
/// `qwen4NarrowScoreSource` and `Qwen4ExpWideSelect.scoreSource`.
private let decodeWideScoreKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_decode_wide",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: """
            constexpr int BN = 32;
            constexpr int SGS = 4;
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int LDA = H * D + 8;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tg_n = threadgroup_position_in_grid.x;
            const uint tgs_n = threadgroups_per_grid.x;
            const int M = int(queries_shape[2]);
            const int N = int(pooled_shape[2]);
            const int mask_off = int(mask_q_offset[0]);
            const int subtiles = (N + BN - 1) / BN;
            if (int(tg_n) * SGS >= subtiles || int(tid) >= 32 * SGS) {
                return;
            }
            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            // Row-contiguous [1, 1, N, 128] (ensureRowContiguous).
            const ulong k_n = ulong(D);

            threadgroup T As[8 * LDA];
            for (int i = int(tid); i < 8 * H * D; i += 32 * SGS) {
                const int r = i / (H * D);
                const int c = i - r * (H * D);
                const int h = c / D;
                const int d = c - h * D;
                As[r * LDA + c] = r < M
                    ? queries[ulong(h) * q_h + ulong(r) * q_m + ulong(d) * q_d]
                    : T(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(ushort(lane));
            const short sm = coord.y;
            const short sn = coord.x;
            const int row = sm;
            for (int st = int(tg_n) * SGS + int(sg); st < subtiles; st += int(tgs_n) * SGS) {
                const int c_col = st * BN;
                QsaMMATile<float, 1, 4> C0;
                QsaMMATile<float, 1, 4> C1;
                QsaMMATile<float, 1, 4> C2;
                QsaMMATile<float, 1, 4> C3;
                C0.clear();
                C1.clear();
                C2.clear();
                C3.clear();
                STEEL_PRAGMA_UNROLL
                for (int d = 0; d < D; d += 8) {
                    QsaMMATile<float, 1, 4> Btile;
                    STEEL_PRAGMA_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        STEEL_PRAGMA_UNROLL
                        for (int e = 0; e < 2; ++e) {
                            const int gn = c_col + j * 8 + int(sn) + e;
                            Btile.frag_at(0, j)[e] = gn < N
                                ? static_cast<float>(pooled[ulong(gn) * k_n + ulong(d + int(sm))])
                                : 0.0f;
                        }
                    }
                    QsaMMATile<float, 1, 1> Atile;
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 0 * D + d + sn]);
                    qsa_tile_matmad<float, 1, 4, 1>(C0, Atile, Btile, C0);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 1 * D + d + sn]);
                    qsa_tile_matmad<float, 1, 4, 1>(C1, Atile, Btile, C1);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 2 * D + d + sn]);
                    qsa_tile_matmad<float, 1, 4, 1>(C2, Atile, Btile, C2);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 3 * D + d + sn]);
                    qsa_tile_matmad<float, 1, 4, 1>(C3, Atile, Btile, C3);
                }
                QsaMMATile<float, 1, 4> Acc;
                Acc.clear();
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 8; ++t) {
                    Acc.elems()[t] += metal::max(C0.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 8; ++t) {
                    Acc.elems()[t] += metal::max(C1.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 8; ++t) {
                    Acc.elems()[t] += metal::max(C2.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 8; ++t) {
                    Acc.elems()[t] += metal::max(C3.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const thread auto& frag = Acc.frag_at(0, j);
                    STEEL_PRAGMA_UNROLL
                    for (int e = 0; e < 2; ++e) {
                        const int col = c_col + j * 8 + int(sn) + e;
                        const bool masked = col >= (mask_off + row + 1) / 4;
                        if (row < M && col < N) {
                            scores[size_t(row) * size_t(N) + size_t(col)] =
                                masked ? kSentinel : frag[e] * kInvSqrtD;
                        }
                    }
                }
            }
        """,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

/// Threadgroup scans, radix bin selection, and 512-element ascending bitonic
/// sort helpers for 1,024-thread decode & wide-select Top-K kernels.
let qwen4TopK1024Header = """

        // Exclusive prefix of `value` over 1,024 threads (32 SIMD groups).
        inline uint qsa_exclusive_scan_1024(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b) {
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint g = partial_a[lane];
                partial_b[lane] = metal::simd_prefix_exclusive_sum(g);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // Inclusive prefix of `value` over 1,024 threads, also writing grand total.
        inline uint qsa_inclusive_scan_1024(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b,
            threadgroup uint& total_out) {
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint g = partial_a[lane];
                const uint g_pre = metal::simd_prefix_exclusive_sum(g);
                partial_b[lane] = g_pre;
                if (lane == 31u) {
                    total_out = g_pre + g;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + value + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // Highest bin (of `bins` in {1024, 2048}) containing the `target_k`-th
        // largest key given `above` keys in strictly higher buckets:
        // state[0] = bin, state[1] = keys strictly above it, state[2] = bin count.
        inline void qsa_find_bin_1024(
            threadgroup atomic_uint* hist, int bins, uint above, uint target_k,
            uint tid, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b, threadgroup uint* state) {
            const int per = bins / 1024;
            const int hi = bins - 1 - int(tid) * per;
            uint mine = 0u;
            for (int i = 0; i < per; ++i) {
                mine += atomic_load_explicit(&hist[hi - i], memory_order_relaxed);
            }
            const uint before = qsa_exclusive_scan_1024(mine, lane, simd, partial_a, partial_b) + above;
            if (before < target_k && before + mine >= target_k) {
                uint greater = before;
                for (int i = 0; i < per; ++i) {
                    const int b = hi - i;
                    const uint bucket = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (greater + bucket >= target_k) {
                        state[0] = uint(b);
                        state[1] = greater;
                        state[2] = bucket;
                        break;
                    }
                    greater += bucket;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // In-place ascending bitonic sort of 512 uint indices using 1,024 threads.
        inline void qsa_bitonic_sort_512_1024(threadgroup uint* sel_idx, uint tid) {
            for (uint k = 2u; k <= 512u; k <<= 1) {
                for (uint j = k >> 1; j > 0u; j >>= 1) {
                    if (tid < 256u) {
                        const uint i = ((tid & ~(j - 1u)) << 1) | (tid & (j - 1u));
                        const uint ixj = i | j;
                        const bool asc = (i & k) == 0u;
                        const uint a = sel_idx[i];
                        const uint b = sel_idx[ixj];
                        if ((a > b) == asc) {
                            sel_idx[i] = b;
                            sel_idx[ixj] = a;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    """

/// Single-TG 1,024-thread 3-pass 11-bit coalesced radix Top-512 + in-TG
/// ascending bitonic sort (`N <= 8,192` cached in registers for 1 DRAM read;
/// also handles arbitrary `N >= 512`). Shared with `Qwen4ExpWideSelect`.
let qwen4WideAscendingTopKSource = """
        constexpr int TOPK = 512;
        constexpr int THREADS = 1024;
        constexpr int BINS = 2048;
        constexpr int LOW_BINS = 1024;
        constexpr uint kSimdgroups = THREADS / 32;
        constexpr uint MAX_REG = 8u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.x;
        const uint rows = uint(scores_shape[1]);
        const uint K = uint(scores_shape[2]);
        if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
            return;
        }

        threadgroup atomic_uint hist[BINS];
        threadgroup uint sel_idx[TOPK];
        threadgroup uint partial_a[kSimdgroups];
        threadgroup uint partial_b[kSimdgroups];
        threadgroup uint state[4];
        threadgroup atomic_uint out_count;

        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        const device float* row_scores =
            scores + size_t(row) * size_t(scores_strides[1]);

        uint reg_keys[MAX_REG];
        const bool use_reg = (K <= uint(THREADS) * MAX_REG);
        uint reg_n = 0u;

        // Pass 1: top 11 bits (shift = 21, 2048 bins), stride-1 coalesced.
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                reg_keys[reg_n++] = key;
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        } else {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, 0u, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint d1 = state[0];
        const uint above1 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: middle 11 bits (shift = 10, 2048 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, above1, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint prefix22 = (d1 << 11) | state[0];
        const uint above2 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: low 10 bits (shift = 0, 1024 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        if (tid == 0u) {
            atomic_store_explicit(&out_count, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, LOW_BINS, above2, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint threshold = (prefix22 << 10) | state[0];
        const uint greater_total = state[1];
        const uint eq_total = state[2];
        const uint tie_budget = uint(TOPK) - greater_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 4: coalesced gather with exact (key desc, index desc) tie-breaking.
        if (eq_total <= tie_budget) {
            if (use_reg) {
                for (uint j = 0u; j < reg_n; ++j) {
                    if (reg_keys[j] >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = j * uint(THREADS) + tid;
                    }
                }
            } else {
                for (uint index = tid; index < K; index += uint(THREADS)) {
                    if (qwen4_ordered_key_32(row_scores[index]) >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = index;
                    }
                }
            }
        } else {
            uint tie_remaining = tie_budget;
            const int num_chunks = int((K + uint(THREADS) - 1u) / uint(THREADS));
            for (int c = num_chunks - 1; c >= 0; --c) {
                const uint index = uint(c) * uint(THREADS) + tid;
                const bool valid = index < K;
                const uint key = valid
                    ? (use_reg ? reg_keys[c & 7] : qwen4_ordered_key_32(row_scores[index]))
                    : 0u;
                if (valid && key > threshold) {
                    const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                    sel_idx[slot] = index;
                }
                if (tie_remaining > 0u) {
                    const bool is_eq = valid && (key == threshold);
                    const uint pre_inc = qsa_inclusive_scan_1024(
                        is_eq ? 1u : 0u, lane, simd, partial_a, partial_b, state[3]);
                    const uint chunk_eq = state[3];
                    if (is_eq && (chunk_eq - pre_inc) < tie_remaining) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = index;
                    }
                    tie_remaining = chunk_eq >= tie_remaining ? 0u : (tie_remaining - chunk_eq);
                    if (tie_remaining == 0u && greater_total == 0u) {
                        break;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qsa_bitonic_sort_512_1024(sel_idx, tid);
        device int* row_out = indices + size_t(row) * size_t(TOPK);
        if (tid < uint(TOPK)) {
            row_out[tid] = int(sel_idx[tid]);
        }
    """

/// Stage 1 of 2-stage multi-TG Top-512 (`N > 8,192`): `P` threadgroups per
/// row (`P = threadgroups_per_grid.x`, runtime grid dim) each compute exact
/// local top-512 `(ordered_key, index)` pairs under `(key desc, index desc)`.
/// Slices with `<= 512` elements (possible on short ragged rows in batched
/// wide select) copy directly and mark padding slots `idx = 0xFFFFFFFFu`.
/// Shared with `Qwen4ExpWideSelect`.
let qwen4TwoStageTopKStage1Source = """
        constexpr int TOPK = 512;
        constexpr int THREADS = 1024;
        constexpr int BINS = 2048;
        constexpr int LOW_BINS = 1024;
        constexpr uint kSimdgroups = THREADS / 32;
        constexpr uint MAX_REG = 4u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint p = threadgroup_position_in_grid.x;
        const uint P = threadgroups_per_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint rows = uint(scores_shape[1]);
        const uint K = uint(scores_shape[2]);
        if (row >= rows || p >= P || tid >= uint(THREADS) || K < uint(TOPK)) {
            return;
        }

        const uint slice_start = uint((ulong(p) * ulong(K)) / ulong(P));
        const uint slice_stop = uint((ulong(p + 1u) * ulong(K)) / ulong(P));
        const uint slice_count = slice_stop - slice_start;
        const device float* row_scores =
            scores + size_t(row) * size_t(scores_strides[1]);
        const size_t out_base = (size_t(row) * size_t(P) + size_t(p)) * size_t(TOPK);
        device uint* out_keys = stage1_keys + out_base;
        device uint* out_idx = stage1_indices + out_base;

        if (slice_count <= uint(TOPK)) {
            if (tid < uint(TOPK)) {
                if (tid < slice_count) {
                    const uint idx = slice_start + tid;
                    out_keys[tid] = qwen4_ordered_key_32(row_scores[idx]);
                    out_idx[tid] = idx;
                } else {
                    out_keys[tid] = 0u;
                    out_idx[tid] = 0xFFFFFFFFu;
                }
            }
            return;
        }

        threadgroup atomic_uint hist[BINS];
        threadgroup uint partial_a[kSimdgroups];
        threadgroup uint partial_b[kSimdgroups];
        threadgroup uint state[4];
        threadgroup atomic_uint out_count;

        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        uint reg_keys[MAX_REG];
        const bool use_reg = (slice_count <= uint(THREADS) * MAX_REG);
        uint reg_n = 0u;

        // Pass 1: top 11 bits (shift = 21, 2048 bins), stride-1 coalesced.
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                reg_keys[reg_n++] = key;
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        } else {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, 0u, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint d1 = state[0];
        const uint above1 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: middle 11 bits (shift = 10, 2048 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, above1, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint prefix22 = (d1 << 11) | state[0];
        const uint above2 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: low 10 bits (shift = 0, 1024 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        if (tid == 0u) {
            atomic_store_explicit(&out_count, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, LOW_BINS, above2, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint threshold = (prefix22 << 10) | state[0];
        const uint greater_total = state[1];
        const uint eq_total = state[2];
        const uint tie_budget = uint(TOPK) - greater_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 4: emit slice's exact local top-512 (key, original_index) pairs.
        if (eq_total <= tie_budget) {
            if (use_reg) {
                for (uint j = 0u; j < reg_n; ++j) {
                    const uint key = reg_keys[j];
                    if (key >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        out_keys[slot] = key;
                        out_idx[slot] = slice_start + j * uint(THREADS) + tid;
                    }
                }
            } else {
                for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                    const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                    if (key >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        out_keys[slot] = key;
                        out_idx[slot] = slice_start + off;
                    }
                }
            }
        } else {
            uint tie_remaining = tie_budget;
            const int num_chunks = int((slice_count + uint(THREADS) - 1u) / uint(THREADS));
            for (int c = num_chunks - 1; c >= 0; --c) {
                const uint off = uint(c) * uint(THREADS) + tid;
                const bool valid = off < slice_count;
                const uint key = valid
                    ? (use_reg ? reg_keys[c & 3] : qwen4_ordered_key_32(row_scores[slice_start + off]))
                    : 0u;
                if (valid && key > threshold) {
                    const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                    out_keys[slot] = key;
                    out_idx[slot] = slice_start + off;
                }
                if (tie_remaining > 0u) {
                    const bool is_eq = valid && (key == threshold);
                    const uint pre_inc = qsa_inclusive_scan_1024(
                        is_eq ? 1u : 0u, lane, simd, partial_a, partial_b, state[3]);
                    const uint chunk_eq = state[3];
                    if (is_eq && (chunk_eq - pre_inc) < tie_remaining) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        out_keys[slot] = key;
                        out_idx[slot] = slice_start + off;
                    }
                    tie_remaining = chunk_eq >= tie_remaining ? 0u : (tie_remaining - chunk_eq);
                    if (tie_remaining == 0u && greater_total == 0u) {
                        break;
                    }
                }
            }
        }
    """

/// Stage 2 of 2-stage multi-TG Top-512: 1 TG of 1,024 threads per row reduces
/// `P * 512 <= 16,384` L2-hot `(ordered_key, index)` pairs to the exact global
/// top-512 under `(key desc, index desc)` and bitonic-sorts indices ascending.
/// Shared by `Qwen4ExpDecodeSelector` and `Qwen4ExpWideSelect`.
let qwen4TwoStageTopKStage2Kernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending_stage2",
    inputNames: ["stage1_keys", "stage1_indices"],
    outputNames: ["indices"],
    source: """
            constexpr int TOPK = 512;
            constexpr int THREADS = 1024;
            constexpr int BINS = 2048;
            constexpr int LOW_BINS = 1024;
            constexpr uint kSimdgroups = THREADS / 32;

            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.x;
            const uint rows = uint(stage1_keys_shape[1]);
            const uint M = uint(stage1_keys_shape[2]);
            if (row >= rows || tid >= uint(THREADS) || M < uint(TOPK)) {
                return;
            }

            threadgroup atomic_uint hist[BINS];
            threadgroup uint sel_idx[TOPK];
            threadgroup uint partial_a[kSimdgroups];
            threadgroup uint partial_b[kSimdgroups];
            threadgroup uint state[4];
            threadgroup atomic_uint out_count;

            const uint lane = tid & 31u;
            const uint simd = tid >> 5;
            const device uint* row_keys =
                stage1_keys + size_t(row) * size_t(stage1_keys_strides[1]);
            const device uint* row_idx =
                stage1_indices + size_t(row) * size_t(stage1_indices_strides[1]);

            // Score radix Pass 1: top 11 bits (shift = 21).
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                if (row_idx[pos] != 0xFFFFFFFFu) {
                    atomic_fetch_add_explicit(&hist[row_keys[pos] >> 21], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin_1024(hist, BINS, 0u, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
            const uint d1 = state[0];
            const uint above1 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Score radix Pass 2: middle 11 bits (shift = 10).
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                if (row_idx[pos] != 0xFFFFFFFFu) {
                    const uint key = row_keys[pos];
                    if ((key >> 21) == d1) {
                        atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin_1024(hist, BINS, above1, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
            const uint prefix22 = (d1 << 11) | state[0];
            const uint above2 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Score radix Pass 3: low 10 bits (shift = 0).
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            if (tid == 0u) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                if (row_idx[pos] != 0xFFFFFFFFu) {
                    const uint key = row_keys[pos];
                    if ((key >> 10) == prefix22) {
                        atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin_1024(hist, LOW_BINS, above2, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
            const uint threshold = (prefix22 << 10) | state[0];
            const uint greater_total = state[1];
            const uint eq_total = state[2];
            const uint tie_budget = uint(TOPK) - greater_total;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (eq_total <= tie_budget) {
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = idx;
                    }
                }
            } else {
                // Exact (key desc, index desc) tie split: find the tie_budget-th
                // largest original index among entries with key == threshold via
                // 3-pass 11-bit radix on the distinct original indices.
                atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
                atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] == threshold) {
                        atomic_fetch_add_explicit(&hist[idx >> 21], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_find_bin_1024(hist, BINS, 0u, tie_budget, tid, lane, simd, partial_a, partial_b, state);
                const uint id1 = state[0];
                const uint iabove1 = state[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
                atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] == threshold && (idx >> 21) == id1) {
                        atomic_fetch_add_explicit(&hist[(idx >> 10) & 0x7FFu], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_find_bin_1024(hist, BINS, iabove1, tie_budget, tid, lane, simd, partial_a, partial_b, state);
                const uint iprefix22 = (id1 << 11) | state[0];
                const uint iabove2 = state[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] == threshold && (idx >> 10) == iprefix22) {
                        atomic_fetch_add_explicit(&hist[idx & 0x3FFu], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_find_bin_1024(hist, LOW_BINS, iabove2, tie_budget, tid, lane, simd, partial_a, partial_b, state);
                const uint idx_threshold = (iprefix22 << 10) | state[0];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu) {
                        const uint key = row_keys[pos];
                        if (key > threshold || (key == threshold && idx >= idx_threshold)) {
                            const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            sel_idx[slot] = idx;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            qsa_bitonic_sort_512_1024(sel_idx, tid);
            device int* row_out = indices + size_t(row) * size_t(TOPK);
            if (tid < uint(TOPK)) {
                row_out[tid] = int(sel_idx[tid]);
            }
        """,
    header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
    ensureRowContiguous: true
)

private let wideAscendingTopKKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending_wide",
    inputNames: ["scores"],
    outputNames: ["indices"],
    source: qwen4WideAscendingTopKSource,
    header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
    ensureRowContiguous: true
)

private let twoStageTopKStage1Kernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending_stage1",
    inputNames: ["scores"],
    outputNames: ["stage1_keys", "stage1_indices"],
    source: qwen4TwoStageTopKStage1Source,
    header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
    ensureRowContiguous: true
)
