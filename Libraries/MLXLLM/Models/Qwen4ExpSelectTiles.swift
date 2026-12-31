// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// The sparse attention's block selection in the same two launches with less idle work,
/// for one request (`Qwen4ExpDecodeSelector`) and for several (`Qwen4ExpWideSelect`).
///
/// - Scores: today every head has an 8 x 8 tile of its own whose eight query rows are
///   mostly empty (a window has one to four). Here a tile's rows are (query row, head),
///   two times four, so one product serves all heads, on many one-SIMD-group threadgroups
///   without a staged query strip. Each score is the same MMA chain over the same
///   operands (d = 0, 8, ..., 120), its heads added in the same order.
/// - Choice: the same 3-pass radix finds the 512th largest key. Then every chosen block
///   counts out its own place instead of being collected and sorted: about 13 barriers
///   instead of 68. Equal keys go to the highest indices, as today. One threadgroup a
///   row, so up to 8,192 blocks; beyond that today's two stages stay.
///
/// Same scores and blocks, compared at load (`check`). Off unless
/// `DARKBLOOM_QWEN4_SELECT_TILES=1`.
enum Qwen4ExpSelectTiles {
    static let environmentKey = "DARKBLOOM_QWEN4_SELECT_TILES"
    static let requested = Qwen4ExpEnvironment.processSnapshot[environmentKey] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var override: Bool?

    /// What the choice covers, and the query rows a window may have.
    static let blocks = 512 ... 8_192, queryRows = 1 ... 4
    private static let topK = 512, threads = 1_024

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdict: Bool?
    nonisolated(unsafe) private static var served = (scores: 0, choices: 0)
    /// Launches that took these kernels (graph-path evidence).
    static var calls: (scores: Int, choices: Int) { lock.withLock { served } }
    static func resetForTesting() { lock.withLock { verdict = nil } }

    /// Requested and equal to today's kernels, checked at load.
    static func active(_ dtype: DType) -> Bool {
        (override ?? requested) && dtype == .bfloat16 && lock.withLock { verdict } == true
    }

    // MARK: Sources

    private static let constants = """
        constexpr int BN = 8;
        constexpr int H = 4;
        constexpr int D = 128;
        constexpr float kInvSqrtD = 0.08838834764831845f;
        const float kSentinel = as_type<float>(uint(0xFF7FFFFF));
        const uint lane = thread_index_in_simdgroup;

        """

    private static let tiles = """
        // One SIMD group takes eight blocks for two query tokens: the tile's eight
        // query rows are (token, head), so one product serves all four heads.
        const int passes = (M + 1) / 2;
        const int tiles = ((N + BN - 1) / BN) * passes;
        using Frag = QsaBaseMMAFrag<float>;
        const short2 coord = Frag::get_coord(ushort(lane));
        const int sm = coord.y;
        const int sn = coord.x;
        const int h = sm & 3;
        for (int at = int(threadgroup_position_in_grid.x); at < tiles; at += int(threadgroups_per_grid.x)) {
            const int c_col = (at / passes) * BN;
            const int row = (at % passes) * 2 + (sm >> 2);
            const bool real = row < M;
            const device T* q = queries + ulong(h) * ulong(queries_strides[1])
                + ulong(real ? row : 0) * ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            float2 C = 0.0f;
            const int g0 = c_col + sn;
            const bool in0 = g0 < N, in1 = g0 + 1 < N;
            const device T* k0 = pooled + ulong(in0 ? g0 : 0) * ulong(D) + sm;
            const device T* k1 = pooled + ulong(in1 ? g0 + 1 : 0) * ulong(D) + sm;
            for (int d = 0; d < D; d += 8) {
                float2 B = float2(in0 ? static_cast<float>(k0[d]) : 0.0f, in1 ? static_cast<float>(k1[d]) : 0.0f);
                float2 A = real
                    ? float2(static_cast<float>(q[ulong(d + sn) * q_d]), static_cast<float>(q[ulong(d + sn + 1) * q_d]))
                    : float2(0.0f);
                Frag::mma(C, A, B, C);
            }
            const float2 part = metal::max(C, 0.0f);
            // Heads added in order, as before: this lane's partners differ in the head only.
            const ushort own = ushort(lane) & ushort(~6u);
            float2 acc = 0.0f;
            acc += simd_shuffle(part, ushort(own));
            acc += simd_shuffle(part, ushort(own | 2));
            acc += simd_shuffle(part, ushort(own | 4));
            acc += simd_shuffle(part, ushort(own | 6));
            if (h == 0 && real) {
                for (int e = 0; e < 2; ++e) {
                    const int col = g0 + e;
                    if (col < N) {
                        scores[size_t(row) * out_stride + size_t(col)] =
                            col >= (mask_off + row + 1) / 4 ? kSentinel : acc[e] * kInvSqrtD;
                    }
                }
            }
        }
        """

    static let scoresSource =
        constants + """
            const int M = int(queries_shape[2]);
            const int N = int(pooled_shape[2]);
            const size_t out_stride = size_t(N);
            const int mask_off = int(mask_q_offset[0]);

            """ + tiles

    static func rowsScoresSource(bindings: Int) -> String {
        let select = (1 ..< max(bindings, 1)).map {
            "if (batch_row == \($0)u) pooled = pooled\($0);"
        }.joined(separator: "\n")
        return constants + """
                const uint batch_row = threadgroup_position_in_grid.y;
                const device T* pooled = pooled0;
            \(select)
                queries += size_t(batch_row) * size_t(queries_strides[0]);
                const int M = int(queries_shape[2]);
                const size_t out_stride = size_t(row_params[0]);
                scores += size_t(batch_row) * size_t(M) * out_stride;
                const int N = int(row_params[1u + 2u * batch_row]);
                const int mask_off = int(row_params[2u + 2u * batch_row]);

            """ + tiles
    }

    /// `count`: the row's blocks.
    static func choiceSource(count: String) -> String {
        """
        constexpr uint TOPK = 512u;
        constexpr uint THREADS = 1024u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.x;
        const uint K = uint(\(count));
        if (row >= uint(scores_shape[1]) || tid >= THREADS || K < TOPK || K > THREADS * 8u) {
            return;
        }
        alignas(16) threadgroup atomic_uint high[2048];
        alignas(16) threadgroup atomic_uint middle[2048];
        alignas(16) threadgroup atomic_uint low[1024];
        alignas(16) threadgroup uint4 partial[32];
        alignas(16) threadgroup uint state[4];
        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        const device float* row_scores = scores + size_t(row) * size_t(scores_strides[1]);
        atomic_store_explicit(&high[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&high[tid + THREADS], 0, memory_order_relaxed);
        atomic_store_explicit(&middle[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&middle[tid + THREADS], 0, memory_order_relaxed);
        atomic_store_explicit(&low[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint keys[8];
        uint n = 0u;
        for (uint index = tid; index < K; index += THREADS) {
            const uint key = qwen4_ordered_key_32(row_scores[index]);
            keys[n++] = key;
            atomic_fetch_add_explicit(&high[key >> 21], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint3 a = qsa_find_bin_once(high, 2048, 0u, TOPK, tid, lane, simd, partial, state);
        for (uint j = 0u; j < n; ++j) {
            if ((keys[j] >> 21) == a.x) atomic_fetch_add_explicit(&middle[(keys[j] >> 10) & 0x7FFu], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint3 b = qsa_find_bin_once(middle, 2048, a.y, TOPK, tid, lane, simd, partial, state);
        const uint prefix = (a.x << 11) | b.x;
        for (uint j = 0u; j < n; ++j) {
            if ((keys[j] >> 10) == prefix) atomic_fetch_add_explicit(&low[keys[j] & 0x3FFu], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint3 c = qsa_find_bin_once(low, 1024, b.y, TOPK, tid, lane, simd, partial, state);
        const uint threshold = (prefix << 10) | c.x;
        const uint budget = TOPK - c.y;
        const uint rounds = (K + THREADS - 1u) / THREADS;
        uint above = 0u, equal = 0u;
        for (uint j = 0u; j < n; ++j) {
            above |= uint(keys[j] > threshold) << j;
            equal |= uint(keys[j] == threshold) << j;
        }
        uint ranks[8];
        if (c.z > budget) {
            // Equal keys: the highest indices first.
            qsa_ranks(equal, rounds, lane, simd, partial, ranks);
            for (uint j = 0u; j < n; ++j) {
                if (((equal >> j) & 1u) != 0u && c.z - ranks[j] >= budget) equal &= ~(1u << j);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint chosen = above | equal;
        qsa_ranks(chosen, rounds, lane, simd, partial, ranks);
        device int* row_out = indices + size_t(row) * size_t(TOPK);
        for (uint j = 0u; j < n; ++j) {
            if (((chosen >> j) & 1u) != 0u) row_out[ranks[j] - 1u] = int(j * THREADS + tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup_zero_arrays(tid, THREADS, high, middle, low, partial, state);
        """
    }

    private static let choiceHeader = """
        // Highest bin that holds the target-th largest key: (bin, keys above it, its keys).
        inline uint3 qsa_find_bin_once(
            threadgroup atomic_uint* hist, int bins, uint above, uint target_k, uint tid, uint lane,
            uint simd, threadgroup uint4* partial, threadgroup uint* state) {
            const int per = bins / 1024;
            const int hi = bins - 1 - int(tid) * per;
            uint mine = 0u;
            for (int i = 0; i < per; ++i) mine += atomic_load_explicit(&hist[hi - i], memory_order_relaxed);
            const uint pre = metal::simd_prefix_inclusive_sum(mine);
            if (lane == 31u) partial[simd].x = pre;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint before = pre - mine + metal::simd_sum(lane < simd ? partial[lane].x : 0u) + above;
            if (before < target_k && before + mine >= target_k) {
                uint greater = before;
                for (int i = 0; i < per; ++i) {
                    const uint bucket = atomic_load_explicit(&hist[hi - i], memory_order_relaxed);
                    if (greater + bucket >= target_k) { state[0] = uint(hi - i); state[1] = greater; state[2] = bucket; break; }
                    greater += bucket;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return uint3(state[0], state[1], state[2]);
        }

        // For up to eight rounds of 1,024 keys: how many flags lie at or before each
        // of this thread's keys, in index order. Counts travel as 16-bit halves.
        inline void qsa_ranks(
            uint flags, uint rounds, uint lane, uint simd, threadgroup uint4* partial, thread uint* ranks) {
            uint4 mine = uint4(0u);
            for (uint c = 0u; c < rounds; ++c) mine[c >> 1] += ((flags >> c) & 1u) << ((c & 1u) << 4);
            const uint4 pre = metal::simd_prefix_inclusive_sum(mine);
            if (lane == 31u) partial[simd] = pre;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint4 got = partial[lane];
            const uint4 at = pre + metal::simd_sum(lane < simd ? got : uint4(0u));
            const uint4 all = metal::simd_sum(got);
            uint base = 0u;
            for (uint c = 0u; c < rounds; ++c) {
                const uint shift = (c & 1u) << 4;
                ranks[c] = base + ((at[c >> 1] >> shift) & 0xFFFFu);
                base += (all[c >> 1] >> shift) & 0xFFFFu;
            }
        }

        """

    // MARK: Kernels

    nonisolated(unsafe) private static var rowsKernels: [Int: MLXFast.MLXFastKernel] = [:]
    private static func rowsKernel(bindings: Int) -> MLXFast.MLXFastKernel {
        lock.withLock {
            if let cached = rowsKernels[bindings] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "darkbloom_qwen4_qsa_indexer_score_tiles_rows\(bindings)",
                inputNames: ["queries"] + (0 ..< bindings).map { "pooled\($0)" } + ["row_params"],
                outputNames: ["scores"], source: rowsScoresSource(bindings: bindings),
                header: qwen4IndexerScoreHeader, ensureRowContiguous: true)
            rowsKernels[bindings] = kernel
            return kernel
        }
    }

    private static let aloneKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_indexer_score_tiles",
        inputNames: ["queries", "pooled", "mask_q_offset"], outputNames: ["scores"],
        source: scoresSource, header: qwen4IndexerScoreHeader, ensureRowContiguous: true)

    private static func choiceKernel(suffix: String = "", inputs: [String], count: String)
        -> MLXFast.MLXFastKernel
    {
        MLXFast.metalKernel(
            name: "darkbloom_qwen4_qsa_topk_ascending_counted" + suffix, inputNames: inputs,
            outputNames: ["indices"],
            source: choiceSource(count: count),
            header: qwen4IndexerScoreHeader + qwen4TopK1024Header + "\n" + choiceHeader,
            ensureRowContiguous: true)
    }
    private static let aloneChoiceKernel = choiceKernel(
        inputs: ["scores"], count: "scores_shape[2]")
    private static let rowsChoiceKernel = choiceKernel(
        suffix: "_rows", inputs: ["scores", "row_blocks"], count: "row_blocks[row]")

    // MARK: Launches

    /// One SIMD group for eight blocks and two query rows.
    private static func groups(blocks: Int, queryTokens: Int) -> Int {
        (blocks + 7) / 8 * ((queryTokens + 1) / 2)
    }

    /// Every row's scores `[1, rows * L, maxBlocks]`, as `Qwen4ExpWideSelect`'s kernel.
    static func scores(_ operands: Qwen4ExpBatchedSparseSelect.Operands) -> MLXArray {
        lock.withLock { served.scores += 1 }
        CBv2WayCounts.took(.selectTiles, operands.totalQueries)
        return rowsKernel(bindings: operands.bindings)(
            [operands.queries] + operands.keys + [operands.params],
            template: [("T", operands.dtype)],
            grid: (
                32 * groups(blocks: operands.maxBlocks, queryTokens: operands.queryTokens),
                operands.rows, 1
            ), threadGroup: (32, 1, 1),
            outputShapes: [[1, operands.totalQueries, operands.maxBlocks]],
            outputDTypes: [.float32])[0]
    }

    /// One request: `queries` `[1, 4, L, 128]`, `pooled` `[1, 1, blocks, 128]`.
    static func scores(
        queries: MLXArray, pooled: MLXArray, maskOffset: MLXArray, dtype: DType
    ) -> MLXArray {
        lock.withLock { served.scores += 1 }
        let (queryTokens, blocks) = (queries.dim(2), pooled.dim(2))
        CBv2WayCounts.took(.selectTiles, queryTokens)
        return aloneKernel(
            [queries, pooled, maskOffset], template: [("T", dtype)],
            grid: (32 * groups(blocks: blocks, queryTokens: queryTokens), 1, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[1, queryTokens, blocks]], outputDTypes: [.float32])[0]
    }

    /// `[1, rows, 512]` ascending from `[1, rows, blocks]`; `counts` where rows have
    /// fewer blocks than the longest. Every count must lie in `blocks`.
    static func choice(_ scores: MLXArray, counts: MLXArray? = nil) -> MLXArray {
        lock.withLock { served.choices += 1 }
        let rows = scores.dim(1)
        return (counts == nil ? aloneChoiceKernel : rowsChoiceKernel)(
            [scores] + (counts.map { [$0] } ?? []),
            grid: (threads * rows, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1, rows, topK]], outputDTypes: [.int32])[0]
    }

    // MARK: Load check

    /// Every binding class, one to four query rows and histories from one block above the
    /// budget to the longest one, against today's one-row kernels.
    @discardableResult
    static func check() -> Bool {
        if let known = lock.withLock({ verdict }) { return known }
        guard Device.defaultDevice().deviceType == .gpu else { return false }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let same =
            (try? withError { fault -> Bool in
                for (index, (blocks, queryTokens)) in [
                    ([513], 1), ([700, 2_049], 2), ([4_100, 600, 1_024], 3),
                    ([8_192, 513, 2_047, 1_500], 4), ([2_300, 560, 575], 2),
                ].enumerated() {
                    guard try probe(blocks: blocks, queryTokens: queryTokens, seed: 7_300 + index)
                    else { return false }
                    try fault.check()
                }
                return true
            }) ?? false
        lock.withLock { verdict = same }
        FileHandle.standardError.write(
            Data("[qwen4-select-tiles] \(same ? "on" : "off, bits differ")\n".utf8))
        return same
    }

    private static func probe(blocks: [Int], queryTokens: Int, seed: Int) throws -> Bool {
        let rows = blocks.indices.map { row -> (queries: MLXArray, pooled: MLXArray, offset: Int) in
            func random(_ shape: [Int], _ part: Int) -> MLXArray {
                MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed * 100 + row * 2 + part)))
                    .asType(.bfloat16)
            }
            return (
                random([1, queryTokens, 4, 128], 0), random([1, blocks[row], 128], 1),
                blocks[row] * 4 - queryTokens + row % 4
            )
        }
        func bits(_ scores: MLXArray) -> [UInt32] {
            scores.contiguous().asArray(Float.self).map(\.bitPattern)
        }
        let operands = Qwen4ExpBatchedSparseSelect.operands(
            indexQueries: rows.map(\.queries), pooled: rows.map(\.pooled),
            maskQOffsets: rows.map(\.offset))
        let joined = scores(operands)
        let chosen = choice(joined, counts: operands.rowBlocks)
        for (index, row) in rows.enumerated() {
            let today = try $override.withValue(false) { () -> (MLXArray, MLXArray)? in
                guard
                    let scores = Qwen4ExpDecodeSelector.scores(
                        queries: row.queries, pooledKeys: row.pooled, maskQOffset: row.offset),
                    let selected = Qwen4ExpDecodeSelector.ascendingTopK(scores)
                else { return nil }
                return (scores, selected)
            }
            guard let today else { return false }
            let alone = scores(
                queries: row.queries.transposed(0, 2, 1, 3).contiguous(),
                pooled: row.pooled.reshaped([1, 1, blocks[index], 128]),
                maskOffset: MLXArray([Int32(row.offset)]), dtype: .bfloat16)
            let from = index * queryTokens
            let want = bits(today.0)
            guard bits(alone) == want,
                bits(joined[0, from ..< from + queryTokens, 0 ..< blocks[index]]) == want,
                choice(alone).asArray(Int32.self) == today.1.asArray(Int32.self),
                chosen[0, from ..< from + queryTokens].contiguous().asArray(Int32.self)
                    == today.1.asArray(Int32.self)
            else { return false }
        }
        return true
    }
}
