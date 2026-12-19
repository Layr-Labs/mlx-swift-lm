// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Wide selection for the batched sparse decode rows (Qwen4 A3B, opt-in):
/// stage B's one score launch and one top-k launch per QSA layer
/// (`Qwen4ExpBatchedSparseSelect`), with kernels that spread a long row's
/// work over more of the GPU. The same scores and the same 512 blocks.
///
/// At long context the selection grows with the row: stage B's score kernel
/// is a grid of 64-block tiles whose threadgroups each stage the query strip
/// and a 64-key tile in threadgroup memory (~26 KB: one threadgroup of two
/// SIMD groups per core), and its top-k is one 256-thread threadgroup per row
/// reading every score six times.
///
/// - Score: four SIMD groups per threadgroup share one staging of the query
///   strip (stage B's `As`, the same rows and zero padding). Each SIMD group
///   takes 32-block subtiles in a grid-stride loop and loads each key
///   fragment straight from the row's pooled view (the values stage B's `Bs`
///   tile holds, zero past the row's blocks) once for all four heads. Every
///   head runs the same 8 x 8 MMA chain on the same operands in the same
///   order (d = 0, 8, ..., 120); `max(., 0)` of each head is then added in
///   head order, with the same mask and scale: every score has the same bits.
///   Threadgroup memory is the 8.3 KB query strip only.
/// - Top-k: 1,024-thread coalesced stride-1 3-pass 11-bit radix
///   (`shift = 21, 10, 0`, 2,048 bins in 8 KB TG mem) + coalesced gather +
///   in-TG ascending bitonic sort, preserving exact `(key desc, index desc)`
///   tie-breaking; for `maxBlocks > 8,192`, 2-stage multi-TG parallel Top-K
///   (`P = min(32, (maxBlocks + 2047) / 2048)` TGs per row, runtime grid dim).
/// - Launches per QSA layer: two up to 8,192 blocks (score, top-k), three
///   above 8,192 (score, stage-1 local top-512, stage-2 global top-512). No
///   threadgroup waits on another.
///
/// Each kind (dtype, binding class) checks itself against the one-row
/// kernels at load, bit for bit (every row's scores and blocks); an
/// unchecked or mismatched kind keeps stage B's kernels. Off by default:
/// `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE` = an on word (`1/true/yes/on`, read
/// once) takes it wherever stage B selects (A3B).
enum Qwen4ExpWideSelect {
    static let environmentKey = "DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE"

    /// Tests only: the switch for models built in this scope (nil: the
    /// environment's).
    @TaskLocal static var enabledOverride: Bool?

    /// Whether a model of `modelType` that batches its sparse rows' selection
    /// (`Qwen4ExpBatchedSparseSelect.applies`, checked by the caller) takes
    /// the wide kernels: an on word only.
    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_"),
            Qwen4ExpDecodeSelector.enabled(environment: environment)
        else { return false }
        if let enabledOverride { return enabledOverride }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    /// Blocks per SIMD-group subtile.
    static let subtileBlocks = 32
    /// SIMD groups per score threadgroup.
    static let simdgroups = 4
    static let scoreThreads = 32 * simdgroups
    /// Subtiles each SIMD group takes (the grid's width per row follows).
    static let defaultSubtilesPerSimdgroup = 2
    static let topKThreads = 1_024

    // MARK: Kernels

    /// The wide score kernel, one batch row per threadgroup y (stage B's
    /// row operands: `pooled0 ...`, `row_params`).
    static let scoreSource = """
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
            // Threadgroup y is the batch row: its pooled binding, block count,
            // mask offset, queries and output row (stage B's operands).
            const uint batch_row = threadgroup_position_in_grid.y;
            const device T* pooled = pooled0;
        SELECT_ROW_BINDING
            queries += size_t(batch_row) * size_t(queries_strides[0]);
            const int M = int(queries_shape[2]);
            const size_t out_stride = size_t(row_params[0]);
            scores += size_t(batch_row) * size_t(M) * out_stride;
            const int N = int(row_params[1u + 2u * batch_row]);
            const int mask_off = int(row_params[2u + 2u * batch_row]);
            const int subtiles = (N + BN - 1) / BN;
            // The dispatch has exactly 32 * SGS threads (`scoreThreads`).
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (int(tg_n) * SGS >= subtiles) {
                return;
            }
            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            // Every binding is row-contiguous [1, 1, N, 128] (ensureRowContiguous).
            const ulong k_n = ulong(D);

            // Stage B's query strip: rows 0 ..< M of every head, rows M ..< 8 zero.
            alignas(16) threadgroup T As[8 * LDA];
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
                    // Stage B's Bs tile element for block c_col + j * 8 + sn + e,
                    // dimension d + sm (zero past the row's blocks), read once for
                    // all four heads.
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
                    // Each head's chain: stage B's A fragment, the same MMA.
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
                // max(., 0) of each head, added in head order (stage B's Acc).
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
                            scores[size_t(row) * out_stride + size_t(col)] =
                                masked ? kSentinel : frag[e] * kInvSqrtD;
                        }
                    }
                }
            }
            threadgroup_clear(tid, uint(32 * SGS), As);
        """

    /// The score source for `bindings` pooled bindings: threadgroup y picks
    /// its row's binding (stage B's selection lines).
    static func scoresSource(bindings: Int) -> String {
        let anchor = "SELECT_ROW_BINDING"
        precondition(
            scoreSource.components(separatedBy: anchor).count == 2,
            "Qwen4 wide select: the score source moved")
        let select = (1 ..< bindings).map {
            "        if (batch_row == \($0)u) pooled = pooled\($0);"
        }.joined(separator: "\n")
        return scoreSource.replacingOccurrences(of: anchor, with: select)
    }

    /// 1,024-thread 3-pass 11-bit coalesced ascending top-k reading each
    /// flattened query row's block count from `row_blocks`.
    static let topKSource: String = {
        let old = "const uint K = uint(scores_shape[2]);"
        precondition(
            qwen4WideAscendingTopKSource.components(separatedBy: old).count == 2,
            "Qwen4 wide select: the top-k source moved")
        return qwen4WideAscendingTopKSource.replacingOccurrences(
            of: old, with: "const uint K = uint(row_blocks[row]);")
    }()

    /// Stage 1 of 2-stage multi-TG top-k reading each flattened query row's
    /// block count from `row_blocks` (short ragged rows with `slice_count <= 512`
    /// copy directly and mark padding `idx = 0xFFFFFFFFu`).
    static let topKStage1Source: String = {
        let old = "const uint K = uint(scores_shape[2]);"
        precondition(
            qwen4TwoStageTopKStage1Source.components(separatedBy: old).count == 2,
            "Qwen4 wide select: the stage-1 top-k source moved")
        return qwen4TwoStageTopKStage1Source.replacingOccurrences(
            of: old, with: "const uint K = uint(row_blocks[row]);")
    }()

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var scoreKernels: [Int: MLXFast.MLXFastKernel] = [:]

    private static func scoreKernel(bindings: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = scoreKernels[bindings] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "darkbloom_qwen4_qsa_indexer_score_wide_rows\(bindings)",
                inputNames: ["queries"] + (0 ..< bindings).map { "pooled\($0)" } + ["row_params"],
                outputNames: ["scores"], source: scoresSource(bindings: bindings),
                header: qwen4IndexerScoreHeader, ensureRowContiguous: true)
            scoreKernels[bindings] = kernel
            return kernel
        }
    }

    private static let topKKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_ascending_wide_rows",
        inputNames: ["scores", "row_blocks"], outputNames: ["indices"], source: topKSource,
        header: qwen4IndexerScoreHeader + qwen4TopK1024Header, ensureRowContiguous: true)

    private static let topKStage1Kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_ascending_wide_rows_stage1",
        inputNames: ["scores", "row_blocks"], outputNames: ["stage1_keys", "stage1_indices"],
        source: topKStage1Source,
        header: qwen4IndexerScoreHeader + qwen4TopK1024Header, ensureRowContiguous: true)

    /// Score threadgroups per row for rows of at most `maxBlocks` blocks.
    static func threadgroupsPerRow(maxBlocks: Int, subtilesPerSimdgroup: Int) -> Int {
        let subtiles = (maxBlocks + subtileBlocks - 1) / subtileBlocks
        let perThreadgroup = simdgroups * max(1, subtilesPerSimdgroup)
        return max(1, (subtiles + perThreadgroup - 1) / perThreadgroup)
    }

    /// Stage B's selection (`Qwen4ExpBatchedSparseSelect.select`) on the
    /// wide kernels: every row's scores `[1, rows * L, maxBlocks]` fp32 (row r,
    /// query col's first `N_r` columns) and its 512 blocks `[1, rows * L, 512]`
    /// int32 ascending, from stage B's operands.
    static func select(
        _ operands: Qwen4ExpBatchedSparseSelect.Operands,
        subtilesPerSimdgroup: Int = defaultSubtilesPerSimdgroup
    ) -> (scores: MLXArray, selected: MLXArray) {
        let totalRows = operands.totalQueries
        let groups = threadgroupsPerRow(
            maxBlocks: operands.maxBlocks, subtilesPerSimdgroup: subtilesPerSimdgroup)
        let scores = scoreKernel(bindings: operands.bindings)(
            [operands.queries] + operands.keys + [operands.params],
            template: [("T", operands.dtype)],
            grid: (groups * scoreThreads, operands.rows, 1),
            threadGroup: (scoreThreads, 1, 1),
            outputShapes: [[1, totalRows, operands.maxBlocks]],
            outputDTypes: [.float32])[0]
        let partitions = Qwen4ExpDecodeSelector.topKPartitions(blocks: operands.maxBlocks)
        let selected: MLXArray
        if partitions == 1 {
            selected =
                topKKernel(
                    [scores, operands.rowBlocks],
                    grid: (topKThreads * totalRows, 1, 1),
                    threadGroup: (topKThreads, 1, 1),
                    outputShapes: [[1, totalRows, Qwen4ExpBatchedSparseSelect.topK]],
                    outputDTypes: [.int32])[0]
        } else {
            let stage1 = topKStage1Kernel(
                [scores, operands.rowBlocks],
                grid: (partitions * topKThreads, totalRows, 1),
                threadGroup: (topKThreads, 1, 1),
                outputShapes: [
                    [1, totalRows, partitions * Qwen4ExpBatchedSparseSelect.topK],
                    [1, totalRows, partitions * Qwen4ExpBatchedSparseSelect.topK],
                ],
                outputDTypes: [.uint32, .uint32])
            selected =
                qwen4TwoStageTopKStage2Kernel(
                    [stage1[0], stage1[1]],
                    grid: (topKThreads * totalRows, 1, 1),
                    threadGroup: (topKThreads, 1, 1),
                    outputShapes: [[1, totalRows, Qwen4ExpBatchedSparseSelect.topK]],
                    outputDTypes: [.int32])[0]
        }
        return (scores, selected)
    }

    /// `select` from the rows' selection inputs (tests and the self-check).
    static func select(
        indexQueries: [MLXArray], pooled: [MLXArray], maskQOffsets: [Int],
        subtilesPerSimdgroup: Int = defaultSubtilesPerSimdgroup
    ) -> (scores: MLXArray, selected: MLXArray) {
        select(
            Qwen4ExpBatchedSparseSelect.operands(
                indexQueries: indexQueries, pooled: pooled, maskQOffsets: maskQOffsets),
            subtilesPerSimdgroup: subtilesPerSimdgroup)
    }

    // MARK: Self-check

    typealias Kind = Qwen4ExpBatchedSparseSelect.Kind

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Kind: Bool] = [:]

    /// A kind's verdict (nil: not checked in this process; serving never
    /// checks on first use).
    static func verdict(_ kind: Kind) -> Bool? { lock.withLock { verdicts[kind] } }

    /// Tests only.
    static func resetVerdictsForTesting() { lock.withLock { verdicts = [:] } }

    /// Whether the wide kernels serve this binding class at `dtype`.
    static func verified(dtype: DType, bindings: Int) -> Bool {
        verdict(Kind(dtype: String(describing: dtype), bindings: bindings)) == true
    }

    /// The wide kernels against the one-row ones (`Qwen4ExpDecodeSelector
    /// .scores` then `.ascendingTopK`), bit for bit (each row's scores and
    /// blocks), on the given rows.
    static func check(
        queries: [MLXArray], pooled: [MLXArray], offsets: [Int],
        subtilesPerSimdgroup: Int = defaultSubtilesPerSimdgroup
    ) -> Bool {
        let wide = select(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets,
            subtilesPerSimdgroup: subtilesPerSimdgroup)
        var references: [(MLXArray, MLXArray)] = []
        for row in queries.indices {
            guard
                let scores = Qwen4ExpDecodeSelector.scores(
                    queries: queries[row], pooledKeys: pooled[row], maskQOffset: offsets[row]),
                let selected = Qwen4ExpDecodeSelector.ascendingTopK(scores)
            else { return false }
            references.append((scores, selected))
        }
        eval(wide.scores, wide.selected)
        for reference in references { eval(reference.0, reference.1) }
        let queryTokens = queries[0].dim(1)
        for row in queries.indices {
            let count = pooled[row].dim(1)
            let base = row * queryTokens
            let end = base + queryTokens
            guard
                wide.scores[0, base ..< end, 0 ..< count].asArray(Float.self).map(\.bitPattern)
                    == references[row].0.asArray(Float.self).map(\.bitPattern),
                wide.selected[0, base ..< end].asArray(Int32.self)
                    == references[row].1.asArray(Int32.self)
            else { return false }
        }
        return true
    }

    /// `check` on fixed random rows of the given block counts (and tails).
    static func check(
        dtype: DType, blocks: [Int], seed: UInt64,
        queryTokens: Int = 1,
        subtilesPerSimdgroup: Int = defaultSubtilesPerSimdgroup
    ) -> Bool {
        var queries: [MLXArray] = []
        var pooled: [MLXArray] = []
        var offsets: [Int] = []
        for (row, count) in blocks.enumerated() {
            let key = seed + UInt64(row) * 3
            queries.append(
                MLXRandom.normal(
                    [
                        1, queryTokens, Qwen4ExpBatchedSparseSelect.heads,
                        Qwen4ExpBatchedSparseSelect.headDim,
                    ],
                    key: MLXRandom.key(key)
                ).asType(dtype))
            pooled.append(
                MLXRandom.normal(
                    [1, count, Qwen4ExpBatchedSparseSelect.headDim], key: MLXRandom.key(key + 1)
                ).asType(dtype))
            offsets.append(count * 4 - queryTokens + row % 4)
        }
        return check(
            queries: queries, pooled: pooled, offsets: offsets,
            subtilesPerSimdgroup: subtilesPerSimdgroup)
    }

    /// Load-time self-check of every binding class at `dtypes` (stage B's
    /// row counts per class, block counts past one SIMD group's loop).
    /// Returns (kinds checked, failed); nothing on another GPU.
    static func preCheck(dtypes: [DType], verify: Bool = false) -> (checked: Int, failed: Int) {
        guard Qwen4ExpBatchedSparseQSA.architectureVerified,
            Device.defaultDevice().deviceType == .gpu
        else { return (0, 0) }
        let counts = [513, 9_217, 700, 2_049, 4_100, 1_024, 2_047, 600]
        var checked = 0
        var failed = 0
        for dtype in dtypes {
            for bindings in Qwen4ExpBatchedSparseSelect.bindingClasses {
                let kind = Kind(dtype: String(describing: dtype), bindings: bindings)
                checked += 1
                if !verify, let known = verdict(kind) {
                    if !known { failed += 1 }
                    continue
                }
                let same =
                    Qwen4ExpBatchedSparseSelect.checkRows(bindings: bindings).allSatisfy {
                        rows in
                        check(
                            dtype: dtype, blocks: Array(counts.prefix(rows)),
                            seed: 59 + UInt64(bindings * 10 + rows))
                    }
                    && (!verify
                        || check(
                            dtype: dtype, blocks: Array(counts.prefix(bindings)),
                            seed: 109 + UInt64(bindings * 10), queryTokens: 4))
                lock.withLock { verdicts[kind] = same }
                if !same { failed += 1 }
            }
        }
        return (checked, failed)
    }
}

/// Selections the wide kernels served (tests).
enum Qwen4ExpWideSelectInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func record() { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }
}
