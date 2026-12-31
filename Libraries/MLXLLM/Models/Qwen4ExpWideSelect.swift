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
    /// the wide kernels: an explicit non-empty
    /// `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE` value decides (an on word only),
    /// and when it is unset or empty the default-OFF
    /// `DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK` selects them for exact
    /// `qwen4_moe` / `qwen4_moe_text` on Apple M5 Ultra.
    static func applies(
        modelType: String?, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_"),
            Qwen4ExpDecodeSelector.enabled(environment: environment)
        else { return false }
        if let enabledOverride { return enabledOverride }
        if let raw = environment[environmentKey],
            !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return Qwen4ExpPlainLongCtxStack.onWord(raw)
        }
        return Qwen4ExpPlainLongCtxStack.qualified(
            modelType: modelType, gpu: gpu, environment: environment)
    }

    /// Production wiring for the wide arm. `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE`
    /// is a W16-02 managed key: its reviewed on token is exact `1` and its
    /// recognized restoring off words are `0`/`false`/`no`/`off`; the
    /// LaunchAgent forwards only canonical `1` or `0` and omits every other
    /// value. A reviewed on token takes the W16-02 gate (exact
    /// `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra); a recognized off word
    /// disables the wide kernels in foreground and installed service. When the
    /// key is unset, empty or omitted (unreviewed values are omitted by the
    /// LaunchAgent), the default-OFF `DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK`
    /// decides for the same exact model/chip scope, so foreground and
    /// installed-service behaviour match. Every other model, chip or
    /// stack-off value runs the parent path. Tests keep the
    /// `enabledOverride` hook.
    static func productionApplies(
        modelType: String?,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        if let enabledOverride { return applies(modelType: modelType, environment: environment) }
        if let raw = environment[environmentKey],
            !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            if Qwen4ExpProductionArms.isRestoringValue(key: environmentKey, raw: raw) {
                return false
            }
            if Qwen4ExpProductionArms.reviewedOnValue(key: environmentKey, raw: raw) != nil {
                return Qwen4ExpProductionGates.sparseSelectWideActive(
                    modelType: modelType, environment: environment, gpu: gpu)
            }
        }
        guard let modelType else { return false }
        return Qwen4ExpPlainLongCtxStack.qualified(
            modelType: modelType, gpu: gpu, environment: environment)
    }

    /// Blocks per SIMD-group subtile: 32, or `DARKBLOOM_QWEN4_QSA_ROWS_WIDE_BN` = 8 or 16, as
    /// `DARKBLOOM_QWEN4_QSA_WIDE_BN` for one request. Every key's arithmetic is the same.
    static let subtileBlocks: Int = {
        let raw = Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_QSA_ROWS_WIDE_BN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "8" ? 8 : raw == "16" ? 16 : 32
    }()
    /// SIMD groups per score threadgroup.
    static let simdgroups = 4
    static let scoreThreads = 32 * simdgroups
    /// Subtiles each SIMD group takes (the grid's width per row follows).
    static let defaultSubtilesPerSimdgroup = 2
    static let topKThreads = 1_024
    /// Below this many score threadgroups a small batch widens the grid by
    /// giving each SIMD group one subtile instead of two (same scores).
    static let adaptiveScoreThreadgroupTarget = 64

    /// Subtiles per SIMD group for a batch of `rows` rows with at most
    /// `maxBlocks` blocks: one when the default grid would leave the GPU
    /// under-used and the rows have more subtiles than one SIMD group wave,
    /// otherwise the default two. The grid changes only which threadgroups
    /// compute which subtiles; each score keeps the same bits.
    static func adaptiveSubtilesPerSimdgroup(rows: Int, maxBlocks: Int) -> Int {
        let subtiles = max(1, (maxBlocks + subtileBlocks - 1) / subtileBlocks)
        let perGroup = simdgroups * defaultSubtilesPerSimdgroup
        let groups = max(1, (subtiles + perGroup - 1) / perGroup)
        return rows * groups < adaptiveScoreThreadgroupTarget && subtiles > simdgroups
            ? 1 : defaultSubtilesPerSimdgroup
    }

    // MARK: Kernels

    /// The wide score kernel, one batch row per threadgroup y (stage B's
    /// row operands: `pooled0 ...`, `row_params`).
    static let scoreSource = scoreSource(blocks: subtileBlocks)

    static func scoreSource(blocks: Int) -> String {
        """
            constexpr int BN = \(blocks);
            constexpr int J = BN / 8;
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
                QsaMMATile<float, 1, J> C0;
                QsaMMATile<float, 1, J> C1;
                QsaMMATile<float, 1, J> C2;
                QsaMMATile<float, 1, J> C3;
                C0.clear();
                C1.clear();
                C2.clear();
                C3.clear();
                STEEL_PRAGMA_UNROLL
                for (int d = 0; d < D; d += 8) {
                    // Stage B's Bs tile element for block c_col + j * 8 + sn + e,
                    // dimension d + sm (zero past the row's blocks), read once for
                    // all four heads.
                    QsaMMATile<float, 1, J> Btile;
                    STEEL_PRAGMA_UNROLL
                    for (int j = 0; j < J; ++j) {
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
                    qsa_tile_matmad<float, 1, J, 1>(C0, Atile, Btile, C0);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 1 * D + d + sn]);
                    qsa_tile_matmad<float, 1, J, 1>(C1, Atile, Btile, C1);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 2 * D + d + sn]);
                    qsa_tile_matmad<float, 1, J, 1>(C2, Atile, Btile, C2);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 3 * D + d + sn]);
                    qsa_tile_matmad<float, 1, J, 1>(C3, Atile, Btile, C3);
                }
                // max(., 0) of each head, added in head order (stage B's Acc).
                QsaMMATile<float, 1, J> Acc;
                Acc.clear();
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C0.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C1.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C2.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C3.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < J; ++j) {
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
    }

    /// The score source for `bindings` pooled bindings: threadgroup y picks
    /// its row's binding (stage B's selection lines).
    static func scoresSource(bindings: Int, blocks: Int = subtileBlocks) -> String {
        let source = scoreSource(blocks: blocks)
        let anchor = "SELECT_ROW_BINDING"
        precondition(
            source.components(separatedBy: anchor).count == 2,
            "Qwen4 wide select: the score source moved")
        let select = (1 ..< bindings).map {
            "        if (batch_row == \($0)u) pooled = pooled\($0);"
        }.joined(separator: "\n")
        return source.replacingOccurrences(of: anchor, with: select)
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
    nonisolated(unsafe) private static var scoreKernels: [[Int]: MLXFast.MLXFastKernel] = [:]

    private static func scoreKernel(bindings: Int, blocks: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = scoreKernels[[bindings, blocks]] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "darkbloom_qwen4_qsa_indexer_score_wide_rows\(bindings)"
                    + (blocks == 32 ? "" : "_bn\(blocks)") + Qwen4ExpShortCode.suffix,
                inputNames: ["queries"] + (0 ..< bindings).map { "pooled\($0)" } + ["row_params"],
                outputNames: ["scores"], source: scoresSource(bindings: bindings, blocks: blocks),
                header: Qwen4ExpShortCode.header(qwen4IndexerScoreHeader),
                ensureRowContiguous: true)
            scoreKernels[[bindings, blocks]] = kernel
            return kernel
        }
    }

    private static let topKKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_ascending_wide_rows",
        inputNames: ["scores", "row_blocks"], outputNames: ["indices"], source: topKSource,
        header: qwen4IndexerScoreHeader + qwen4TopK1024Header, ensureRowContiguous: true)

    static let topKStage1Kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_ascending_wide_rows_stage1",
        inputNames: ["scores", "row_blocks"], outputNames: ["stage1_keys", "stage1_indices"],
        source: topKStage1Source,
        header: qwen4IndexerScoreHeader + qwen4TopK1024Header, ensureRowContiguous: true)

    /// Score threadgroups per row for rows of at most `maxBlocks` blocks.
    static func threadgroupsPerRow(
        maxBlocks: Int, subtilesPerSimdgroup: Int, blocks: Int = subtileBlocks
    ) -> Int {
        let subtiles = (maxBlocks + blocks - 1) / blocks
        let perThreadgroup = simdgroups * max(1, subtilesPerSimdgroup)
        return max(1, (subtiles + perThreadgroup - 1) / perThreadgroup)
    }

    /// The scores alone, with any block size (tests).
    static func scores(
        _ operands: Qwen4ExpBatchedSparseSelect.Operands, subtilesPerSimdgroup: Int, blocks: Int
    ) -> MLXArray {
        let groups = threadgroupsPerRow(
            maxBlocks: operands.maxBlocks, subtilesPerSimdgroup: subtilesPerSimdgroup,
            blocks: blocks)
        return scoreKernel(bindings: operands.bindings, blocks: blocks)(
            [operands.queries] + operands.keys + [operands.params],
            template: [("T", operands.dtype)],
            grid: (groups * scoreThreads, operands.rows, 1), threadGroup: (scoreThreads, 1, 1),
            outputShapes: [[1, operands.totalQueries, operands.maxBlocks]],
            outputDTypes: [.float32])[0]
    }

    static func selectedBlocks(
        scores: MLXArray, rowBlocks: MLXArray, totalRows: Int, maxBlocks: Int
    ) -> MLXArray {
        reduceBlocks(
            scores: scores, counts: rowBlocks, totalRows: totalRows,
            partitions: Qwen4ExpDecodeSelector.topKPartitions(blocks: maxBlocks), replacement: nil)
    }

    /// Stage B's selection (`Qwen4ExpBatchedSparseSelect.select`) on the
    /// wide kernels: every row's scores `[1, rows * L, maxBlocks]` fp32 (row r,
    /// query col's first `N_r` columns) and its 512 blocks `[1, rows * L, 512]`
    /// int32 ascending, from stage B's operands.
    static func select(
        _ operands: Qwen4ExpBatchedSparseSelect.Operands,
        subtilesPerSimdgroup: Int = defaultSubtilesPerSimdgroup, keyMajorBank: Int? = nil,
        longBank: ObjectIdentifier? = nil, bitmap: Bool = false, streamEnabled: Bool? = nil
    ) -> (scores: MLXArray, selected: MLXArray) {
        // Ahead of the key-major scores, which three requests take by default.
        if !bitmap, longBank == nil, streamEnabled != true, operands.overlays == nil,
            Qwen4ExpSelectTiles.active(operands.dtype),
            Qwen4ExpSelectTiles.queryRows.contains(operands.queryTokens)
        {
            return selectOnTiles(operands)
        }
        if let bank = keyMajorBank, (0 ..< 10).contains(bank), keyMajorEligible(operands) {
            let result = selectScored(
                operands, subtilesPerSimdgroup: subtilesPerSimdgroup, kernel: keyMajorKernel,
                longBank: longBank, bitmap: bitmap)
            if traceKeyMajor { keyMajorNotice(bank: bank, op: operands, wide: true) }
            return result
        }
        return selectScored(
            operands, subtilesPerSimdgroup: subtilesPerSimdgroup,
            kernel: scoreKernel(bindings: operands.bindings, blocks: subtileBlocks),
            longBank: longBank, bitmap: bitmap,
            stream: !bitmap && longBank == nil && keyMajorBank == nil
                && (streamEnabled
                    ?? (Qwen4ExpSelectorStream.enabledInProcess()
                        && Qwen4ExpSelectorStream.verifiedBatched(
                            dtype: operands.dtype, bindings: operands.bindings)))
        )
    }

    /// `Qwen4ExpSelectTiles`' scores, and its choice where that covers every row.
    private static func selectOnTiles(_ operands: Qwen4ExpBatchedSparseSelect.Operands)
        -> (scores: MLXArray, selected: MLXArray)
    {
        let scores = Qwen4ExpSelectTiles.scores(operands)
        let partitions = Qwen4ExpDecodeSelector.topKPartitions(blocks: operands.maxBlocks)
        if partitions == 1,
            operands.blocks.allSatisfy({ Qwen4ExpSelectTiles.blocks.contains($0) })
        {
            return (scores, Qwen4ExpSelectTiles.choice(scores, counts: operands.rowBlocks))
        }
        return (
            scores,
            reduceBlocks(
                scores: scores, counts: operands.rowBlocks, totalRows: operands.totalQueries,
                partitions: partitions, replacement: nil)
        )
    }

    private static func selectScored(
        _ operands: Qwen4ExpBatchedSparseSelect.Operands, subtilesPerSimdgroup: Int,
        kernel: MLXFast.MLXFastKernel, longBank: ObjectIdentifier?, bitmap: Bool = false,
        stream: Bool = false
    ) -> (scores: MLXArray, selected: MLXArray) {
        let totalRows = operands.totalQueries
        let groups = threadgroupsPerRow(
            maxBlocks: operands.maxBlocks, subtilesPerSimdgroup: subtilesPerSimdgroup)
        let scores =
            stream
            ? Qwen4ExpSelectorStream.batchedScores(operands)
            : kernel(
                [operands.queries] + operands.keys + [operands.params],
                template: [("T", operands.dtype)],
                grid: (groups * scoreThreads, operands.rows, 1),
                threadGroup: (scoreThreads, 1, 1),
                outputShapes: [[1, totalRows, operands.maxBlocks]],
                outputDTypes: [.float32])[0]
        if let longBank,
            let selected = Qwen4ExpLongTopK.current?.select(
                scores, operands, bank: longBank, wide: true)
        {
            return (scores, selected)
        }
        let partitions = Qwen4ExpDecodeSelector.topKPartitions(blocks: operands.maxBlocks)
        let replacement =
            bitmap
            ? Qwen4ExpBlockBitmap.kernel(
                rows: operands.rows, width: operands.queryTokens, blocks: operands.blocks,
                partitions: partitions) : nil
        let selected = reduceBlocks(
            scores: scores, counts: operands.rowBlocks, totalRows: totalRows,
            partitions: partitions, replacement: replacement)
        return (scores, selected)
    }

    /// Both scoring pipelines produce contiguous FP32 scores and the same
    /// per-query counts. Preserve these inputs and replace only the reducer.
    static func reduceBlocks(
        scores: MLXArray, counts: MLXArray, totalRows: Int, partitions: Int,
        replacement: MLXFast.MLXFastKernel?
    ) -> MLXArray {
        let selected: MLXArray
        if partitions == 1 {
            selected =
                (replacement ?? topKKernel)(
                    [scores, counts],
                    grid: (topKThreads * totalRows, 1, 1),
                    threadGroup: (topKThreads, 1, 1),
                    outputShapes: [[1, totalRows, Qwen4ExpBatchedSparseSelect.topK]],
                    outputDTypes: [.int32])[0]
        } else {
            let stage1 = topKStage1Kernel(
                [scores, counts],
                grid: (partitions * topKThreads, totalRows, 1),
                threadGroup: (topKThreads, 1, 1),
                outputShapes: [
                    [1, totalRows, partitions * Qwen4ExpBatchedSparseSelect.topK],
                    [1, totalRows, partitions * Qwen4ExpBatchedSparseSelect.topK],
                ],
                outputDTypes: [.uint32, .uint32])
            selected =
                (replacement ?? qwen4TwoStageTopKStage2Kernel)(
                    [stage1[0], stage1[1]],
                    grid: (topKThreads * totalRows, 1, 1),
                    threadGroup: (topKThreads, 1, 1),
                    outputShapes: [[1, totalRows, Qwen4ExpBatchedSparseSelect.topK]],
                    outputDTypes: [.int32])[0]
        }
        return selected
    }

    /// `select` from the rows' selection inputs (tests and the self-check).
    static func select(
        indexQueries: [MLXArray], pooled: [MLXArray], maskQOffsets: [Int],
        subtilesPerSimdgroup: Int = defaultSubtilesPerSimdgroup,
        streamEnabled: Bool? = nil
    ) -> (scores: MLXArray, selected: MLXArray) {
        select(
            Qwen4ExpBatchedSparseSelect.operands(
                indexQueries: indexQueries, pooled: pooled, maskQOffsets: maskQOffsets),
            subtilesPerSimdgroup: subtilesPerSimdgroup, streamEnabled: streamEnabled)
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
    static func preCheck(
        dtypes: [DType], verify: Bool = false, adaptiveGrid: Bool = false
    ) -> (checked: Int, failed: Int) {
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
                let grids =
                    adaptiveGrid
                    ? [1, defaultSubtilesPerSimdgroup] : [defaultSubtilesPerSimdgroup]
                let same =
                    grids.allSatisfy { subtiles in
                        Qwen4ExpBatchedSparseSelect.checkRows(bindings: bindings).allSatisfy {
                            rows in
                            check(
                                dtype: dtype, blocks: Array(counts.prefix(rows)),
                                seed: 59 + UInt64(bindings * 10 + rows),
                                subtilesPerSimdgroup: subtiles)
                        }
                    }
                    && (!verify
                        || grids.allSatisfy { subtiles in
                            check(
                                dtype: dtype, blocks: Array(counts.prefix(bindings)),
                                seed: 109 + UInt64(bindings * 10), queryTokens: 4,
                                subtilesPerSimdgroup: subtiles)
                        })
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

/// Compute scores with keys on MMA rows and (position, head) on columns.
/// This changes the operand order. Only a model that passed the score and
/// top-k comparisons on the installed GPU may opt in to this variant.
extension Qwen4ExpWideSelect {
    static let keyMajorKey = "DARKBLOOM_QWEN4_QSA_B3_K_FIRST"

    static func keyMajorRequested(
        _ c: Qwen4ExpTextConfiguration, environment: [String: String], gpu: String, arch: String,
        wide: Bool = true
    ) -> Bool {
        // Match the two reviewed W41-11 profiles. Explicit off, malformed tokens,
        // implicit wide stacks and conflicting modes keep the parent.
        let permitted =
            wide
            ? environment[environmentKey] == "1"
            : environment[environmentKey] == nil
        guard permitted, environment["DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK"] == nil,
            environment[Qwen4ExpBlockBitmap.key] == nil,
            c.layerTypes.count == 40,
            c.layerTypes.enumerated().allSatisfy({
                $0.element == ($0.offset % 4 == 3 ? "qwen_sparse_attention" : "linear_attention")
            })
        else { return false }
        return environment[keyMajorKey] == "1"
            && gpu == "Apple M5 Ultra" && arch == "applegpu_g17d"
            && (c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text")
            && c.hiddenLayers == 40 && c.hiddenSize == 2048 && c.vocabularySize == 248_320
            && !c.tieWordEmbeddings && c.numExperts == 256 && c.numExpertsPerTok == 8
            && c.moeIntermediateSize == 512 && c.sharedExpertIntermediateSize == 512
            && c.attentionHeads == 16 && c.kvHeads == 2 && c.headDim == 256
            && c.indexerNHeads == 4 && c.indexerKVHeads == 1 && c.indexerHeadDim == 128
            && c.indexerCompressRatio == 4 && c.indexerBudget == 2048
    }

    static func keyMajorShape(
        rows: Int, width: Int, bindings: Int, dtype: DType, blocks: [Int]
    ) -> Bool {
        rows == 3 && (width == 1 || width == 2) && bindings == 4 && dtype == .bfloat16
            && blocks.count == 3 && blocks.allSatisfy { (513 ... 98_304).contains($0) }
    }

    private static let keyMajorKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_wide_b3_k_first_v1",
        inputNames: ["queries", "pooled0", "pooled1", "pooled2", "pooled3", "row_params"],
        outputNames: ["scores"], source: keyMajorSource,
        header: qwen4IndexerScoreHeader, ensureRowContiguous: true)

    private static let keyMajorSource = """
            constexpr int BN = 32;
            constexpr int SGS = 4;
            constexpr int D = 128;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));
            const uint batch_row = threadgroup_position_in_grid.y;
            const uint tg_n = threadgroup_position_in_grid.x;
            const uint tgs_n = threadgroups_per_grid.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_position_in_threadgroup.x;
            const ushort lane = ushort(thread_index_in_simdgroup);
            const device T* pooled = pooled0;
            if (batch_row == 1u) pooled = pooled1;
            if (batch_row == 2u) pooled = pooled2;
            if (batch_row == 3u) pooled = pooled3;
            const int M = int(queries_shape[2]);
            const int N = int(row_params[1u + 2u * batch_row]);
            const int mask_off = int(row_params[2u + 2u * batch_row]);
            const size_t out_stride = size_t(row_params[0]);
            const int subtiles = (N + BN - 1) / BN;
            // This condition is uniform across the full 128-thread group.
            if (int(tg_n) * SGS >= subtiles) return;

            // Stage [d, position * 4 + head] once. Each thread owns one d.
            // Each position is local to this request. Missing M=1 columns
            // never issue a second-position load, even at a binding edge.
            alignas(16) threadgroup T strip[D * 8];
            const size_t base = size_t(batch_row) * size_t(queries_strides[0])
                              + size_t(tid) * size_t(queries_strides[3]);
            STEEL_PRAGMA_UNROLL
            for (int c = 0; c < 8; ++c) {
                T v = T(0);
                if (c / 4 < M) {
                    v = queries[base + size_t(c % 4) * size_t(queries_strides[1])
                                     + size_t(c / 4) * size_t(queries_strides[2])];
                }
                strip[tid * 8u + uint(c)] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(lane);
            const int sm = int(coord.y);
            const int sn = int(coord.x);
            const int pos = sn / 4;
            const ushort neighbor = ushort(lane ^ 1u);
            scores += size_t(batch_row) * size_t(M) * out_stride;
            for (int st = int(tg_n) * SGS + int(sg); st < subtiles; st += int(tgs_n) * SGS) {
                const int first = st * BN;
                QsaMMATile<float, 4, 1> C;
                C.clear();
                STEEL_PRAGMA_UNROLL
                for (int d = 0; d < D; d += 8) {
                    QsaMMATile<float, 4, 1> Ktile;
                    STEEL_PRAGMA_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const int key = first + j * 8 + sm;
                        STEEL_PRAGMA_UNROLL
                        for (int e = 0; e < 2; ++e) {
                            // Scalar pairs do not require extra alignment of sliced pools.
                            Ktile.frag_at(j, 0)[e] = key < N
                                ? float(pooled[size_t(key) * D + size_t(d + sn + e)]) : 0.0f;
                        }
                    }
                    QsaMMATile<float, 1, 1> Qtile;
                    STEEL_PRAGMA_UNROLL
                    for (int e = 0; e < 2; ++e) {
                        Qtile.frag_at(0, 0)[e] = float(strip[(d + sm) * 8 + sn + e]);
                    }
                    qsa_tile_matmad<float, 4, 1, 1>(C, Ktile, Qtile, C);
                }
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const int key = first + j * 8 + sm;
                    const float h0 = metal::max(C.frag_at(j, 0)[0], 0.0f);
                    const float h1 = metal::max(C.frag_at(j, 0)[1], 0.0f);
                    // Adjacent lanes share sm and pos. All lanes exchange both
                    // values before any tail, width or writer predicate.
                    const float h2 = simd_shuffle(h0, neighbor);
                    const float h3 = simd_shuffle(h1, neighbor);
                    if ((sn % 4) == 0 && pos < M && key < N) {
                        float acc = 0.0f;
                        acc += h0;
                        acc += h1;
                        acc += h2;
                        acc += h3;
                        const bool masked = key >= (mask_off + pos + 1) / 4;
                        scores[size_t(pos) * out_stride + size_t(key)] =
                            masked ? kSentinel : acc * kInvSqrtD;
                    }
                }
            }
        \(KernelScratch.clear("strip"))
        """

    // Narrow and wide have separate selection kernels. This variant replaces
    // only scoring for plain D=1, keeping the narrow parent's top-k untouched.
    static func plainKeyMajorScores(
        _ op: Qwen4ExpBatchedSparseSelect.Operands, bank: Int? = nil
    ) -> MLXArray {
        let groups = threadgroupsPerRow(
            maxBlocks: op.maxBlocks, subtilesPerSimdgroup: defaultSubtilesPerSimdgroup)
        let result = keyMajorKernel(
            [op.queries] + op.keys + [op.params], template: [("T", op.dtype)],
            grid: (groups * scoreThreads, op.rows, 1),
            threadGroup: (scoreThreads, 1, 1),
            outputShapes: [[1, op.totalQueries, op.maxBlocks]],
            outputDTypes: [.float32])[0]
        if let bank, traceKeyMajor { keyMajorNotice(bank: bank, op: op, wide: false) }
        return result
    }

    // This function is called only during model preparation or in the GPU tests.
    // Both arms consume identical operands and the parent's unchanged top-k.
    static func keyMajorParity(
        width: Int, counts: [Int], subtiles: Int = defaultSubtilesPerSimdgroup,
        tied: Bool = false, wide: Bool = true
    ) -> Bool {
        guard wide || (width == 1 && subtiles == defaultSubtilesPerSimdgroup),
            keyMajorShape(
                rows: counts.count, width: width, bindings: 4, dtype: .bfloat16, blocks: counts)
        else { return false }
        return
            (try? withError { fault -> Bool in
                var queries: [MLXArray] = []
                var pools: [MLXArray] = []
                var offsets: [Int] = []
                for (r, count) in counts.enumerated() {
                    let seed = UInt64(0xB300 + width * 17 + r * 3)
                    let shape = [1, width, 4, 128]
                    queries.append(
                        tied && r == 1
                            ? MLXArray.zeros(shape, dtype: .bfloat16)
                            : MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16))
                    let bank = MLXRandom.normal(
                        [1, count + 13, 128], key: MLXRandom.key(seed + 1)
                    ).asType(.bfloat16)
                    pools.append(bank[0..., 0 ..< count, 0...])
                    offsets.append(count * 4 - width + r - (r == 2 ? 11 : 0))
                }
                let op = Qwen4ExpBatchedSparseSelect.operands(
                    indexQueries: queries, pooled: pools, maskQOffsets: offsets)
                guard keyMajorEligible(op) else { return false }
                typealias ResultPair = (scores: MLXArray, selected: MLXArray)
                let ref: ResultPair
                let trial: ResultPair
                if wide {
                    ref = select(op, subtilesPerSimdgroup: subtiles)
                    trial = selectScored(
                        op, subtilesPerSimdgroup: subtiles, kernel: keyMajorKernel, longBank: nil)
                } else {
                    ref = Qwen4ExpBatchedSparseSelect.select(op)
                    let scores = plainKeyMajorScores(op)
                    trial = (scores, Qwen4ExpBatchedSparseSelect.narrowSelection(scores, op))
                }
                try fault.check()
                try checkedEval(ref.selected)
                try checkedEval(trial.selected)
                for (r, n) in counts.enumerated() {
                    let positions = (r * width) ..< ((r + 1) * width)
                    let a = ref.scores[0, positions, 0 ..< n]
                    let b = trial.scores[0, positions, 0 ..< n]
                    try checkedEval(a)
                    try checkedEval(b)
                    let x = a.asArray(Float.self).map(\.bitPattern)
                    let y = b.asArray(Float.self).map(\.bitPattern)
                    guard x.count == n * width && x == y
                    else { return false }
                }
                try fault.check()
                let baseline = ref.selected.asArray(Int32.self)
                let candidate = trial.selected.asArray(Int32.self)
                try fault.check()
                return baseline.count == 3 * width * 512 && baseline == candidate
            }) ?? false
    }

    static func keyMajorEligible(_ op: Qwen4ExpBatchedSparseSelect.Operands) -> Bool {
        keyMajorShape(
            rows: op.rows, width: op.queryTokens, bindings: op.bindings, dtype: op.dtype,
            blocks: op.blocks)
    }

    static func prepareKeyMajor(
        _ configuration: Qwen4ExpTextConfiguration, wide: Bool, parentOK: Bool
    ) -> Bool {
        guard parentOK, Device.defaultDevice().deviceType == .gpu,
            keyMajorRequested(
                configuration, environment: Qwen4ExpEnvironment.snapshot,
                gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture, wide: wide),
            Qwen4ExpBatchedSparseSelect.verified(dtype: .bfloat16, rows: 3),
            !wide || verified(dtype: .bfloat16, bindings: 4)
        else { return false }
        for width in (wide ? [1, 2] : [1]) {
            for grid in (wide ? [1, 2] : [defaultSubtilesPerSimdgroup]) {
                for counts in [[513, 576, 547], [8_193, 8_189, 8_151], [75_044, 75_010, 75_006]] {
                    guard
                        keyMajorParity(
                            width: width, counts: counts, subtiles: grid,
                            tied: counts[0] == 513, wide: wide)
                    else { return false }
                }
            }
        }
        return true
    }

    // Direct-process diagnostics only. A scheduled score is not a committed round.
    private static let traceKeyMajor =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_B3_K_FIRST_TRACE"] == "1"

    private static func keyMajorNotice(
        bank: Int, op: Qwen4ExpBatchedSparseSelect.Operands, wide: Bool
    ) {
        let stamp = Int64(Date().timeIntervalSince1970 * 1_000_000)
        let line =
            "CBV2_QSA_K_FIRST_V2 wide=\(wide ? 1 : 0) planned_rows=3 width=\(op.queryTokens)"
            + " bank=\(bank) blocks=\(op.blocks[0]),\(op.blocks[1]),\(op.blocks[2])"
            + " unix_us=\(stamp)\n"
        try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
    }
}
