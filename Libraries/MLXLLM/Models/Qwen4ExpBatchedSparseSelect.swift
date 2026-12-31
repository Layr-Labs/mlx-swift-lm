// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Batched sparse rows, stage B (Qwen4 A3B, `qwen4_moe`): the deferred
/// decode rows of a multirow step (`Qwen4ExpBatchedSparseQSA`) select their
/// blocks in ONE score launch and ONE top-k launch instead of two per row.
///
/// Today every sparse decode row runs `Qwen4ExpDecodeSelector`'s narrow score
/// kernel over its own pooled index keys (a grid of 64-block tiles) and its
/// ascending top-k (one threadgroup). Here the score kernel binds every
/// row's existing logical pooled view as its own input (binding classes 1,
/// 2, 4, 8; no copy, no state moved) with each row's block count and mask
/// offset in a small array; threadgroup y is the row, which takes its
/// row's keys, queries and output offset, then runs the one-row source
/// unchanged (tiles past its own blocks return). The top-k kernel is the
/// one-row source reading each row's block count instead of the scores'
/// width. Every row's threadgroups run today's instructions on today's
/// bytes: the same scores and the same 512 blocks, BIT-IDENTICAL per row.
/// Each kind (dtype, binding class) checks itself against the one-row
/// kernels at load, on the GPUs stage A runs on; an unchecked or mismatched
/// kind keeps the per-row selection (and the row today's path).
///
/// Decode and MTP verify windows (1 ... 6 query columns per row); requires
/// stage A. `DARKBLOOM_QWEN4_SPARSE_ROWS_SELECT_BATCH=0` (also
/// `false/no/off`, read once) keeps each row's selection in its own call; an
/// on word extends it to Flash-Next where stage A runs.
///
/// Two bounded, default-OFF arms on the wide selection, both exact-model/
/// chip gated in the caller:
/// - `DARKBLOOM_QWEN4_QSA_BATCHED_HEADPACK=1` hands multirow selection to the
///   batched coalesced head-packed kernel (`Qwen4ExpBatchedHeadpack`), which
///   has the per-row wide kernel's bits; an unchecked kind falls back to
///   `Qwen4ExpWideSelect`, then the narrow kernel.
/// - `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH=1` (requires batched headpack
///   plus the reviewed W12E pair `QSA_HEADPACK_SCORE=32`, `QSA_POOLED_OVERLAY=1`)
///   lets a row carry its overlay blocks; unverified overlay kinds still run
///   the parent selection over the exact merged base+overlay key bank and the
///   parent paths' outputs are unchanged.
enum Qwen4ExpBatchedSparseSelect {
    static let environmentKey = "DARKBLOOM_QWEN4_SPARSE_ROWS_SELECT_BATCH"

    /// Tests only: the switch for models built in this scope (nil: the
    /// environment's).
    @TaskLocal static var enabledOverride: Bool?

    /// Whether a model of `modelType` batches its sparse rows' selection:
    /// never without stage A (`Qwen4ExpBatchedSparseQSA.applies`); an off
    /// word never; an on word every Qwen4 family; unset A3B only.
    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_"),
            Qwen4ExpDecodeSelector.enabled(environment: environment),
            Qwen4ExpBatchedSparseQSA.applies(modelType: modelType, environment: environment)
        else { return false }
        if let enabledOverride { return enabledOverride && modelType.hasPrefix("qwen4_moe") }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }

    static let topK = Qwen4ExpDecodeSelector.topK
    static let headDim = Qwen4ExpNativeIndexer.headDim
    static let heads = Qwen4ExpNativeIndexer.indexerHeads
    static let bindingClasses = [1, 2, 4, 8]

    static func bindingClass(rows: Int) -> Int? { bindingClasses.first { $0 >= rows } }

    /// Whether today's selection of this decode or MTP verify row is the
    /// narrow score kernel then the ascending top-k (`Qwen4ExpGatheredQSA
    /// .decodeSelectedBlocks` / `.verifySelectedBlocks` with `decodeSelector`):
    /// `indexQueries` `[1, L, 4, 128]` (`L = 1 ... 8`), `pooled` `[1, N, 128]`
    /// with `N >= 512` (and past the 512-block budget for `L > 1`).
    static func eligible(
        decodeSelector: Bool, indexQueries: MLXArray, pooled: MLXArray, maskQOffset: Int,
        indexerHeadDim: Int, totalBlocks: Int? = nil,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let blocks = totalBlocks ?? pooled.dim(1)
        guard decodeSelector,
            Qwen4ExpNativeIndexer.matchesScoreGeometry(
                queryHeads: indexQueries.ndim == 4 ? indexQueries.dim(2) : 0,
                headDim: indexerHeadDim),
            Qwen4ExpNativeIndexer.scoresEnabled(environment: environment),
            !Qwen4ExpSteelIndexer.isEnabled(environment: environment),
            Qwen4ExpNativeIndexer.topKEnabled(environment: environment),
            maskQOffset >= 0, indexQueries.ndim == 4, indexQueries.dim(0) == 1,
            (1 ... Qwen4ExpDecodeSelector.maxQueries).contains(indexQueries.dim(1)),
            indexQueries.dim(2) == heads, indexQueries.dim(3) == headDim,
            pooled.ndim == 3, pooled.dim(0) == 1, pooled.dim(2) == headDim,
            pooled.dim(1) > 0, pooled.dim(1) <= blocks,
            blocks >= topK,
            indexQueries.dim(1) == 1 || (blocks > topK && (maskQOffset + 1) / 4 > topK)
        else { return false }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(indexQueries.dtype)
        return Qwen4ExpNativeSparseGQA.matchesDtype(dtype)
            && Qwen4ExpNativeSparseGQA.matchesDtype(
                Qwen4ExpNativeSparseGQA.activationType(pooled.dtype))
    }

    // MARK: Kernels

    /// The narrow score source with threadgroup y as the batch row: the
    /// row's pooled binding (`pooled0 ...`), its block count and mask
    /// offset (`row_params[1 + 2 row ...]`), its queries (`M = queries_shape[2]`
    /// query columns scored together from one pooled-key read) and its output
    /// rows (`M * row_params[0]` floats per batch row, stride `row_params[0]`),
    /// then the one-row code unchanged. Every size is a runtime value: a
    /// template per width would compile a new kernel whenever the widest row
    /// gains a block.
    static func scoresSource(bindings: Int) -> String {
        var text = qwen4NarrowScoreSource
        func replace(_ old: String, _ new: String) {
            precondition(
                text.components(separatedBy: old).count == 2,
                "Qwen4 batched sparse select: the narrow score source moved")
            text = text.replacingOccurrences(of: old, with: new)
        }
        let select = (1 ..< bindings).map {
            "        if (batch_row == \($0)u) pooled = pooled\($0);"
        }.joined(separator: "\n")
        replace(
            "const uint tile_n = threadgroup_position_in_grid.x;",
            """
            const uint tile_n = threadgroup_position_in_grid.x;
                    // Qwen4ExpBatchedSparseSelect: threadgroup y is the batch row.
                    const uint batch_row = threadgroup_position_in_grid.y;
                    const device T* pooled = pooled0;
            \(select)
                    queries += size_t(batch_row) * size_t(queries_strides[0]);
                    scores += size_t(batch_row) * size_t(queries_shape[2]) * size_t(row_params[0]);
            """)
        replace(
            "const int N = int(pooled_shape[2]);",
            "const int N = int(row_params[1u + 2u * batch_row]);")
        replace(
            "const int mask_off = int(mask_q_offset[0]);",
            "const int mask_off = int(row_params[2u + 2u * batch_row]);")
        // Every binding is row-contiguous `[1, 1, N, 128]` (ensureRowContiguous),
        // as the one-row input is: these are its strides.
        replace("const ulong k_n = ulong(pooled_strides[2]);", "const ulong k_n = ulong(D);")
        replace("const ulong k_d = ulong(pooled_strides[3]);", "const ulong k_d = 1;")
        // Output scores are `[1, rows * M, maxBlocks]`, so each query column's
        // row stride is `maxBlocks` (`row_params[0]`), not the row's own `N`.
        replace(
            "scores[size_t(row) * size_t(N) + size_t(col)] =",
            "scores[size_t(row) * size_t(row_params[0]) + size_t(col)] =")
        return text
    }

    /// The ascending top-k source reading each row's block count.
    static let topKSource: String = {
        let old = "const uint K = uint(scores_shape[2]);"
        precondition(
            qwen4AscendingTopKSource.components(separatedBy: old).count == 2,
            "Qwen4 batched sparse select: the top-k source moved")
        return qwen4AscendingTopKSource.replacingOccurrences(
            of: old, with: "const uint K = uint(row_blocks[row]);")
    }()

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var scoreKernels: [Int: MLXFast.MLXFastKernel] = [:]

    private static func scoreKernel(bindings: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = scoreKernels[bindings] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "darkbloom_qwen4_qsa_indexer_score_narrow_rows\(bindings)",
                inputNames: ["queries"] + (0 ..< bindings).map { "pooled\($0)" } + ["row_params"],
                outputNames: ["scores"], source: scoresSource(bindings: bindings),
                header: qwen4IndexerScoreHeader, ensureRowContiguous: true)
            scoreKernels[bindings] = kernel
            return kernel
        }
    }

    static let topKKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_ascending_rows",
        inputNames: ["scores", "row_blocks"], outputNames: ["indices"], source: topKSource,
        header: qwen4IndexerScoreHeader, ensureRowContiguous: true)

    /// The score and top-k launches' operands for a call's rows (also the
    /// wide kernels', `Qwen4ExpWideSelect`).
    struct Operands {
        let rows: Int
        let queryTokens: Int
        let bindings: Int
        let dtype: DType
        /// `[rows, 4, queryTokens, 128]`.
        let queries: MLXArray
        /// One `[1, 1, N_r, 128]` base-pooled view per row, padded to
        /// `bindings` by repeating row 0's. For an overlay row `N_r` is its
        /// base blocks.
        let keys: [MLXArray]
        /// `[maxBlocks, N_0, maskQOffset_0, N_1, ...]`.
        let params: MLXArray
        let blocks: [Int]
        let maxBlocks: Int
        /// Per-row overlay views padded to `bindings`, only when an overlay
        /// arm is active (`nil` on the parent path).
        let overlays: [MLXArray]?
        /// Per-row base blocks (overlay start); `nil` without `overlays`.
        let rowBases: [Int]?
        /// Per-row mask offsets, only kept for the exact merged fallback.
        let maskQOffsets: [Int]?

        /// Total flattened query rows across the batch (`rows * queryTokens`).
        var totalQueries: Int { rows * queryTokens }

        /// `[N_0, ..., N_1, ...]` int32 (each row's block count repeated
        /// `queryTokens` times, for the flattened top-k input).
        var rowBlocks: MLXArray {
            MLXArray(blocks.flatMap { repeatElement(Int32($0), count: queryTokens) })
        }
    }

    /// The one-row calls' operands (`Qwen4ExpDecodeSelector.scores`), every
    /// row's in one launch. `overlays`, when present, gives each row either
    /// its base+overlay view (`baseBlocks` base blocks in `pooled`, `count`
    /// overlay blocks) or nil for a base-only row; `blocks` and `params` then
    /// carry the total block count.
    static func operands(
        indexQueries: [MLXArray], pooled: [MLXArray], maskQOffsets: [Int],
        overlays: [Qwen4ExpBatchedRowOverlay?]? = nil, joined: MLXArray? = nil
    ) -> Operands {
        let rows = indexQueries.count
        guard let bindings = bindingClass(rows: rows), pooled.count == rows,
            maskQOffsets.count == rows, rows > 0,
            overlays == nil || overlays?.count == rows
        else { preconditionFailure("Qwen4 batched sparse select: \(rows) rows") }
        let queryTokens = indexQueries[0].dim(1)
        precondition(
            (1 ... Qwen4ExpDecodeSelector.maxQueries).contains(queryTokens)
                && indexQueries.allSatisfy { $0.shape == [1, queryTokens, heads, headDim] },
            "Qwen4 batched sparse select: mismatched query shapes")
        let dtype = Qwen4ExpNativeSparseGQA.activationType(indexQueries[0].dtype)
        precondition(joined.map { $0.shape == [rows, heads, queryTokens, headDim] } ?? true)
        let queries =
            joined?.asType(dtype)
            ?? concatenated(
                indexQueries.map { $0.transposed(0, 2, 1, 3).asType(dtype) }, axis: 0)
        let baseKeys = pooled.map { $0.reshaped([1, 1, $0.dim(1), headDim]).asType(dtype) }
        guard let overlays else {
            var keys = baseKeys
            let blocks = pooled.map { $0.dim(1) }
            let maxBlocks = blocks.max()!
            keys.append(contentsOf: repeatElement(keys[0], count: bindings - rows))
            let params = MLXArray(
                [Int32(maxBlocks)]
                    + zip(blocks, maskQOffsets).flatMap { [Int32($0), Int32(clamping: $1)] })
            return Operands(
                rows: rows, queryTokens: queryTokens, bindings: bindings, dtype: dtype,
                queries: queries, keys: keys, params: params, blocks: blocks,
                maxBlocks: maxBlocks, overlays: nil, rowBases: nil, maskQOffsets: nil)
        }
        var blocks: [Int] = []
        var rowBases: [Int] = []
        var overlayKeys: [MLXArray] = []
        blocks.reserveCapacity(rows)
        rowBases.reserveCapacity(rows)
        overlayKeys.reserveCapacity(rows)
        for row in 0 ..< rows {
            let base = pooled[row].dim(1)
            if let ov = overlays[row] {
                precondition(
                    ov.baseBlocks == base && ov.count > 0
                        && ov.overlay.ndim == 3 && ov.overlay.dim(0) == 1
                        && ov.overlay.dim(2) == headDim && ov.overlay.dim(1) >= ov.count
                        && ov.baseBlocks + ov.count == (maskQOffsets[row] + queryTokens) / 4,
                    "Qwen4 batched sparse select: overlay row shape")
                blocks.append(ov.baseBlocks + ov.count)
                rowBases.append(ov.baseBlocks)
                overlayKeys.append(
                    ov.overlay.reshaped([1, 1, ov.overlay.dim(1), headDim]).asType(dtype))
            } else {
                blocks.append(base)
                rowBases.append(base)
                overlayKeys.append(baseKeys[row])
            }
        }
        var keys = baseKeys
        keys.append(contentsOf: repeatElement(keys[0], count: bindings - rows))
        overlayKeys.append(
            contentsOf: repeatElement(overlayKeys[0], count: bindings - rows))
        let maxBlocks = blocks.max()!
        let params = MLXArray(
            [Int32(maxBlocks)]
                + zip(blocks, maskQOffsets).flatMap { [Int32($0), Int32(clamping: $1)] })
        return Operands(
            rows: rows, queryTokens: queryTokens, bindings: bindings, dtype: dtype,
            queries: queries, keys: keys, params: params, blocks: blocks,
            maxBlocks: maxBlocks, overlays: overlayKeys, rowBases: rowBases,
            maskQOffsets: maskQOffsets)
    }

    /// Every row's scores `[1, rows * L, maxBlocks]` fp32 (row r, query
    /// col's first `N_r` columns are its scores; the rest are never written or
    /// read) and its 512 blocks `[1, rows * L, 512]` int32 ascending.
    /// `indexQueries` `[1, L, 4, 128]`, `pooled` `[1, N_r, 128]`, each
    /// `eligible`. `wide` (`Qwen4ExpWideSelect`, opt-in): the wide kernels
    /// where their kind is verified, the same scores and blocks.
    /// `batchedHeadpack` (opt-in `Qwen4ExpBatchedHeadpack`, requires `wide`):
    /// the batched coalesced head-packed kernels where their kind is verified;
    /// `overlays` rows otherwise run the parent selection over the merged key
    /// bank.
    static func select(
        indexQueries: [MLXArray], pooled: [MLXArray], maskQOffsets: [Int], wide: Bool = false,
        wideAdaptive: Bool = false, overlays: [Qwen4ExpBatchedRowOverlay?]? = nil,
        batchedHeadpack: Int? = nil, keyMajorBank: Int? = nil, longBank: ObjectIdentifier? = nil,
        bitmap: Bool = false, score3Bank: ObjectIdentifier? = nil, joined: MLXArray? = nil
    ) -> (scores: MLXArray, selected: MLXArray) {
        select(
            operands(
                indexQueries: indexQueries, pooled: pooled, maskQOffsets: maskQOffsets,
                overlays: overlays, joined: joined),
            wide: wide, wideAdaptive: wideAdaptive, batchedHeadpack: batchedHeadpack,
            keyMajorBank: keyMajorBank,
            longBank: longBank, bitmap: bitmap, score3Bank: score3Bank)
    }

    /// `select` from prepared operands.
    static func select(
        _ operands: Operands, wide: Bool = false, wideAdaptive: Bool = false,
        batchedHeadpack: Int? = nil,
        keyMajorBank: Int? = nil, longBank: ObjectIdentifier? = nil,
        bitmap: Bool = false, score3Bank: ObjectIdentifier? = nil
    ) -> (
        scores: MLXArray, selected: MLXArray
    ) {
        if let variant = batchedHeadpack, wide, !bitmap, longBank == nil, keyMajorBank == nil,
            Qwen4ExpBatchedHeadpack.verified(
                dtype: operands.dtype, bindings: operands.bindings, variant: variant,
                overlays: operands.overlays != nil)
        {
            Qwen4ExpBatchedHeadpackInvocation.record()
            return Qwen4ExpBatchedHeadpack.select(operands, variant: variant)
        }
        if operands.overlays != nil {
            return selectMergedOverlay(operands, wide: wide, wideAdaptive: wideAdaptive)
        }
        if wide, Qwen4ExpWideSelect.verified(dtype: operands.dtype, bindings: operands.bindings) {
            Qwen4ExpWideSelectInvocation.record()
            let subtiles =
                wideAdaptive
                ? Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(
                    rows: operands.rows, maxBlocks: operands.maxBlocks)
                : Qwen4ExpWideSelect.defaultSubtilesPerSimdgroup
            return Qwen4ExpWideSelect.select(
                operands, subtilesPerSimdgroup: subtiles, keyMajorBank: keyMajorBank,
                longBank: longBank, bitmap: bitmap)
        }
        // Keep plain's single-stage parent top-k. Never rescue a failed wide verdict.
        if !wide, let bank = keyMajorBank, (0 ..< 10).contains(bank),
            operands.queryTokens == 1, Qwen4ExpWideSelect.keyMajorEligible(operands)
        {
            let scores = Qwen4ExpWideSelect.plainKeyMajorScores(operands, bank: bank)
            let selected =
                longTopKSelection(scores, operands, longBank: longBank)
                ?? narrowSelection(scores, operands)
            return (scores, selected)
        }
        if !wide, !bitmap, !wideAdaptive, longBank == nil, keyMajorBank == nil,
            let score3Bank, let active = Qwen4ExpScore3.current,
            let packed = active.select(operands, bank: score3Bank)
        {
            return packed
        }
        let tiles =
            (operands.maxBlocks + Qwen4ExpDecodeSelector.scoreBlocksPerThreadgroup - 1)
            / Qwen4ExpDecodeSelector.scoreBlocksPerThreadgroup
        let totalQueries = operands.totalQueries
        let scores = scoreKernel(bindings: operands.bindings)(
            [operands.queries] + operands.keys + [operands.params],
            template: [("T", operands.dtype)],
            grid: (tiles * Qwen4ExpDecodeSelector.scoreThreads, operands.rows, 1),
            threadGroup: (Qwen4ExpDecodeSelector.scoreThreads, 1, 1),
            outputShapes: [[1, totalQueries, operands.maxBlocks]], outputDTypes: [.float32])[0]
        if !wide, !bitmap, !wideAdaptive, longBank == nil, keyMajorBank == nil,
            let score3Bank,
            let selected = Qwen4ExpScore3.current?.rank(scores, operands, bank: score3Bank)
        {
            return (scores, selected)
        }
        // Explicit P0 uses the narrow scorer. A wide self-check failure
        // must still fall back to the original narrow reducer.
        if bitmap, !wide {
            let partitions = Qwen4ExpDecodeSelector.topKPartitions(blocks: operands.maxBlocks)
            if let kernel = Qwen4ExpBlockBitmap.kernel(
                rows: operands.rows, width: operands.queryTokens, blocks: operands.blocks,
                partitions: partitions)
            {
                return (
                    scores,
                    Qwen4ExpWideSelect.reduceBlocks(
                        scores: scores, counts: operands.rowBlocks, totalRows: totalQueries,
                        partitions: partitions, replacement: kernel)
                )
            }
        }
        let selected =
            longTopKSelection(scores, operands, longBank: longBank)
            ?? narrowSelection(scores, operands)
        return (scores, selected)
    }

    static func longTopKSelection(
        _ scores: MLXArray, _ operands: Operands, longBank: ObjectIdentifier?
    ) -> MLXArray? {
        guard let longBank else { return nil }
        return Qwen4ExpLongTopK.current?.select(scores, operands, bank: longBank, wide: false)
    }

    static func narrowSelection(_ scores: MLXArray, _ operands: Operands) -> MLXArray {
        narrowBlocks(
            scores: scores, counts: operands.rowBlocks, totalQueries: operands.totalQueries)
    }

    static func narrowBlocks(scores: MLXArray, counts: MLXArray, totalQueries: Int) -> MLXArray {
        topKKernel(
            [scores, counts],
            grid: (Qwen4ExpDecodeSelector.topKThreads * totalQueries, 1, 1),
            threadGroup: (Qwen4ExpDecodeSelector.topKThreads, 1, 1),
            outputShapes: [[1, totalQueries, topK]], outputDTypes: [.int32])[0]
    }

    /// Overlay rows when neither the batched headpack kind nor another arm
    /// took them: the parent selection over each row's exact merged key bank
    /// (base pooled rows then the overlay's first `count` rows), the same
    /// bytes the one-row overlay path scores.
    private static func selectMergedOverlay(
        _ operands: Operands, wide: Bool, wideAdaptive: Bool = false
    ) -> (
        scores: MLXArray, selected: MLXArray
    ) {
        var merged: [MLXArray] = []
        merged.reserveCapacity(operands.bindings)
        for row in 0 ..< operands.rows {
            let key = operands.keys[row]
            let total = operands.blocks[row]
            let base = operands.rowBases?[row] ?? total
            let count = total - base
            if count > 0, let overlays = operands.overlays, row < overlays.count {
                merged.append(
                    concatenated([key, overlays[row][0..., 0..., 0 ..< count, 0...]], axis: 2))
            } else {
                merged.append(key)
            }
        }
        merged.append(
            contentsOf: repeatElement(merged[0], count: operands.bindings - operands.rows))
        let fallback = Operands(
            rows: operands.rows, queryTokens: operands.queryTokens,
            bindings: operands.bindings, dtype: operands.dtype, queries: operands.queries,
            keys: merged, params: operands.params, blocks: operands.blocks,
            maxBlocks: operands.maxBlocks, overlays: nil, rowBases: nil,
            maskQOffsets: operands.maskQOffsets)
        if wide,
            Qwen4ExpWideSelect.verified(
                dtype: fallback.dtype, bindings: fallback.bindings)
        {
            Qwen4ExpWideSelectInvocation.record()
            let subtiles =
                wideAdaptive
                ? Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(
                    rows: fallback.rows, maxBlocks: fallback.maxBlocks)
                : Qwen4ExpWideSelect.defaultSubtilesPerSimdgroup
            return Qwen4ExpWideSelect.select(
                fallback, subtilesPerSimdgroup: subtiles)
        }
        return select(fallback)
    }

    // MARK: Self-check

    struct Kind: Hashable, Sendable {
        let dtype: String
        let bindings: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Kind: Bool] = [:]

    /// A kind's verdict (nil: not checked in this process; serving never
    /// checks on first use).
    static func verdict(_ kind: Kind) -> Bool? { lock.withLock { verdicts[kind] } }

    /// Tests only.
    static func resetVerdictsForTesting() { lock.withLock { verdicts = [:] } }

    /// Whether every binding class a call of up to `rows` rows can take is
    /// verified for `dtype`.
    static func verified(dtype: DType, rows: Int) -> Bool {
        guard let top = bindingClass(rows: rows) else { return false }
        return bindingClasses.filter { $0 <= top }.allSatisfy {
            verdict(Kind(dtype: String(describing: dtype), bindings: $0)) == true
        }
    }

    /// Row counts of the self-check per binding class: the fewest and the
    /// most it takes. The row arrays reach the kernel in constant memory up
    /// to 3 rows (7 parameters) and in device memory from 4, and the top-k's
    /// block counts from 8 rows, so both variants of every class are checked.
    static func checkRows(bindings: Int) -> [Int] {
        [1: [1], 2: [2], 4: [3, 4], 8: [5, 8]][bindings] ?? [bindings]
    }

    /// The batched kernels against the one-row ones (`Qwen4ExpDecodeSelector
    /// .scores` then `.ascendingTopK`), bit for bit (each row's scores and
    /// blocks), on fixed random rows of distinct block counts, tails and query
    /// window `queryTokens` (`1 ... 8`).
    static func check(
        dtype: DType, blocks: [Int], seed: UInt64, queryTokens: Int = 1
    ) -> Bool {
        precondition((1 ... Qwen4ExpDecodeSelector.maxQueries).contains(queryTokens))
        var queries: [MLXArray] = []
        var pooled: [MLXArray] = []
        var offsets: [Int] = []
        for (row, count) in blocks.enumerated() {
            let key = seed + UInt64(row) * 3
            queries.append(
                MLXRandom.normal([1, queryTokens, heads, headDim], key: MLXRandom.key(key))
                    .asType(dtype))
            pooled.append(
                MLXRandom.normal([1, count, headDim], key: MLXRandom.key(key + 1)).asType(dtype))
            offsets.append(count * 4 - queryTokens + row % 4)
        }
        let batched = select(indexQueries: queries, pooled: pooled, maskQOffsets: offsets)
        var references: [(MLXArray, MLXArray)] = []
        for row in blocks.indices {
            guard
                let scores = Qwen4ExpDecodeSelector.scores(
                    queries: queries[row], pooledKeys: pooled[row], maskQOffset: offsets[row],
                    v2: false),
                let selected = Qwen4ExpDecodeSelector.ascendingTopK(scores, v2: false)
            else { return false }
            references.append((scores, selected))
        }
        eval(batched.scores, batched.selected)
        for reference in references { eval(reference.0, reference.1) }
        for (row, count) in blocks.enumerated() {
            let base = row * queryTokens
            let scores = batched.scores[0, base ..< base + queryTokens, 0 ..< count]
            let selected = batched.selected[0, base ..< base + queryTokens]
            guard
                scores.asArray(Float.self).map(\.bitPattern)
                    == references[row].0.asArray(Float.self).map(\.bitPattern),
                selected.asArray(Int32.self) == references[row].1.asArray(Int32.self)
            else { return false }
        }
        return true
    }

    /// Load-time self-check of every binding class at `dtypes`. Returns
    /// (kinds checked, failed); nothing on another GPU.
    static func preCheck(dtypes: [DType], verify: Bool = false) -> (checked: Int, failed: Int) {
        guard Qwen4ExpBatchedSparseQSA.architectureVerified,
            Device.defaultDevice().deviceType == .gpu
        else { return (0, 0) }
        let counts = [513, 1_537, 700, 2_049, 4_100, 1_024, 2_047, 600]
        var checked = 0
        var failed = 0
        for dtype in dtypes {
            for bindings in bindingClasses {
                let kind = Kind(dtype: String(describing: dtype), bindings: bindings)
                checked += 1
                if !verify, let known = verdict(kind) {
                    if !known { failed += 1 }
                    continue
                }
                let same =
                    checkRows(bindings: bindings).allSatisfy { rows in
                        check(
                            dtype: dtype, blocks: Array(counts.prefix(rows)),
                            seed: 41 + UInt64(bindings * 10 + rows))
                    }
                    && (!verify
                        || check(
                            dtype: dtype, blocks: Array(counts.prefix(bindings)),
                            seed: 97 + UInt64(bindings * 10), queryTokens: 4))
                lock.withLock { verdicts[kind] = same }
                if !same { failed += 1 }
            }
        }
        return (checked, failed)
    }
}
