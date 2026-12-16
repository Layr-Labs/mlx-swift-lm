// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon
import os

/// Batched sparse rows, stage A (Qwen4 A3B, `qwen4_moe`): an exact multirow
/// decode step's rows past the QSA budget attend in ONE pair of launches
/// instead of one pair per row.
///
/// Today every such row runs `Qwen4ExpCompactQSA.attend` alone: its selection,
/// its selected-block gather into K/V of its own, then the parallel QK score
/// kernel and the ordered PV kernel on a grid of one query (66 and 64
/// threadgroups). Under a step's `Collector` (set by the multirow attention
/// for its per-row calls: `pending`), a decode row keeps its selection and
/// gathers the same rows into its own slot of one shared destination
/// (`PagedSelectedBlockBatch`); after the last row the collector runs the
/// same two kernels once over every deferred row (`attendRows`). The batched
/// kernels are the one-row sources unchanged with each threadgroup's arrays
/// offset to its row (threadgroup x is the row, the one-row code then runs
/// as query 0), so every row's threadgroups run today's instructions on
/// today's bytes: BIT-IDENTICAL per row. Each kind (GQA, dtype, value
/// partitions) also checks itself against the one-row kernels at load, on
/// GPUs this was measured on (`verifiedArchitectures`); an unchecked or
/// mismatched kind, another GPU, or a row the shared gather cannot take
/// (quantized or unsegmented pools) keeps today's per-row path.
///
/// Decode and MTP verify windows (1 ... 6 query rows) past the budget defer
/// into the batch, flattening `B * L` queries so each query runs its exact
/// one-row instructions; every other path keeps today's per-row attention.
/// `DARKBLOOM_QWEN4_SPARSE_ROWS_BATCH=0` (also `false/no/off`, read once)
/// keeps today's per-row attention; an on word extends it to Flash-Next.
enum Qwen4ExpBatchedSparseQSA {
    static let environmentKey = "DARKBLOOM_QWEN4_SPARSE_ROWS_BATCH"
    static let verifyKey = "DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"

    static func verifyEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool
    {
        let raw = environment[verifyKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    static func batches(width: Int, verify: Bool) -> Bool {
        width == 1 || (verify && (2 ... 6).contains(width))
    }

    /// Tests only: the switch for models built in this scope (nil: the
    /// environment's).
    @TaskLocal static var enabledOverride: Bool?

    /// Whether a model of `modelType` batches its sparse decode rows: an off
    /// word never; an on word (`1/true/yes/on`) every Qwen4 family; unset
    /// `qwen4_moe` / `qwen4_moe_text` (A3B) only.
    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride && modelType.hasPrefix("qwen4_moe") }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }

    // MARK: Scope

    /// One multirow attention call's deferred sparse decode or MTP verify rows
    /// (`width` = 1 ... 6 query columns per row).
    final class Collector: @unchecked Sendable {
        struct Entry {
            /// The row of the multirow call.
            let row: Int
            /// `[1, H, width, D]`, roped.
            let queries: MLXArray
            /// `[1, width, 512]`, chronological; nil while the selection is
            /// deferred too (`selects`).
            let selected: MLXArray?
            let offset: Int
            /// `selects`: what the row's selection, write and gather take.
            let pendingWrite: PendingWrite?
        }

        /// A stage B row's selection inputs and its window's K/V write.
        struct PendingWrite {
            /// `[1, width, 4, 128]`.
            let indexQueries: MLXArray
            /// The logical pooled index keys `[1, N, 128]`.
            let pooled: MLXArray
            let keys: MLXArray
            let values: MLXArray
            let cache: PagedLayerCache
        }

        /// Maximum batch rows (`B`) of the multirow call.
        let rows: Int
        /// Query columns per row (`L`, 1 for decode or 2 ... 6 for MTP verify).
        let width: Int
        let batch: PagedSelectedBlockBatch
        /// Stage B (`Qwen4ExpBatchedSparseSelect`): rows defer before their
        /// selection; `resolve` selects every row in one launch pair, then
        /// writes and gathers each row in row order.
        let selects: Bool
        /// Stage B's selection on the wide kernels where verified
        /// (`Qwen4ExpWideSelect`, opt-in).
        let wide: Bool
        private(set) var entries: [Entry] = []
        private(set) var kind: Kind?

        init(rows: Int, width: Int = 1, selects: Bool = false, wide: Bool = false) {
            precondition(rows >= 1 && (1 ... 6).contains(width))
            self.rows = rows
            self.width = width
            batch = PagedSelectedBlockBatch(capacity: rows * width)
            self.selects = selects
            self.wide = selects && wide
        }

        fileprivate func append(_ entry: Entry, slot: Int?, kind: Kind) {
            precondition(
                selects ? slot == nil && entry.pendingWrite != nil : slot == entries.count * width,
                "deferred rows out of slot order")
            precondition(self.kind == nil || self.kind == kind)
            self.kind = kind
            entries.append(entry)
        }

        /// Stage B: every deferred row's blocks in one score and one top-k
        /// launch, then each row's K/V write and selected-row gather into
        /// `batch`, in row order (each the same write and gather as its own
        /// call's). The blocks `[1, rows * width, 512]`; nil where a row's pool
        /// faulted after it deferred (the engine rejects this graph; the
        /// placeholders stand).
        private func selectWriteAndGather() -> MLXArray? {
            let writes = entries.compactMap(\.pendingWrite)
            precondition(writes.count == entries.count)
            let selected = Qwen4ExpBatchedSparseSelect.select(
                indexQueries: writes.map(\.indexQueries), pooled: writes.map(\.pooled),
                maskQOffsets: entries.map(\.offset), wide: wide
            ).selected
            for (index, entry) in entries.enumerated() {
                let write = writes[index]
                guard
                    write.cache.qwen4CanGatherSelectedBlocks(
                        keys: write.keys, values: write.values, into: batch)
                else { return nil }
                let base = index * width
                let slot = write.cache.qwen4UpdateAndGatherSelectedBlocks(
                    keys: write.keys, values: write.values,
                    selectedBlocks: selected[0..., base ..< base + width],
                    queryOffset: entry.offset,
                    into: batch)
                precondition(slot == base, "deferred rows out of slot order")
                // The row's one-row call harvested its index history when it
                // returned, before this write advanced its KV frontier (so
                // capped below this window). Harvest again now that the
                // frontiers agree, as the one-row call's own exit does after
                // its write: the row then holds today's state.
                if !write.cache.qwen4HasWriteFault, write.cache.rows.count == 1 {
                    CBv2Qwen4IndexerBind.harvest(write.cache, into: write.cache.rows[0])
                }
            }
            Qwen4ExpBatchedSparseQSAInvocation.recordSelect()
            return selected
        }

        /// The deferred rows' attention (one `attendRows` over `entries.count * width`
        /// flattened queries): `rows` with each deferred row's placeholder replaced
        /// by its `[1, width, H * D]` output in `dtype`, and the whole
        /// `[B, width, H * D]` when every row deferred, in row order. `rows`
        /// unchanged when none deferred.
        func resolve(rows: [MLXArray], dtype: DType) -> (rows: [MLXArray], whole: MLXArray?) {
            guard let kind, !entries.isEmpty else { return (rows, nil) }
            let totalQueries = entries.count * width
            let blocks: MLXArray
            if selects {
                guard let selected = selectWriteAndGather() else { return (rows, nil) }
                blocks = selected.asType(.uint32).reshaped(
                    [totalQueries, 1, 1, Qwen4ExpBatchedSparseQSA.blockBudget])
            } else {
                blocks = concatenated(
                    entries.map {
                        $0.selected!.asType(.uint32).reshaped(
                            [width, 1, 1, Qwen4ExpBatchedSparseQSA.blockBudget])
                    },
                    axis: 0)
            }
            guard let gathered = batch.gathered() else { return (rows, nil) }
            precondition(gathered.keys.dim(0) == totalQueries)
            let queries: MLXArray
            if width == 1 {
                queries = concatenated(entries.map(\.queries), axis: 0)
            } else {
                queries = concatenated(
                    entries.map {
                        $0.queries.transposed(0, 2, 1, 3).reshaped(
                            [width, $0.queries.dim(1), 1, Qwen4ExpBatchedSparseQSA.headDim])
                    },
                    axis: 0)
            }
            let offsets = MLXArray(
                entries.flatMap { entry in
                    (0 ..< width).flatMap { col in
                        [Int32(entry.offset + col), Int32(entry.offset + width)]
                    }
                }, [totalQueries, 2])
            let attended = Qwen4ExpBatchedSparseQSA.attendRows(
                queries: queries, keys: gathered.keys, values: gathered.values, blocks: blocks,
                offsets: offsets, gqa: kind.gqa, partitions: kind.partitions)
            let flat = attended.transposed(0, 2, 1, 3).reshaped(entries.count, width, -1)
                .asType(dtype)
            for _ in entries {
                Qwen4ExpParallelQSAInvocation.record(width: width, partitions: kind.partitions)
            }
            Qwen4ExpBatchedSparseQSAInvocation.record(rows: entries.count)
            if entries.count == rows.count,
                entries.enumerated().allSatisfy({ $0.offset == $0.element.row })
            {
                return (rows, flat)
            }
            var resolved = rows
            for (index, entry) in entries.enumerated() {
                resolved[entry.row] = flat[index ..< index + 1]
            }
            return (resolved, nil)
        }
    }

    /// The collector of the multirow call and the row of the call running.
    struct Pending: Sendable {
        let collector: Collector
        let row: Int
    }

    /// Set by the exact multirow attention around each row's one-row call.
    @TaskLocal static var pending: Pending?

    /// A decode row's deferral into the pending collector: the row's paged
    /// cache (which can gather into the batch) and its verified kind.
    struct Deferral {
        let pending: Pending
        let cache: PagedLayerCache
        let kind: Kind

        /// Writes the row's K/V, gathers its selected rows into the batch and
        /// defers its attention. Returns a shape-only stand-in for the row's
        /// `[1, width, H, D]` attention, which the multirow call replaces
        /// (`Collector.resolve`) and never evaluates.
        func gatherAndDefer(
            keys: MLXArray, values: MLXArray, queries: MLXArray, selected: MLXArray, offset: Int
        ) -> MLXArray {
            let slot = cache.qwen4UpdateAndGatherSelectedBlocks(
                keys: keys, values: values, selectedBlocks: selected.asType(.int32),
                queryOffset: offset, into: pending.collector.batch)
            pending.collector.append(
                .init(
                    row: pending.row, queries: queries, selected: selected, offset: offset,
                    pendingWrite: nil),
                slot: slot, kind: kind)
            return MLXArray.zeros(
                [1, queries.dim(2), queries.dim(1), queries.dim(3)], dtype: queries.dtype)
        }

        /// Stage B (`selects`): defers the row's selection, its K/V write
        /// and its gather too (`Collector.resolve`). Returns the stand-in.
        func deferSelection(
            keys: MLXArray, values: MLXArray, queries: MLXArray, indexQueries: MLXArray,
            pooled: MLXArray, offset: Int
        ) -> MLXArray {
            pending.collector.append(
                .init(
                    row: pending.row, queries: queries, selected: nil, offset: offset,
                    pendingWrite: Qwen4ExpBatchedSparseQSA.Collector.PendingWrite(
                        indexQueries: indexQueries, pooled: pooled, keys: keys, values: values,
                        cache: cache)),
                slot: nil, kind: kind)
            return MLXArray.zeros(
                [1, queries.dim(2), queries.dim(1), queries.dim(3)], dtype: queries.dtype)
        }

        /// Whether the row defers before its selection (stage B).
        var selects: Bool { pending.collector.selects }
    }

    /// The deferral of a decode or MTP verify row (`width` = 1 ... 6) whose
    /// one-row call would take the compact fused-gather attention on the
    /// parallel, unpipelined kernels (the caller checks that); nil, before any
    /// write, wherever today's per-row attention must run.
    static func deferral(
        queries: MLXArray, keys: MLXArray, values: MLXArray, cache: any CBv2Qwen4SelectedKVCache,
        selection: Selection? = nil,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Deferral? {
        guard let pending, architectureVerified,
            queries.ndim == 4, queries.dim(0) == 1,
            (1 ... 6).contains(queries.dim(2)),
            queries.dim(2) == pending.collector.width,
            queries.dim(3) == headDim, keys.ndim == 4, keys.dim(1) == kvHeads,
            keys.dim(2) == queries.dim(2), values.ndim == 4, values.dim(1) == kvHeads,
            values.dim(2) == queries.dim(2), queries.dim(1) % kvHeads == 0,
            qwen4SparseGQAGroups.contains(queries.dim(1) / kvHeads),
            Qwen4ExpParallelQSA.enabled(environment: environment),
            Qwen4ExpNativeSparseGQA.steelEnabled(environment: environment),
            Qwen4ExpNativeSparseGQA.resolvedSteelTiles(environment: environment).keyTile == 64,
            Qwen4ExpNativeSparseGQA.resolvedSteelTiles(environment: environment).dimensionTile
                == 64
        else { return nil }
        let width = queries.dim(2)
        let fallback =
            width == 1
            ? Qwen4ExpGatheredQSA.decodeOutputPartitions(environment: environment)
            : Qwen4ExpGatheredQSA.verifyOutputPartitions(
                queryTokens: width, environment: environment)
        let partitions = Qwen4ExpParallelQSA.valuePartitions(
            requested: nil, fallback: fallback, compactKV: true, environment: environment)
        let kind = Kind(
            gqa: queries.dim(1) / kvHeads, dtype: String(describing: queries.dtype),
            partitions: partitions)
        guard verdict(kind) == true,
            pending.collector.kind == nil || pending.collector.kind == kind,
            let paged = cache as? PagedLayerCache,
            paged.qwen4CanGatherSelectedBlocks(
                keys: keys, values: values, into: pending.collector.batch)
        else { return nil }
        // A stage B collector takes only rows whose selection it batches
        // (today's narrow scores and ascending top-k, a verified kind); any
        // other row keeps today's per-row path.
        if pending.collector.selects {
            guard let selection,
                selection.indexQueries.ndim == 4, selection.indexQueries.dim(1) == width,
                Qwen4ExpBatchedSparseSelect.eligible(
                    decodeSelector: selection.decodeSelector,
                    indexQueries: selection.indexQueries, pooled: selection.pooled,
                    maskQOffset: selection.keyTokens - width,
                    indexerHeadDim: selection.indexerHeadDim, environment: environment),
                Qwen4ExpBatchedSparseSelect.verified(
                    dtype: Qwen4ExpNativeSparseGQA.activationType(selection.indexQueries.dtype),
                    rows: pending.collector.rows)
            else { return nil }
        }
        return Deferral(pending: pending, cache: paged, kind: kind)
    }

    /// A decode row's selection inputs (`Qwen4ExpGatheredQSA
    /// .decodeSelectedBlocks`' arguments).
    struct Selection {
        let decodeSelector: Bool
        let indexQueries: MLXArray
        let pooled: MLXArray
        let keyTokens: Int
        let indexerHeadDim: Int
    }

    // MARK: Kernels

    static let headDim = 256
    static let kvHeads = 2
    static let blockBudget = 512
    static let keyTiles = (Qwen4ExpCompactQSA.slotsPerQuery + 63) / 64
    /// One row's FP32 score bank `[2, 16, keyTiles * 64]`.
    static let scoreRowElements = kvHeads * 16 * keyTiles * 64

    /// The one-row source with threadgroup x as the batch row: its arrays
    /// offset to that row (`ROW_OUT`, `ROW_SCORES` elements a row of the
    /// output and score bank), then the one-row code unchanged on query 0.
    static func rowsSource(_ base: String, scoreBank: Bool) -> String {
        let anchor = "uint3 tid = threadgroup_position_in_grid;"
        precondition(
            base.components(separatedBy: anchor).count == 2,
            "Qwen4 batched sparse rows: the one-row source moved")
        let preamble = """
                // Qwen4ExpBatchedSparseQSA: threadgroup x is the batch row.
                // Its arrays, then the one-row code on them as query 0.
                const uint batch_row = threadgroup_position_in_grid.x;
                queries += size_t(batch_row) * size_t(queries_strides[0]);
                keys += size_t(batch_row) * size_t(keys_strides[0]);
                values += size_t(batch_row) * size_t(values_strides[0]);
                selected += size_t(batch_row) * size_t(selected_strides[0]);
                q_offset += 2u * batch_row;
                output += size_t(batch_row) * size_t(ROW_OUT);
            \(scoreBank ? "    score_bank += size_t(batch_row) * size_t(ROW_SCORES);\n" : "")
            """
        return preamble
            + base.replacingOccurrences(
                of: anchor,
                with: "uint3 tid = uint3(0u, threadgroup_position_in_grid.y, "
                    + "threadgroup_position_in_grid.z);")
    }

    private static func makeKernels(gqa: Int) -> (
        scores: MLXFast.MLXFastKernel, values: MLXFast.MLXFastKernel
    ) {
        let header = qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader
        let inputs = ["queries", "keys", "values", "selected", "q_offset"]
        return (
            MLXFast.metalKernel(
                name: qwen4SparseGQAKernelName("qwen4_parallel_qk_scores_rows", gqa: gqa),
                inputNames: inputs, outputNames: ["output"],
                source: rowsSource(Qwen4ExpParallelQSA.scoresSource(gqa: gqa), scoreBank: false),
                header: header, ensureRowContiguous: true),
            MLXFast.metalKernel(
                name: qwen4SparseGQAKernelName("qwen4_ordered_pv_from_scores_rows", gqa: gqa),
                inputNames: inputs + ["score_bank"], outputNames: ["output"],
                source: rowsSource(Qwen4ExpParallelQSA.valuesSource(gqa: gqa), scoreBank: true),
                header: header, ensureRowContiguous: true)
        )
    }

    private static let kernelsGQA8 = makeKernels(gqa: 8)
    private static let kernelsGQA12 = makeKernels(gqa: 12)

    /// `Qwen4ExpParallelQSA.attend` (compact K/V, one decode query, unpipelined)
    /// of `rows` rows in one score launch and one value launch: `queries`
    /// `[rows, H, 1, D]`, `keys` / `values` `[rows, 2, 2051, D]` (each row's
    /// compact K/V), `blocks` `[rows, 1, 1, 512]` uint32, `offsets` `[rows, 2]`
    /// int32 (each row's query position and key count). Returns
    /// `[rows, H, 1, D]`, each row the bits of its one-row call.
    static func attendRows(
        queries: MLXArray, keys: MLXArray, values: MLXArray, blocks: MLXArray, offsets: MLXArray,
        gqa: Int, partitions: Int
    ) -> MLXArray {
        let rows = queries.dim(0)
        let heads = gqa * kvHeads
        let slots = Qwen4ExpCompactQSA.slotsPerQuery
        precondition(
            rows > 0 && qwen4SparseGQAGroups.contains(gqa)
                && [1, 2, 4, 8, 16, 32].contains(partitions)
                && queries.shape == [rows, heads, 1, headDim]
                && keys.shape == [rows, kvHeads, slots, headDim] && values.shape == keys.shape
                && keys.dtype == queries.dtype && values.dtype == queries.dtype
                && blocks.shape == [rows, 1, 1, blockBudget] && blocks.dtype == .uint32
                && offsets.shape == [rows, 2] && offsets.dtype == .int32)
        let kernels = gqa == 8 ? kernelsGQA8 : kernelsGQA12
        let dtype = queries.dtype
        let common: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("BK", 64), ("COMPACT_KV", true), ("STRIDED_KV", false),
        ]
        let bank = kernels.scores(
            [queries, keys, values, blocks, offsets],
            template: common + [("DC", 64), ("OPARTS", 1), ("ROW_OUT", scoreRowElements)],
            grid: (rows * 32, kvHeads * 2, keyTiles), threadGroup: (32, 2, 1),
            outputShapes: [[rows, kvHeads, 16, keyTiles * 64]], outputDTypes: [.float32])[0]
        return kernels.values(
            [queries, keys, values, blocks, offsets, bank],
            template: common + [
                ("DC", min(64, headDim / partitions)), ("OPARTS", partitions),
                ("ROW_OUT", heads * headDim), ("ROW_SCORES", scoreRowElements),
            ],
            grid: (rows * 32, kvHeads * 2, partitions), threadGroup: (32, 2, 1),
            outputShapes: [[rows, heads, 1, headDim]], outputDTypes: [dtype])[0]
    }

    // MARK: Self-check

    /// Check the chip name too: an architecture alone cannot qualify a Pro.
    private static let verifiedChips = [
        "applegpu_g17d": "Apple M5 Ultra", "applegpu_g17s": "Apple M5 Max",
    ]
    static let verifiedArchitectures = Set(verifiedChips.keys)
    static func verified(architecture: String, gpu: String) -> Bool {
        verifiedChips[architecture] == gpu
    }
    /// Tests only (nil: the running GPU).
    @TaskLocal static var architectureOverride: String?
    static var architectureVerified: Bool {
        architectureOverride.map { verifiedArchitectures.contains($0) }
            ?? runningArchitectureVerified
    }
    /// The running GPU's verdict, read once (every deferral asks).
    private static let runningArchitectureVerified = verified(
        architecture: GPU.deviceInfo().architecture, gpu: Qwen4ExpInexactOptIn.gpuName)

    struct Kind: Hashable, Sendable {
        let gqa: Int
        let dtype: String
        let partitions: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Kind: Bool] = [:]

    /// A kind's verdict (nil: not checked in this process; its rows then keep
    /// the per-row path: serving never checks on first use).
    static func verdict(_ kind: Kind) -> Bool? { lock.withLock { verdicts[kind] } }

    /// Tests only.
    static func resetVerdictsForTesting() { lock.withLock { verdicts = [:] } }

    /// The batched kernels against the one-row ones (`Qwen4ExpParallelQSA
    /// .attend`, compact, unpipelined) on rows with fixed random inputs
    /// (distinct offsets, tails and selections, and query window `width` = 1 ... 6),
    /// bit for bit, twice.
    static func check(
        gqa: Int, dtype: DType, partitions: Int, rowOffsets: [Int] = [9_000, 30_001, 61_442],
        width: Int = 1
    ) -> Bool {
        precondition((1 ... 6).contains(width))
        let heads = gqa * kvHeads
        let slots = Qwen4ExpCompactQSA.slotsPerQuery
        for (seed, magnitude) in [(UInt64(31), Float(1)), (UInt64(37), Float(6))] {
            let n = rowOffsets.count
            let totalQueries = n * width
            let rowQueries =
                (MLXRandom.normal([n, heads, width, headDim], key: MLXRandom.key(seed))
                * magnitude).asType(dtype)
            let rowKeys = MLXRandom.normal(
                [n, kvHeads, width * slots, headDim], key: MLXRandom.key(seed + 1)
            ).asType(dtype)
            let rowValues = MLXRandom.normal(
                [n, kvHeads, width * slots, headDim], key: MLXRandom.key(seed + 2)
            ).asType(dtype)
            var selected: [UInt32] = []
            selected.reserveCapacity(totalQueries * blockBudget)
            for (row, offset) in rowOffsets.enumerated() {
                for col in 0 ..< width {
                    let complete = (offset + col + 1) / 4
                    let draws = MLXRandom.randInt(
                        Int32(0) ..< Int32(complete), [blockBudget],
                        key: MLXRandom.key(seed + 10 + UInt64(row * width + col)))
                    selected += sorted(draws).asType(.uint32).asArray(UInt32.self)
                }
            }
            let flatQueries =
                width == 1
                ? rowQueries
                : rowQueries.transposed(0, 2, 1, 3).reshaped([totalQueries, heads, 1, headDim])
            let flatKeys =
                width == 1
                ? rowKeys
                : rowKeys.reshaped([n, kvHeads, width, slots, headDim]).transposed(0, 2, 1, 3, 4)
                    .reshaped([totalQueries, kvHeads, slots, headDim])
            let flatValues =
                width == 1
                ? rowValues
                : rowValues.reshaped([n, kvHeads, width, slots, headDim]).transposed(0, 2, 1, 3, 4)
                    .reshaped([totalQueries, kvHeads, slots, headDim])
            let flatBlocks = MLXArray(selected, [totalQueries, 1, 1, blockBudget])
            let flatOffsets = MLXArray(
                rowOffsets.flatMap { offset in
                    (0 ..< width).flatMap { col in [Int32(offset + col), Int32(offset + width)] }
                }, [totalQueries, 2])
            let batched = attendRows(
                queries: flatQueries, keys: flatKeys, values: flatValues, blocks: flatBlocks,
                offsets: flatOffsets, gqa: gqa, partitions: partitions
            ).transposed(0, 2, 1, 3).reshaped([n, width, heads, headDim])
            let rowBlocks = MLXArray(selected, [n, 1, width, blockBudget])
            let rowOffsetArray = MLXArray(
                rowOffsets.flatMap { [Int32($0), Int32($0 + width)] }, [n, 2])
            var references: [MLXArray] = []
            for row in 0 ..< n {
                let slice = row ..< row + 1
                let attended = Qwen4ExpParallelQSA.attend(
                    inputs: [
                        rowQueries[slice], rowKeys[slice], rowValues[slice], rowBlocks[slice],
                        rowOffsetArray[row],
                    ],
                    queryTokens: width, outputPartitions: 1, valuePartitions: partitions,
                    compactKV: true, outputShape: [1, heads, width, headDim], dtype: dtype,
                    gqa: gqa)
                references.append(attended.transposed(0, 2, 1, 3))
            }
            let reference = concatenated(references, axis: 0)
            eval(batched, reference)
            guard batched.shape == reference.shape, batched.dtype == reference.dtype,
                batched.view(dtype: .uint16).asArray(UInt16.self)
                    == reference.view(dtype: .uint16).asArray(UInt16.self)
            else { return false }
        }
        return true
    }

    /// Load-time self-check of each kind the model's decode rows can take
    /// (`dtypes`, the configured value partitions). Returns (kinds checked,
    /// failed); nothing on another GPU or when off.
    static func preCheck(
        gqa: Int, dtypes: [DType], verify: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (checked: Int, failed: Int) {
        guard architectureVerified, Device.defaultDevice().deviceType == .gpu,
            qwen4SparseGQAGroups.contains(gqa)
        else { return (0, 0) }
        let partitions = Qwen4ExpParallelQSA.valuePartitions(
            requested: nil,
            fallback: Qwen4ExpGatheredQSA.decodeOutputPartitions(environment: environment),
            compactKV: true, environment: environment)
        var failed = 0
        for dtype in dtypes {
            let kind = Kind(gqa: gqa, dtype: String(describing: dtype), partitions: partitions)
            if !verify, let known = verdict(kind) {
                if !known { failed += 1 }
                continue
            }
            // Three rows pass the offsets in constant memory, five in device
            // memory: both kernel variants, plus a multi-column verify check.
            let same =
                check(gqa: gqa, dtype: dtype, partitions: partitions)
                && check(
                    gqa: gqa, dtype: dtype, partitions: partitions,
                    rowOffsets: [2_051, 4_442, 9_003, 16_389, 33_000])
                && (!verify
                    || check(
                        gqa: gqa, dtype: dtype, partitions: partitions,
                        rowOffsets: [2_051, 16_389], width: 4))
            lock.withLock { verdicts[kind] = same }
            if !same { failed += 1 }
        }
        return (dtypes.count, failed)
    }
}

/// Batched sparse-row attention calls (graph-path evidence).
public enum Qwen4ExpBatchedSparseQSAInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var batches = 0
    nonisolated(unsafe) private static var rows = 0
    nonisolated(unsafe) private static var selections = 0

    static func record(rows count: Int) {
        lock.withLock {
            batches += 1
            rows += count
        }
    }

    /// One stage B selection launch pair (`Qwen4ExpBatchedSparseSelect`).
    static func recordSelect() { lock.withLock { selections += 1 } }

    public static func snapshot() -> (batches: Int, rows: Int, selections: Int) {
        lock.withLock { (batches, rows, selections) }
    }
}
