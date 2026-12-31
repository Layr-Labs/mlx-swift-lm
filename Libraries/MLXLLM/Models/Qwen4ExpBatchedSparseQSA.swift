// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

#if canImport(os)
import os
#endif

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
/// Under `DARKBLOOM_QWEN4_SPARSE_BATCH_OPT`, the screening tokens `b3parts16`
/// and `b3parts8` request 16 or 8 value partitions for a B=3 plain-decode
/// collector whose base is 32, only after the partition's load-time verdict,
/// falling back to the base partition when it is unchecked or mismatched.
enum Qwen4ExpBatchedSparseQSA {
    static let environmentKey = "DARKBLOOM_QWEN4_SPARSE_ROWS_BATCH"
    static let verifyKey = "DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"

    static func verifyEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool
    {
        let raw = environment[verifyKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    /// The policy's bundled sparse verify switch: the Qwen4 MTP depth policy
    /// (`DARKBLOOM_QWEN4_MTP_DEPTH_POLICY`) on a qualified model and chip, on
    /// a verified architecture. The running architecture is read only after
    /// the policy applies.
    static func policyVerifyEnabled(
        forModelType modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard
            Qwen4ExpMTPDepthPolicy.applies(
                modelType: modelType, gpu: gpu, environment: environment)
        else { return false }
        return architectureVerified
    }

    /// The verify switch for a model: the explicit
    /// `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH` on word as before, or the
    /// qualified Qwen4 MTP depth policy's bundled switch, so policy rounds at
    /// two or more query rows batch their sparse verify rows instead of running
    /// one attention call per row.
    static func verifyEnabled(
        forModelType modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        if verifyEnabled(environment: environment) { return true }
        return policyVerifyEnabled(
            forModelType: modelType, gpu: gpu, environment: environment)
    }

    // Max receives an explicit provider default. Deferral still requires a passing kind.
    static func maxVerifyRequested(
        modelType: String, gpu: String, architecture: @autoclosure () -> String,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        gpu == "Apple M5 Max"
            && Qwen4CachePolicy.sparseEnabled(
                verifyKey, modelType: modelType, gpu: gpu, environment: environment)
            && verified(architecture: architecture(), gpu: gpu)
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

    // A load-scoped proof of exact K/V copies, shared only by this model's
    // ten attention banks. Never attach it to a cache or a deferred row.
    final class Gather {
        static let key = "DARKBLOOM_QWEN4_B3_BLOCK_GATHER"
        static let traceKey = key + "_TRACE"
        let plan: PagedSelectedBlockBatch.BlockPlan
        let bank: Int
        private let trace: Bool
        private let lock = NSLock()
        private var traced = Set<Int>()

        init(_ plan: PagedSelectedBlockBatch.BlockPlan, bank: Int, trace: Bool) {
            self.plan = plan
            self.bank = bank
            self.trace = trace
        }

        static func requested(
            _ e: [String: String], gpu: String, arch: String
        ) -> PagedSelectedBlockBatch.BlockMode? {
            guard let value = e[key], gpu == "Apple M5 Ultra", arch == "applegpu_g17d",
                e[traceKey] == nil || e[traceKey] == "1",
                e["DARKBLOOM_PREFIX_CACHE"] == "0", e["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0",
                e["DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK"] == "1",
                e[Qwen4ExpSparseBatchOptimizations.environmentKey] == "all",
                e["DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"] == "1",
                e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5",
                e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
            else { return nil }
            for conflict in [
                "B3_LONG_TOPK", "B3_ADAPTIVE_TOPK", "B3_GATEUP_REUSE", "QSA_B3_K_FIRST",
                "QSA_BLOCK_BITMAP", "GDN_MULTIROW_DEFERRED", "PLAIN_LONGCTX_STACK",
                "SPARSE_SELECT_WIDE", "MTP_COHORT_ROW_BUDGET", "KERNEL_CHOICE_PINS",
                "HC_FOLD3_WIDTH", "MTP_B3_DRAFT_TILE", "MTP_B3_DRAFT_ARGMAX",
            ] where e["DARKBLOOM_QWEN4_" + conflict] != nil { return nil }
            return PagedSelectedBlockBatch.BlockMode(rawValue: value)
        }

        // Planned graph only. Require independent GPU and committed-round evidence.
        func notice(width: Int, requests: Int) {
            guard trace, lock.withLock({ traced.insert(width * 10 + requests).inserted })
            else { return }
            let mode = width == 1 ? "blocks" : plan.mode.rawValue
            let receipt =
                "CBV2_QSA_BLOCK_GATHER_V1 planned_requests=\(requests)"
                + " bank=\(bank) width=\(width) mode=\(mode)\n"
            try? FileHandle.standardError.write(contentsOf: Data(receipt.utf8))
        }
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
            /// The row's overlay view when the paired overlay-M>1 arm is on.
            let overlay: Qwen4ExpBatchedRowOverlay?
            let keys: MLXArray
            let values: MLXArray
            let cache: PagedLayerCache
        }

        /// Maximum batch rows (`B`) of the multirow call.
        let rows: Int
        /// Query columns per row (`L`, 1 for decode or 2 ... 6 for MTP verify).
        let width: Int
        let batch: PagedSelectedBlockBatch
        /// The pages the attention reads itself, in place of `batch`'s rows.
        private var pages: PagedJointPages?
        /// Stage B (`Qwen4ExpBatchedSparseSelect`): rows defer before their
        /// selection; `resolve` selects every row in one launch pair, then
        /// writes and gathers each row in row order.
        let selects: Bool
        /// Stage B's selection on the wide kernels where verified
        /// (`Qwen4ExpWideSelect`, opt-in).
        let wide: Bool
        let bitmap: Bool
        /// `DARKBLOOM_QWEN4_SPARSE_BATCH_OPT` parts for this call (empty: the
        /// parent batched-row path).
        let optimizations: Qwen4ExpSparseBatchOptimizations.Flags
        /// Stage B's batched coalesced headpack variant (`Qwen4ExpBatchedHeadpack`
        /// opt-in); nil keeps wide/narrow.
        let headpack: Int?
        /// Paired overlay-M>1 arm: stage B operands may carry each row's
        /// overlay view (`Qwen4ExpBatchedHeadpack.overlayBatchVariant`).
        let overlayBatch: Bool
        /// The model-scoped GQA 8 de-padding gate resolved at attention init.
        let qsaGQA8Depad: Bool
        let keyMajorBank: Int?
        let longBank: ObjectIdentifier?
        private let gather: Gather?
        let score3Bank: ObjectIdentifier?
        private(set) var entries: [Entry] = []
        private(set) var kind: Kind?
        /// Every row's window as the call built it, before it was cut into rows:
        /// `[B, H, L, D]` queries, keys and values, `[B, 4, L, 128]` index queries.
        struct Whole {
            let queries: MLXArray
            let keys: MLXArray
            let values: MLXArray
            let indexQueries: MLXArray
        }
        /// Set where the rows' index windows were appended together. Saves the
        /// copies that would join the rows' parts again; read only when every row
        /// of the call deferred.
        var whole: Whole?
        private var wholeWindow: Whole? {
            entries.count == rows && entries.enumerated().allSatisfy { $0.offset == $0.element.row }
                ? whole : nil
        }

        init(
            rows: Int, width: Int = 1, selects: Bool = false, wide: Bool = false,
            longBank: ObjectIdentifier? = nil,
            score3Bank: ObjectIdentifier? = nil,
            optimizations: Qwen4ExpSparseBatchOptimizations.Flags = [],
            headpack: Int? = nil, overlayBatch: Bool = false,
            qsaGQA8Depad: Bool = false, keyMajorBank: Int? = nil, bitmap: Bool = false,
            gather: Gather? = nil
        ) {
            precondition(rows >= 1 && (1 ... 6).contains(width))
            self.rows = rows
            self.width = width
            batch = PagedSelectedBlockBatch(capacity: rows * width)
            self.selects = selects
            self.wide = selects && wide
            self.bitmap = bitmap && rows == 3
            self.optimizations = optimizations
            let compatible =
                selects && wide && !bitmap && keyMajorBank == nil && longBank == nil
                && gather == nil
            self.headpack = compatible ? headpack : nil
            self.overlayBatch = compatible && headpack != nil && overlayBatch
            self.qsaGQA8Depad = qsaGQA8Depad
            self.keyMajorBank =
                selects && !bitmap && rows == 3 && (width == 1 || (wide && width == 2))
                ? keyMajorBank.flatMap { (0 ..< 10).contains($0) ? $0 : nil } : nil
            self.longBank = selects && !bitmap ? longBank : nil
            self.gather =
                selects && !bitmap && wide && rows == 3 && (width == 1 || width == 2)
                    && optimizations == .all && longBank == nil && keyMajorBank == nil
                ? gather : nil
            self.score3Bank =
                selects && !bitmap && !wide && rows == 3 && width <= 2
                    && keyMajorBank == nil && longBank == nil ? score3Bank : nil
        }

        fileprivate func append(_ entry: Entry, slot: Int?, kind: Kind) {
            precondition(
                selects ? slot == nil && entry.pendingWrite != nil : slot == entries.count * width,
                "deferred rows out of slot order")
            precondition(self.kind == nil || self.kind == kind)
            self.kind = kind
            entries.append(entry)
        }

        /// Whether the rows' kind runs the pipelined kernels.
        private var pipelined: Bool {
            guard let kind else { return false }
            return optimizations.contains(.pipelined)
                && Qwen4ExpBatchedSparseQSA.pipelinedPartitions.contains(kind.partitions)
                && Qwen4ExpDecodePV.covers(
                    valueTile: min(64, Qwen4ExpBatchedSparseQSA.headDim / kind.partitions),
                    partitions: kind.partitions, compactKV: true)
                && Qwen4ExpBatchedSparseQSA.pipelinedVerdict(kind) == true
        }

        /// Whether the attention can read the pages itself (`Qwen4ExpCacheAttention`).
        private var readsPages: Bool {
            guard let kind else { return false }
            return pipelined && Qwen4ExpCacheAttention.active(kind)
                && entries.allSatisfy { $0.queries.dtype == .bfloat16 }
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
            let anyOverlay = overlayBatch && writes.contains { $0.overlay != nil }
            let overlays: [Qwen4ExpBatchedRowOverlay?]? =
                anyOverlay ? writes.map(\.overlay) : nil
            let selected = Qwen4ExpBatchedSparseSelect.select(
                indexQueries: writes.map(\.indexQueries), pooled: writes.map(\.pooled),
                maskQOffsets: entries.map(\.offset), wide: wide,
                wideAdaptive: optimizations.contains(.wideSelect), overlays: overlays,
                batchedHeadpack: headpack,
                keyMajorBank: keyMajorBank != nil && entries.count == 3 && entries[0].row == 0
                    && entries[1].row == 1 && entries[2].row == 2 ? keyMajorBank : nil,
                longBank: rows == 3 && entries.count == 3 && entries[0].row == 0
                    && entries[1].row == 1 && entries[2].row == 2 ? longBank : nil,
                bitmap: bitmap,
                score3Bank: entries.count == 3 && entries[0].row == 0
                    && entries[1].row == 1 && entries[2].row == 2 ? score3Bank : nil,
                joined: wholeWindow?.indexQueries
            ).selected
            if let gather, entries.count == 3,
                entries.enumerated().allSatisfy({
                    $0.offset == $0.element.row
                        && (2048 ... (393_216 - width)).contains($0.element.offset)
                }),
                writes.allSatisfy({
                    $0.cache.qwen4SelectedGatherVectorized
                        && $0.keys.dtype == .bfloat16 && $0.values.dtype == .bfloat16
                })
            {
                batch.blockPlan = gather.plan
            }
            if entries.count > 1, batch.blockPlan == nil,
                PagedLayerCache.qwen4UpdateAndGatherSelectedBlocks(
                    together: writes.map(\.cache), keys: writes.map(\.keys),
                    values: writes.map(\.values),
                    joined: wholeWindow.map { ($0.keys, $0.values) }, selected: selected,
                    offsets: entries.map(\.offset), into: batch,
                    reading: readsPages ? { self.pages = $0 } : nil)
            {
                Qwen4ExpCacheAttention.notice(
                    pages.map { "\(entries.count) requests read \($0.storage.count) segments" }
                        ?? "\(entries.count) requests keep the copy"
                        + (readsPages ? ", in too many segments" : ", kernels not in use"))
                guard pages != nil || batch.count == entries.count * width else { return nil }
                // As below, once every row's KV frontier is in place.
                for write in writes
                where !write.cache.qwen4HasWriteFault && write.cache.rows.count == 1 {
                    CBv2Qwen4IndexerBind.harvest(write.cache, into: write.cache.rows[0])
                }
                Qwen4ExpBatchedSparseQSAInvocation.recordSelect()
                return selected
            }
            Qwen4ExpCacheAttention.notice("\(entries.count) requests: no joint write")
            var gatherSlotRows = 0
            for (index, entry) in entries.enumerated() {
                let write = writes[index]
                guard
                    write.cache.qwen4CanGatherSelectedBlocks(
                        keys: write.keys, values: write.values, into: batch)
                else { return nil }
                let base = index * width
                let slots =
                    optimizations.contains(.gatherSlots)
                        && write.cache.qwen4SelectedGatherVectorized
                    ? Qwen4ExpBatchedSparseQSA.gatherSlotsPerThreadgroup : 1
                if slots > 1 { gatherSlotRows += width }
                let slot = write.cache.qwen4UpdateAndGatherSelectedBlocks(
                    keys: write.keys, values: write.values,
                    selectedBlocks: selected[0..., base ..< base + width],
                    queryOffset: entry.offset,
                    into: batch, slotsPerThreadgroup: slots)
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
            if gatherSlotRows > 0 {
                Qwen4ExpSparseBatchOptInvocation.recordGatherSlots(rows: gatherSlotRows)
            }
            gather?.notice(width: width, requests: batch.blockRequests)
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
                blocks = Qwen4ExpHostIndexIntegers.unsigned(selected).reshaped(
                    [totalQueries, 1, 1, Qwen4ExpBatchedSparseQSA.blockBudget])
            } else {
                blocks = concatenated(
                    entries.map {
                        $0.selected!.asType(.uint32).reshaped(
                            [width, 1, 1, Qwen4ExpBatchedSparseQSA.blockBudget])
                    },
                    axis: 0)
            }
            let gathered = pages == nil ? batch.gathered() : nil
            guard pages != nil || gathered != nil else { return (rows, nil) }
            precondition(gathered.map { $0.keys.dim(0) == totalQueries } ?? true)
            let queries: MLXArray
            if let whole = wholeWindow {
                queries = whole.queries.transposed(0, 2, 1, 3).reshaped(
                    [totalQueries, whole.queries.dim(1), 1, Qwen4ExpBatchedSparseQSA.headDim])
            } else if width == 1 {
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
            let partitions = kind.partitions
            let pipelined = pipelined
            if pipelined {
                Qwen4ExpSparseBatchOptInvocation.recordPipelined(rows: totalQueries)
            }
            let attended: MLXArray
            if let pages {
                CBv2WayCounts.took(.cacheAttention, queries.dim(0))
                attended = Qwen4ExpCacheAttention.attend(
                    queries: queries, blocks: blocks, offsets: offsets, pages: pages, gqa: kind.gqa,
                    partitions: partitions, depad: qsaGQA8Depad)
            } else {
                attended = Qwen4ExpBatchedSparseQSA.attendRows(
                    queries: queries, keys: gathered!.keys, values: gathered!.values,
                    blocks: blocks,
                    offsets: offsets, gqa: kind.gqa, partitions: partitions, pipelined: pipelined,
                    qsaGQA8Depad: qsaGQA8Depad)
            }
            let flat = attended.transposed(0, 2, 1, 3).reshaped(entries.count, width, -1)
                .asType(dtype)
            for _ in entries {
                Qwen4ExpParallelQSAInvocation.record(width: width, partitions: partitions)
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
            let slots =
                pending.collector.optimizations.contains(.gatherSlots)
                    && cache.qwen4SelectedGatherVectorized
                ? Qwen4ExpBatchedSparseQSA.gatherSlotsPerThreadgroup : 1
            let slot = cache.qwen4UpdateAndGatherSelectedBlocks(
                keys: keys, values: values, selectedBlocks: selected.asType(.int32),
                queryOffset: offset, into: pending.collector.batch,
                slotsPerThreadgroup: slots)
            if slots > 1 {
                Qwen4ExpSparseBatchOptInvocation.recordGatherSlots(rows: queries.dim(2))
            }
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
            pooled: MLXArray, offset: Int, overlay: Qwen4ExpBatchedRowOverlay? = nil
        ) -> MLXArray {
            pending.collector.append(
                .init(
                    row: pending.row, queries: queries, selected: nil, offset: offset,
                    pendingWrite: Qwen4ExpBatchedSparseQSA.Collector.PendingWrite(
                        indexQueries: indexQueries, pooled: pooled, overlay: overlay, keys: keys,
                        values: values, cache: cache)),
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
        let basePartitions = Qwen4ExpParallelQSA.valuePartitions(
            requested: nil, fallback: fallback, compactKV: true, environment: environment)
        let gqa = queries.dim(1) / kvHeads
        let depadActive = Qwen4ExpQSAGQA8Depad.geometryActive(
            gqa: gqa, kvHeads: kvHeads, headDim: queries.dim(3),
            depad: pending.collector.qsaGQA8Depad)
        var partitions = basePartitions
        var adaptiveRows = 0
        if pending.collector.optimizations.contains(.adaptivePartitions) {
            let candidate = adaptivePartitions(
                rows: pending.collector.rows, width: width, kvHeads: kvHeads,
                base: basePartitions)
            if candidate != basePartitions {
                let candidateKind = Kind(
                    gqa: gqa, dtype: String(describing: queries.dtype),
                    partitions: candidate, depad: depadActive)
                if verdict(candidateKind) == true {
                    partitions = candidate
                    adaptiveRows = width
                }
            }
        }
        var decodeRows = 0
        if let requested = decodePartitionOverride(
            rows: pending.collector.rows, width: width, base: basePartitions,
            optimizations: pending.collector.optimizations)
        {
            let candidateKind = Kind(
                gqa: gqa, dtype: String(describing: queries.dtype),
                partitions: requested, depad: depadActive)
            if verdict(candidateKind) == true, requested != partitions {
                partitions = requested
                decodeRows = width
            }
        }
        let kind = Kind(
            gqa: gqa, dtype: String(describing: queries.dtype),
            partitions: partitions, depad: depadActive)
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
                selection.indexQueries.ndim == 4, selection.indexQueries.dim(1) == width
            else { return nil }
            let totalBlocks =
                selection.overlay.map { $0.baseBlocks + $0.count } ?? selection.pooled.dim(1)
            guard
                Qwen4ExpBatchedSparseSelect.eligible(
                    decodeSelector: selection.decodeSelector,
                    indexQueries: selection.indexQueries, pooled: selection.pooled,
                    maskQOffset: selection.keyTokens - width,
                    indexerHeadDim: selection.indexerHeadDim, totalBlocks: totalBlocks,
                    environment: environment),
                Qwen4ExpBatchedSparseSelect.verified(
                    dtype: Qwen4ExpNativeSparseGQA.activationType(selection.indexQueries.dtype),
                    rows: pending.collector.rows)
            else { return nil }
            if selection.overlay != nil {
                guard pending.collector.overlayBatch,
                    let variant = pending.collector.headpack,
                    let bindings = Qwen4ExpBatchedSparseSelect.bindingClass(
                        rows: pending.collector.rows),
                    Qwen4ExpBatchedHeadpack.verified(
                        dtype: Qwen4ExpNativeSparseGQA.activationType(
                            selection.indexQueries.dtype),
                        bindings: bindings, variant: variant, overlays: true)
                else { return nil }
            }
        }
        if adaptiveRows > 0 {
            Qwen4ExpSparseBatchOptInvocation.recordAdaptivePartitions(rows: adaptiveRows)
        }
        if decodeRows > 0 {
            Qwen4ExpSparseBatchOptInvocation.recordDecodePartitions(rows: decodeRows)
        }
        return Deferral(pending: pending, cache: paged, kind: kind)
    }

    /// A decode row's selection inputs (`Qwen4ExpGatheredQSA
    /// .decodeSelectedBlocks`' arguments).
    struct Selection {
        let decodeSelector: Bool
        let indexQueries: MLXArray
        let pooled: MLXArray
        let overlay: Qwen4ExpBatchedRowOverlay?
        let keyTokens: Int
        let indexerHeadDim: Int

        init(
            decodeSelector: Bool, indexQueries: MLXArray, pooled: MLXArray,
            keyTokens: Int, indexerHeadDim: Int, overlay: Qwen4ExpBatchedRowOverlay? = nil
        ) {
            self.decodeSelector = decodeSelector
            self.indexQueries = indexQueries
            self.pooled = pooled
            self.overlay = overlay
            self.keyTokens = keyTokens
            self.indexerHeadDim = indexerHeadDim
        }
    }

    // MARK: Kernels

    static let headDim = 256
    static let kvHeads = 2
    static let blockBudget = 512
    /// Selected-block rows per gather threadgroup when the gather-slots part
    /// is on.
    static let gatherSlotsPerThreadgroup = 4
    /// Pipelined batched-row value kernels cover only these partitions (the
    /// tile-pos kernel's threadgroup memory stays under 16 KB).
    static let pipelinedPartitions: Set<Int> = [8, 16, 32]
    /// Query rows times 16 per partition a batched step targets with adaptive
    /// value partitions (`rows * width * kvHeads * partitions >= 128`).
    static let adaptivePartitionTarget = 128

    /// Partitions for a batched step of `rows` rows by `width` query columns:
    /// the smallest of 8, 16, 32 whose disjoint output columns give at least
    /// `adaptivePartitionTarget` query rows per partition, or `base` when the
    /// geometry is not this family's. The partition count changes only which
    /// output columns a value threadgroup owns, never their arithmetic.
    static func adaptivePartitions(
        rows: Int, width: Int, kvHeads: Int = Qwen4ExpBatchedSparseQSA.kvHeads,
        base: Int = 32
    ) -> Int {
        guard base == 32, kvHeads == Qwen4ExpBatchedSparseQSA.kvHeads, rows >= 1, width >= 1
        else { return base }
        let queryRows = rows * width
        for partitions in [8, 16, 32] where partitions <= base {
            if queryRows * kvHeads * partitions >= adaptivePartitionTarget { return partitions }
        }
        return base
    }

    /// `b3parts16` / `b3parts8`: request 16 or 8 value partitions only for a
    /// B=3 plain-decode collector whose base geometry is 32 partitions; nil on
    /// every other geometry, when `all` alone is set, or when both tokens are.
    static func decodePartitionOverride(
        rows: Int, width: Int, base: Int,
        optimizations: Qwen4ExpSparseBatchOptimizations.Flags
    ) -> Int? {
        guard rows == 3, width == 1, base == 32 else { return nil }
        return optimizations.decodePartitions
    }

    static let keyTiles = (Qwen4ExpCompactQSA.slotsPerQuery + 63) / 64
    /// One row's FP32 score bank `[2, 16, keyTiles * 64]`.
    static let scoreRowElements = kvHeads * 16 * keyTiles * 64

    /// One row's FP32 score bank elements for the active head padding
    /// (`H_PAD` 8 for active GQA 8, parent 16 otherwise).
    static func scoreRowElementsFor(gqa: Int, depad: Bool) -> Int {
        kvHeads * Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depad) * keyTiles * 64
    }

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

    private static func makeKernels(gqa: Int, depad: Bool = false) -> (
        scores: MLXFast.MLXFastKernel, values: MLXFast.MLXFastKernel
    ) {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let suffix = active ? "_depad" : ""
        let header = qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader
        let inputs = ["queries", "keys", "values", "selected", "q_offset"]
        return (
            MLXFast.metalKernel(
                name: qwen4SparseGQAKernelName(
                    "qwen4_parallel_qk_scores_rows" + suffix, gqa: gqa),
                inputNames: inputs, outputNames: ["output"],
                source: rowsSource(
                    Qwen4ExpParallelQSA.scoresSource(gqa: gqa, depad: active),
                    scoreBank: false),
                header: header, ensureRowContiguous: true),
            MLXFast.metalKernel(
                name: qwen4SparseGQAKernelName(
                    "qwen4_ordered_pv_from_scores_rows" + suffix, gqa: gqa),
                inputNames: inputs + ["score_bank"], outputNames: ["output"],
                source: rowsSource(
                    Qwen4ExpParallelQSA.valuesSource(gqa: gqa, depad: active),
                    scoreBank: true),
                header: header, ensureRowContiguous: true)
        )
    }

    /// The pipelined one-row source with threadgroup x as the batch row: its
    /// arrays offset to that row (`ROW_OUT`, `ROW_SCORES` elements a row of
    /// the output and score bank), then the one-row code unchanged on query 0.
    /// Only the buffers the source declares are offset.
    static func pipelinedRowsSource(
        _ base: String, keys: Bool, values: Bool, scoreBank: Bool
    ) -> String {
        let anchor = "uint3 tid = threadgroup_position_in_grid;"
        precondition(
            base.components(separatedBy: anchor).count == 2,
            "Qwen4 batched sparse rows: the pipelined one-row source moved")
        var lines = [
            "// Qwen4ExpBatchedSparseQSA: threadgroup x is the batch row.",
            "// Its arrays, then the pipelined one-row code on them as query 0.",
            "const uint batch_row = threadgroup_position_in_grid.x;",
            "queries += size_t(batch_row) * size_t(queries_strides[0]);",
        ]
        if keys { lines.append("keys += size_t(batch_row) * size_t(keys_strides[0]);") }
        if values { lines.append("values += size_t(batch_row) * size_t(values_strides[0]);") }
        lines.append("selected += size_t(batch_row) * size_t(selected_strides[0]);")
        lines.append("q_offset += 2u * batch_row;")
        lines.append("output += size_t(batch_row) * size_t(ROW_OUT);")
        if scoreBank {
            lines.append("score_bank += size_t(batch_row) * size_t(ROW_SCORES);")
        }
        let preamble = lines.map { "        " + $0 }.joined(separator: "\n") + "\n"
        return preamble
            + base.replacingOccurrences(
                of: anchor,
                with: "uint3 tid = uint3(0u, threadgroup_position_in_grid.y, "
                    + "threadgroup_position_in_grid.z);")
    }

    private static func makePipelinedKernels(gqa: Int, depad: Bool = false) -> (
        scores: MLXFast.MLXFastKernel, values: MLXFast.MLXFastKernel
    ) {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let suffix = active ? "_depad" : ""
        let header = qwen4SparseGQASteelHeader
        return (
            MLXFast.metalKernel(
                name: qwen4SparseGQAKernelName(
                    "qwen4_parallel_qk_scores_pipelined_rows" + suffix, gqa: gqa),
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"],
                source: pipelinedRowsSource(
                    Qwen4ExpDecodePV.scoresSource(gqa: gqa, depad: active), keys: true,
                    values: false, scoreBank: false),
                header: header, ensureRowContiguous: true),
            MLXFast.metalKernel(
                name: qwen4SparseGQAKernelName(
                    "qwen4_ordered_pv_pipelined_tilepos_rows" + suffix, gqa: gqa),
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: pipelinedRowsSource(
                    Qwen4ExpDecodePV.valuesTilePosSource(gqa: gqa, depad: active), keys: false,
                    values: true, scoreBank: true),
                header: header, ensureRowContiguous: true)
        )
    }

    private static let kernelsGQA8 = makeKernels(gqa: 8)
    private static let kernelsGQA12 = makeKernels(gqa: 12)
    private static let kernelsGQA8Depad = makeKernels(gqa: 8, depad: true)
    private static let pipelinedKernelsGQA8 = makePipelinedKernels(gqa: 8)
    private static let pipelinedKernelsGQA12 = makePipelinedKernels(gqa: 12)
    private static let pipelinedKernelsGQA8Depad = makePipelinedKernels(gqa: 8, depad: true)

    /// `Qwen4ExpParallelQSA.attend` (compact K/V, one decode query, unpipelined)
    /// of `rows` rows in one score launch and one value launch: `queries`
    /// `[rows, H, 1, D]`, `keys` / `values` `[rows, 2, 2051, D]` (each row's
    /// compact K/V), `blocks` `[rows, 1, 1, 512]` uint32, `offsets` `[rows, 2]`
    /// int32 (each row's query position and key count). Returns
    /// `[rows, H, 1, D]`, each row the bits of its one-row call.
    static func attendRows(
        queries: MLXArray, keys: MLXArray, values: MLXArray, blocks: MLXArray, offsets: MLXArray,
        gqa: Int, partitions: Int, pipelined: Bool = false, qsaGQA8Depad: Bool = false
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
        let depadActive = Qwen4ExpQSAGQA8Depad.geometryActive(
            gqa: gqa, kvHeads: kvHeads, headDim: headDim, depad: qsaGQA8Depad)
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depadActive)
        let warps = hPad / 8
        let bankRow = scoreRowElementsFor(gqa: gqa, depad: depadActive)
        let dtype = queries.dtype
        if pipelined {
            precondition(
                pipelinedPartitions.contains(partitions)
                    && Qwen4ExpDecodePV.covers(
                        valueTile: min(64, headDim / partitions), partitions: partitions,
                        compactKV: true)
            )
            let kernels =
                depadActive
                ? pipelinedKernelsGQA8Depad
                : (gqa == 8 ? pipelinedKernelsGQA8 : pipelinedKernelsGQA12)
            let bank = kernels.scores(
                [queries, keys, blocks, offsets],
                template: [
                    ("T", dtype), ("BK", 64), ("DC", 64), ("ROW_OUT", bankRow),
                ],
                grid: (rows * 32, kvHeads * warps, keyTiles), threadGroup: (32, warps, 1),
                outputShapes: [[rows, kvHeads, hPad, keyTiles * 64]], outputDTypes: [.float32])[0]
            return kernels.values(
                [queries, values, blocks, offsets, bank],
                template: [
                    ("T", dtype), ("BK", 64), ("DC", min(64, headDim / partitions)),
                    ("OPARTS", partitions), ("ROW_OUT", heads * headDim),
                    ("ROW_SCORES", bankRow),
                ],
                grid: (rows * 32, kvHeads * warps, partitions), threadGroup: (32, warps, 1),
                outputShapes: [[rows, heads, 1, headDim]], outputDTypes: [dtype])[0]
        }
        let kernels =
            depadActive ? kernelsGQA8Depad : (gqa == 8 ? kernelsGQA8 : kernelsGQA12)
        let common: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("BK", 64), ("COMPACT_KV", true), ("STRIDED_KV", false),
        ]
        let bank = kernels.scores(
            [queries, keys, values, blocks, offsets],
            template: common + [("DC", 64), ("OPARTS", 1), ("ROW_OUT", bankRow)],
            grid: (rows * 32, kvHeads * warps, keyTiles), threadGroup: (32, warps, 1),
            outputShapes: [[rows, kvHeads, hPad, keyTiles * 64]], outputDTypes: [.float32])[0]
        return kernels.values(
            [queries, keys, values, blocks, offsets, bank],
            template: common + [
                ("DC", min(64, headDim / partitions)), ("OPARTS", partitions),
                ("ROW_OUT", heads * headDim), ("ROW_SCORES", bankRow),
            ],
            grid: (rows * 32, kvHeads * warps, partitions), threadGroup: (32, warps, 1),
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
        let depad: Bool

        init(gqa: Int, dtype: String, partitions: Int, depad: Bool = false) {
            self.gqa = gqa
            self.dtype = dtype
            self.partitions = partitions
            self.depad = depad
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Kind: Bool] = [:]
    nonisolated(unsafe) private static var pipelinedVerdicts: [Kind: Bool] = [:]

    /// A kind's verdict (nil: not checked in this process; its rows then keep
    /// the per-row path: serving never checks on first use).
    static func verdict(_ kind: Kind) -> Bool? { lock.withLock { verdicts[kind] } }

    /// A kind's pipelined-kernel verdict (nil: not checked; the rows keep the
    /// unpipelined batched kernels).
    static var pipelinedKinds: [Kind] {
        lock.withLock { pipelinedVerdicts.filter(\.value).map(\.key) }
    }

    static func pipelinedVerdict(_ kind: Kind) -> Bool? {
        lock.withLock { pipelinedVerdicts[kind] }
    }

    /// Tests only.
    static func resetVerdictsForTesting() {
        lock.withLock {
            verdicts = [:]
            pipelinedVerdicts = [:]
        }
    }

    /// The batched kernels against the one-row ones (`Qwen4ExpParallelQSA
    /// .attend`, compact, unpipelined) on rows with fixed random inputs
    /// (distinct offsets, tails and selections, and query window `width` = 1 ... 6),
    /// bit for bit, twice.
    static func check(
        gqa: Int, dtype: DType, partitions: Int, rowOffsets: [Int] = [9_000, 30_001, 61_442],
        width: Int = 1, pipelined: Bool = false, depad: Bool = false
    ) -> Bool {
        precondition((1 ... 6).contains(width))
        if pipelined {
            precondition(
                pipelinedPartitions.contains(partitions)
                    && Qwen4ExpDecodePV.covers(
                        valueTile: min(64, headDim / partitions), partitions: partitions,
                        compactKV: true)
            )
        }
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
                offsets: flatOffsets, gqa: gqa, partitions: partitions, pipelined: pipelined,
                qsaGQA8Depad: depad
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
                    gqa: gqa
                ).output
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
        optimizations: Qwen4ExpSparseBatchOptimizations.Flags = [],
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        depad: Bool = false
    ) -> (checked: Int, failed: Int) {
        guard architectureVerified, Device.defaultDevice().deviceType == .gpu,
            qwen4SparseGQAGroups.contains(gqa)
        else { return (0, 0) }
        let depadActive = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let basePartitions = Qwen4ExpParallelQSA.valuePartitions(
            requested: nil,
            fallback: Qwen4ExpGatheredQSA.decodeOutputPartitions(environment: environment),
            compactKV: true, environment: environment)
        var candidates: Swift.Set<Int> = [basePartitions]
        if optimizations.contains(.adaptivePartitions) {
            for rows in 2 ... Qwen4ExpMultirow.maximumRows {
                for width in 1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens {
                    candidates.insert(
                        adaptivePartitions(
                            rows: rows, width: width, kvHeads: kvHeads, base: basePartitions))
                }
            }
        }
        if basePartitions == 32, let requested = optimizations.decodePartitions {
            candidates.insert(requested)
        }
        let partitionsList = candidates.sorted(by: >)
        var checked = 0
        var failed = 0
        for dtype in dtypes {
            for partitions in partitionsList {
                let kind = Kind(
                    gqa: gqa, dtype: String(describing: dtype), partitions: partitions,
                    depad: depadActive)
                checked += 1
                if !verify, let known = verdict(kind) {
                    if !known { failed += 1 }
                } else {
                    // Three rows pass the offsets in constant memory, five in
                    // device memory: both kernel variants, plus a multi-column
                    // verify check. The reference is the parent one-row kernel,
                    // so an active depad check proves bit-exact parent parity.
                    let same =
                        check(
                            gqa: gqa, dtype: dtype, partitions: partitions, depad: depadActive)
                        && check(
                            gqa: gqa, dtype: dtype, partitions: partitions,
                            rowOffsets: [2_051, 4_442, 9_003, 16_389, 33_000],
                            depad: depadActive)
                        && (!verify
                            || check(
                                gqa: gqa, dtype: dtype, partitions: partitions,
                                rowOffsets: [2_051, 16_389], width: 4, depad: depadActive))
                    lock.withLock { verdicts[kind] = same }
                    if !same { failed += 1 }
                }
                if optimizations.contains(.pipelined),
                    pipelinedPartitions.contains(partitions),
                    Qwen4ExpDecodePV.covers(
                        valueTile: min(64, headDim / partitions), partitions: partitions,
                        compactKV: true)
                {
                    checked += 1
                    if !verify, let known = pipelinedVerdict(kind) {
                        if !known { failed += 1 }
                    } else {
                        let same =
                            check(
                                gqa: gqa, dtype: dtype, partitions: partitions, pipelined: true,
                                depad: depadActive)
                            && check(
                                gqa: gqa, dtype: dtype, partitions: partitions,
                                rowOffsets: [2_051, 4_442, 9_003, 16_389, 33_000],
                                pipelined: true, depad: depadActive)
                            && (!verify
                                || check(
                                    gqa: gqa, dtype: dtype, partitions: partitions,
                                    rowOffsets: [2_051, 16_389], width: 4, pipelined: true,
                                    depad: depadActive))
                        lock.withLock { pipelinedVerdicts[kind] = same }
                        if !same { failed += 1 }
                    }
                }
            }
        }
        return (checked, failed)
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
