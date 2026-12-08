import Foundation
import MLX
import MLXFast
import os

/// Selected-row copies only: no attention math, selector readback, or backing
/// slab concatenation. Segmented storage follows PagedSegmentTransfers' exact
/// write-fence/completion-witness contract for hidden destination mutations.
/// `DARKBLOOM_QWEN4_PAGED_SELECTED_GATHER_BOUND=1` groups up to 17 current
/// segment buffers per pass; it is the default. Explicit zero retains the
/// previous per-segment read path. Only Qwen4 selected-row reads use this gate.
enum PagedSelectedGather {
    static let boundEnvFlag = "DARKBLOOM_QWEN4_PAGED_SELECTED_GATHER_BOUND"

    struct Plan {
        let table: MLXArray
        let segmentIDs: [Int]
    }

    static let maximumBindings = PagedSegmentDispatchPlan.maximumBindings
    static let bindingClasses = PagedSegmentDispatchPlan.bindingClasses

    static func boundEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        environment[boundEnvFlag, default: "1"] == "1"
    }

    private static let monolithic = MLXFast.metalKernel(
        name: "cbv2_paged_selected_gather",
        inputNames: ["keys", "values", "table", "indices", "length", "previous"],
        outputNames: ["output", "fence"],
        source: """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            const int token = indices[r];
            const size_t target = ((size_t)h * R + r) * D + d;
            T k = T(0), v = T(0);
            if (token >= 0 && token < length[0]) {
                const int page = table[token / S];
                const size_t source = (((size_t)page * H + h) * S + token % S) * D + d;
                k = keys[source]; v = values[source];
            }
            output[target] = k;
            output[(size_t)H * R * D + target] = v;
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """, ensureRowContiguous: true)

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var segmentedKernels: [Int: MLXFast.MLXFastKernel] = [:]

    private static let segmentedLegacy = MLXFast.metalKernel(
        name: "cbv2_segment_selected_gather",
        inputNames: ["storage", "table", "indices", "length", "output", "previous"],
        outputNames: ["fence"],
        source: """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            const int token = indices[r];
            if (token >= 0 && token < length[0]) {
                const int page = table[token / S];
                if (page > FIRST && page < END) {
                    const int local = page - FIRST;
                    const size_t source = (((size_t)local * H + h) * S + token % S) * D + d;
                    const size_t target = ((size_t)h * R + r) * D + d;
                    device T* destination = output;
                    destination[target] = storage[source];
                    destination[(size_t)H * R * D + target] = storage[VBASE + source];
                }
            }
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """, ensureRowContiguous: true, mutableInputs: ["output"])

    static func bindingBatches(segmentIDs: [Int]) -> [[Int]] {
        precondition(segmentIDs == Array(Set(segmentIDs)).sorted())
        return stride(from: 0, to: segmentIDs.count, by: maximumBindings).map {
            Array(segmentIDs[$0 ..< min($0 + maximumBindings, segmentIDs.count)])
        }
    }

    private static func bindingClass(for count: Int) -> Int {
        precondition(count > 0 && count <= maximumBindings)
        return bindingClasses.first { $0 >= count }!
    }

    private static func segmentedInputNames(bindings: Int) -> [String] {
        (0 ..< bindings).map { "segment\($0)" }
            + ["table", "indices", "length", "output", "previous", "bounds", "value_offsets"]
    }

    private static func segmentedSource(bindings: Int) -> String {
        let copies = (0 ..< bindings).map { index in
            let branch = index == 0 ? "if" : "else if"
            return """
                    \(branch) (page > bounds[\(2 * index)] && page < bounds[\(2 * index + 1)]) {
                        const int local = page - bounds[\(2 * index)];
                        const size_t source = (((size_t)local * H + h) * S + token % S) * D + d;
                        destination[target] = segment\(index)[source];
                        destination[(size_t)H * R * D + target] =
                            segment\(index)[size_t(value_offsets[\(index)]) + source];
                    }
                """
        }.joined(separator: "\n")
        return """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            const int token = indices[r];
            const size_t target = ((size_t)h * R + r) * D + d;
            device T* destination = output;
            if (token >= 0 && token < length[0]) {
                const int page = table[token / S];
            \(copies)
            }
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """
    }

    private static func segmentedKernel(bindings: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = segmentedKernels[bindings] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "cbv2_segment_selected_gather_bound\(bindings)",
                inputNames: segmentedInputNames(bindings: bindings),
                outputNames: ["fence"], source: segmentedSource(bindings: bindings),
                ensureRowContiguous: true, mutableInputs: ["output"])
            segmentedKernels[bindings] = kernel
            return kernel
        }
    }

    private static let complete = MLXFast.metalKernel(
        name: "cbv2_selected_gather_complete", inputNames: ["previous"], outputNames: ["witness"],
        source: "witness[0] = previous[0] + 1;", ensureRowContiguous: true)

    static func prepare(group: PagedKVGroup, pages: [Int32]) -> Plan {
        let segmentIDs =
            group.segmentLayout.map { layout in
                Array(Set(pages.map { layout.segmentIndex(page: $0) })).sorted()
            } ?? []
        return Plan(table: MLXArray(pages), segmentIDs: segmentIDs)
    }

    static func gather(group: PagedKVGroup, plan: Plan, indices: MLXArray, length: Int)
        -> (keys: MLXArray, values: MLXArray)
    {
        precondition(
            group.key.quantization == nil,
            "packed selected KV requires its typed native recent reader")
        precondition(indices.ndim == 1 && indices.dtype == .int32 && indices.size > 0)
        precondition(length > 0 && plan.table.size * group.pageSize >= length)
        let h = group.key.kvHeads
        let d = group.key.headDim
        let count = indices.size
        let logicalLength = MLXArray([Int32(length)])
        let common: [(String, any KernelTemplateArg)] = [
            ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize),
            ("R", count),
        ]
        let output: MLXArray
        if group.segmentLayout == nil {
            let results = monolithic(
                [group.kSlab, group.vSlab, plan.table, indices, logicalLength, group.writeFence],
                template: common,
                grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                outputShapes: [[2, 1, h, count, d], [1]], outputDTypes: [group.dtype, .int32])
            output = results[0]
            // Both outputs belong to the same primitive. Its fence carries the
            // read back-edge to subsequent writes, including rollback/rewrite.
            group.writeFence = results[1]
        } else {
            let destination = MLXArray.zeros([2, 1, h, count, d], dtype: group.dtype)
            var fence = group.writeFence
            if boundEnabled() {
                let batches = bindingBatches(segmentIDs: plan.segmentIDs)
                PagedSelectedGatherInvocation.record(
                    pages: plan.table.size, segments: plan.segmentIDs.count,
                    passes: batches.count, selectedRows: count)
                // Selected indices stay on-device. Each bounded pass binds up
                // to 17 current buffers and copies only its matching rows.
                for batch in batches {
                    let bindingCount = bindingClass(for: batch.count)
                    let segments = batch.map { index -> PagedKVSegment in
                        guard let segment = group.segments[index] else {
                            preconditionFailure("selected gather names an uncommitted segment")
                        }
                        return segment
                    }
                    var storage = segments.map(\.storage)
                    storage.append(
                        contentsOf: repeatElement(
                            storage[0], count: bindingCount - storage.count))
                    var bounds = segments.flatMap {
                        [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)]
                    }
                    bounds.append(
                        contentsOf: repeatElement(
                            Int32(0), count: 2 * (bindingCount - segments.count)))
                    var valueOffsets = segments.map { Int64($0.valueOffset) }
                    valueOffsets.append(
                        contentsOf: repeatElement(
                            Int64(0), count: bindingCount - segments.count))
                    fence =
                        segmentedKernel(bindings: bindingCount)(
                            storage + [
                                plan.table, indices, logicalLength, destination, fence,
                                MLXArray(bounds), MLXArray(valueOffsets),
                            ], template: common,
                            grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                            outputShapes: [[1]], outputDTypes: [.int32])[0]
                }
            } else {
                for index in plan.segmentIDs {
                    guard let segment = group.segments[index] else {
                        preconditionFailure("selected gather names an uncommitted segment")
                    }
                    fence =
                        segmentedLegacy(
                            [
                                segment.storage, plan.table, indices, logicalLength, destination,
                                fence,
                            ],
                            template: common + [
                                ("FIRST", segment.pages.lowerBound),
                                ("END", segment.pages.upperBound), ("VBASE", segment.valueOffset),
                            ],
                            grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                            outputShapes: [[1]], outputDTypes: [.int32])[0]
                }
            }
            fence =
                complete(
                    [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])[0]
            group.writeFence = fence
            output = depends(input: destination, dependencies: [fence])
        }
        return (output[0], output[1])
    }
}

extension PagedSelectedBlockGather {
    /// Whether `gather(into: batch)` can take a row of `group`: a segmented
    /// unquantized group of the batch's geometry, with a free slot. Checked
    /// before the row's write.
    static func accepts(group: PagedKVGroup, batch: PagedSelectedBlockBatch) -> Bool {
        guard group.key.quantization == nil, group.segmentLayout != nil,
            batch.count < batch.capacity
        else { return false }
        guard let geometry = batch.geometry else { return true }
        return geometry.h == group.key.kvHeads && geometry.d == group.key.headDim
            && geometry.dtype == group.dtype
    }

    /// `gather` of one decode query (`selected` `[1, 1, 512]`, the query at
    /// `queryOffset`) written into the next slot of `batch` instead of a
    /// destination of its own: the same passes, rows, zeros, fences and
    /// completion witness. The group must be `accepts`ed. Returns the slot.
    static func gather(
        group: PagedKVGroup, plan: PagedSelectedGather.Plan, selected: MLXArray,
        queryOffset: Int, keyTokens: Int, length: Int, into batch: PagedSelectedBlockBatch
    ) -> Int {
        precondition(accepts(group: group, batch: batch), "selected-block batch refused the row")
        precondition(
            selected.shape == [1, 1, blockBudget] && selected.dtype == .int32)
        precondition(length > 0 && plan.table.size * group.pageSize >= length)
        precondition(queryOffset >= 0 && keyTokens >= queryOffset + 1)
        let h = group.key.kvHeads
        let d = group.key.headDim
        let batches = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs)
        precondition(!batches.isEmpty, "selected gather needs at least one segment")
        batch.geometry = (h, d, group.dtype)
        let slot = batch.claim()
        let count = slotsPerQuery
        let rowElements = h * count * d
        let rowBase = MLXArray([Int64(slot * rowElements), Int64(batch.capacity * rowElements)])
        let rows = [
            plan.table, selected, MLXArray([Int32(queryOffset), Int32(keyTokens)]),
            MLXArray([Int32(length)]),
        ]
        let common: [(String, any KernelTemplateArg)] = [
            ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize), ("R", count),
        ]
        PagedSelectedGatherInvocation.record(
            pages: plan.table.size, segments: plan.segmentIDs.count,
            passes: batches.count, selectedRows: count)
        var fence = group.writeFence
        var first = true
        for pass in batches {
            let bindingCount = PagedSegmentDispatchPlan.bindingClasses.first {
                $0 >= pass.count
            }!
            let segments = pass.map { index -> PagedKVSegment in
                guard let segment = group.segments[index] else {
                    preconditionFailure("selected gather names an uncommitted segment")
                }
                return segment
            }
            var storage = segments.map(\.storage)
            storage.append(
                contentsOf: repeatElement(storage[0], count: bindingCount - storage.count))
            var bounds = segments.flatMap {
                [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)]
            }
            bounds.append(
                contentsOf: repeatElement(Int32(0), count: 2 * (bindingCount - segments.count)))
            var valueOffsets = segments.map { Int64($0.valueOffset) }
            valueOffsets.append(
                contentsOf: repeatElement(Int64(0), count: bindingCount - segments.count))
            let tail = [MLXArray(bounds), MLXArray(valueOffsets), rowBase]
            if let destination = batch.destination {
                fence =
                    batchedKernel(bindings: bindingCount, fresh: false, zeroElse: first)(
                        storage + rows + [destination, fence] + tail, template: common,
                        grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                        outputShapes: [[1]], outputDTypes: [.int32])[0]
            } else {
                let results = batchedKernel(bindings: bindingCount, fresh: true, zeroElse: true)(
                    storage + rows + [fence] + tail, template: common,
                    grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                    outputShapes: [[2, batch.capacity, h, count, d], [1]],
                    outputDTypes: [group.dtype, .int32])
                batch.destination = results[0]
                fence = results[1]
            }
            first = false
        }
        fence =
            complete(
                [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32])[0]
        group.writeFence = fence
        batch.fences.append(fence)
        return slot
    }
}

/// `PagedSelectedGather.gather` for Qwen4's sparse-QSA slots, with each
/// slot's token computed in the kernel from the selected 4-token blocks
/// (`[1, W, 512]` int32, chronological) instead of a separate index array:
/// per query `q` (absolute position `offset + q`), slots `0 ..< 2048` are the
/// selected blocks' four rows and slots `2048 ..< 2051` the incomplete tail,
/// with the Steel attention kernels' validity rules (`Qwen4ExpCompactQSA
/// .tokenIndices` built the same rows with MLX ops). Invalid slots are zero.
/// The first segment pass writes every slot (its rows or zero), so there is
/// no zero-filled destination; later passes write only their own rows.
/// The rows, fences and completion witness are `gather`'s.
enum PagedSelectedBlockGather {
    static let blockBudget = 512
    static let ratio = 4
    static let slotsPerQuery = blockBudget * ratio + ratio - 1

    /// The slot's token (or -1) and the copy or zero of every output row.
    private static let slotToken = """
            constexpr int kBudget = 512;
            constexpr int kRatio = 4;
            constexpr int kSlots = kBudget * kRatio + kRatio - 1;
            const int q = r / kSlots;
            const int slot = r - q * kSlots;
            const int q_abs = q_offset[0] + q;
            const int complete_blocks = (q_abs + 1) / kRatio;
            const int valid_blocks = complete_blocks < kBudget ? complete_blocks : kBudget;
            int token = -1;
            if (slot < kBudget * kRatio) {
                const int block_slot = slot / kRatio;
                if (block_slot < valid_blocks) {
                    const ulong candidate =
                        ulong(uint(selected[q * kBudget + block_slot])) * ulong(kRatio)
                        + ulong(slot % kRatio);
                    if (candidate < ulong(q_offset[1]) && candidate <= ulong(q_abs)) {
                        token = int(candidate);
                    }
                }
            } else {
                const int candidate = complete_blocks * kRatio + (slot - kBudget * kRatio);
                if (candidate < q_offset[1] && candidate <= q_abs) {
                    token = candidate;
                }
            }
        """

    private static let monolithic = MLXFast.metalKernel(
        name: "cbv2_paged_selected_block_gather",
        inputNames: ["keys", "values", "table", "selected", "q_offset", "length", "previous"],
        outputNames: ["output", "fence"],
        source: """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            \(slotToken)
            const size_t target = ((size_t)h * R + r) * D + d;
            T k = T(0), v = T(0);
            if (token >= 0 && token < length[0]) {
                const int page = table[token / S];
                const size_t source = (((size_t)page * H + h) * S + token % S) * D + d;
                k = keys[source]; v = values[source];
            }
            output[target] = k;
            output[(size_t)H * R * D + target] = v;
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """, ensureRowContiguous: true)

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var segmentedKernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func segmentCopies(bindings: Int, zeroElse: Bool, batched: Bool = false)
        -> String
    {
        let copies = (0 ..< bindings).map { index in
            let branch = index == 0 ? "if" : "else if"
            return """
                    \(branch) (page > bounds[\(2 * index)] && page < bounds[\(2 * index + 1)]) {
                        const int local = page - bounds[\(2 * index)];
                        const size_t source = (((size_t)local * H + h) * S + token % S) * D + d;
                        k = segment\(index)[source];
                        v = segment\(index)[size_t(value_offsets[\(index)]) + source];
                        owned = true;
                    }
                """
        }.joined(separator: "\n")
        return """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            \(slotToken)
            const size_t target = \(batched ? "size_t(row_base[0]) + " : "")((size_t)h * R + r) * D + d;
            T k = T(0), v = T(0);
            bool owned = false;
            if (token >= 0 && token < length[0]) {
                const int page = table[token / S];
            \(copies)
            }
            if (\(zeroElse ? "true" : "owned")) {
                output[target] = k;
                output[\(batched ? "size_t(row_base[1])" : "(size_t)H * R * D") + target] = v;
            }
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """
    }

    /// `first`: writes every slot into a fresh output; otherwise writes its
    /// own rows into `output` in place.
    private static func segmentedKernel(bindings: Int, first: Bool) -> MLXFast.MLXFastKernel {
        let key = "\(first ? "first" : "rest")\(bindings)"
        return kernelLock.withLock {
            if let cached = segmentedKernels[key] { return cached }
            let segments = (0 ..< bindings).map { "segment\($0)" }
            let rows = ["table", "selected", "q_offset", "length"]
            let kernel =
                first
                ? MLXFast.metalKernel(
                    name: "cbv2_segment_selected_block_gather_first\(bindings)",
                    inputNames: segments + rows + ["previous", "bounds", "value_offsets"],
                    outputNames: ["output", "fence"],
                    source: segmentCopies(bindings: bindings, zeroElse: true),
                    ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name: "cbv2_segment_selected_block_gather_rest\(bindings)",
                    inputNames: segments + rows + [
                        "output", "previous", "bounds", "value_offsets",
                    ],
                    outputNames: ["fence"],
                    source: segmentCopies(bindings: bindings, zeroElse: false),
                    ensureRowContiguous: true, mutableInputs: ["output"])
            segmentedKernels[key] = kernel
            return kernel
        }
    }

    /// `segmentedKernel` writing one row of a batch destination
    /// `[2, rows, H, R, D]` (`row_base`: the row's first element, the value
    /// block's start): `fresh` makes the destination (the batch's first row),
    /// otherwise the destination is written in place; `zeroElse` writes every
    /// slot of the row (its first pass), else only the pass's own rows.
    private static func batchedKernel(bindings: Int, fresh: Bool, zeroElse: Bool)
        -> MLXFast.MLXFastKernel
    {
        let key = "batched-\(fresh ? "fresh" : (zeroElse ? "into" : "rest"))\(bindings)"
        return kernelLock.withLock {
            if let cached = segmentedKernels[key] { return cached }
            let segments = (0 ..< bindings).map { "segment\($0)" }
            let rows = ["table", "selected", "q_offset", "length"]
            let source = segmentCopies(bindings: bindings, zeroElse: zeroElse, batched: true)
            let kernel =
                fresh
                ? MLXFast.metalKernel(
                    name: "cbv2_segment_selected_block_gather_batch_first\(bindings)",
                    inputNames: segments + rows + [
                        "previous", "bounds", "value_offsets", "row_base",
                    ],
                    outputNames: ["output", "fence"], source: source, ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name:
                        "cbv2_segment_selected_block_gather_batch_\(zeroElse ? "into" : "rest")\(bindings)",
                    inputNames: segments + rows
                        + ["output", "previous", "bounds", "value_offsets", "row_base"],
                    outputNames: ["fence"], source: source, ensureRowContiguous: true,
                    mutableInputs: ["output"])
            segmentedKernels[key] = kernel
            return kernel
        }
    }

    private static let complete = MLXFast.metalKernel(
        name: "cbv2_selected_block_gather_complete", inputNames: ["previous"],
        outputNames: ["witness"], source: "witness[0] = previous[0] + 1;",
        ensureRowContiguous: true)

    /// `selected` `[1, W, 512]` int32 (each row chronological), the window's
    /// first query at absolute position `queryOffset`, `keyTokens` the
    /// attention's key count (`queryOffset + W`), `length` the row's logical
    /// length after the window's write. Returns `[1, H, W * 2051, D]` keys and
    /// values, exactly `PagedSelectedGather.gather(tokenIndices(selected,
    /// queryOffset, keyTokens), length)`.
    static func gather(
        group: PagedKVGroup, plan: PagedSelectedGather.Plan, selected: MLXArray,
        queryOffset: Int, keyTokens: Int, length: Int
    ) -> (keys: MLXArray, values: MLXArray) {
        precondition(
            group.key.quantization == nil,
            "packed selected KV requires its typed native recent reader")
        precondition(
            selected.ndim == 3 && selected.dim(0) == 1 && selected.dim(2) == blockBudget
                && selected.dtype == .int32)
        precondition(length > 0 && plan.table.size * group.pageSize >= length)
        precondition(queryOffset >= 0 && keyTokens >= queryOffset + selected.dim(1))
        let h = group.key.kvHeads
        let d = group.key.headDim
        let count = selected.dim(1) * slotsPerQuery
        let rows = [
            plan.table, selected, MLXArray([Int32(queryOffset), Int32(keyTokens)]),
            MLXArray([Int32(length)]),
        ]
        let common: [(String, any KernelTemplateArg)] = [
            ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize), ("R", count),
        ]
        let outputShape = [2, 1, h, count, d]
        let output: MLXArray
        if group.segmentLayout == nil {
            let results = monolithic(
                [group.kSlab, group.vSlab] + rows + [group.writeFence],
                template: common,
                grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                outputShapes: [outputShape, [1]], outputDTypes: [group.dtype, .int32])
            output = results[0]
            group.writeFence = results[1]
        } else {
            let batches = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs)
            precondition(!batches.isEmpty, "selected gather needs at least one segment")
            PagedSelectedGatherInvocation.record(
                pages: plan.table.size, segments: plan.segmentIDs.count,
                passes: batches.count, selectedRows: count)
            var fence = group.writeFence
            var destination: MLXArray?
            for batch in batches {
                let bindingCount = PagedSegmentDispatchPlan.bindingClasses.first {
                    $0 >= batch.count
                }!
                let segments = batch.map { index -> PagedKVSegment in
                    guard let segment = group.segments[index] else {
                        preconditionFailure("selected gather names an uncommitted segment")
                    }
                    return segment
                }
                var storage = segments.map(\.storage)
                storage.append(
                    contentsOf: repeatElement(storage[0], count: bindingCount - storage.count))
                var bounds = segments.flatMap {
                    [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)]
                }
                bounds.append(
                    contentsOf: repeatElement(Int32(0), count: 2 * (bindingCount - segments.count)))
                var valueOffsets = segments.map { Int64($0.valueOffset) }
                valueOffsets.append(
                    contentsOf: repeatElement(Int64(0), count: bindingCount - segments.count))
                let tail = [MLXArray(bounds), MLXArray(valueOffsets)]
                if let current = destination {
                    fence =
                        segmentedKernel(bindings: bindingCount, first: false)(
                            storage + rows + [current, fence] + tail, template: common,
                            grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                            outputShapes: [[1]], outputDTypes: [.int32])[0]
                } else {
                    let results = segmentedKernel(bindings: bindingCount, first: true)(
                        storage + rows + [fence] + tail, template: common,
                        grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                        outputShapes: [outputShape, [1]], outputDTypes: [group.dtype, .int32])
                    destination = results[0]
                    fence = results[1]
                }
            }
            fence =
                complete(
                    [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])[0]
            group.writeFence = fence
            output = depends(input: destination!, dependencies: [fence])
        }
        return (output[0], output[1])
    }
}

/// Several rows' decode gathers (`PagedSelectedBlockGather.gather`, one
/// query each) written into ONE `[2, rows, H, 2051, D]` destination, row
/// `slot` at `[_, slot]`, so a batched attention reads every row's compact K/V
/// in place (Qwen4 A3B batched sparse rows, `Qwen4ExpBatchedSparseQSA`). Each
/// row's passes copy the same rows (or zeros) to the same positions of its
/// slot as its own gather's output, in the same fence order.
///
/// The destination is allocated at `capacity` rows (a size stable across
/// steps, so MLX's buffer cache serves it); slots past `count` are never
/// written and never read.
public final class PagedSelectedBlockBatch {
    public let capacity: Int
    public private(set) var count = 0
    fileprivate var destination: MLXArray?
    /// Every row's completion witness, in slot order.
    fileprivate var fences: [MLXArray] = []
    fileprivate var geometry: (h: Int, d: Int, dtype: DType)?

    public init(capacity: Int) {
        precondition(capacity >= 1)
        self.capacity = capacity
    }

    /// Slots `0 ..< count`' keys and values `[count, H, 2051, D]`, ordered
    /// after every row's gather. Nil before the first row.
    public func gathered() -> (keys: MLXArray, values: MLXArray)? {
        guard count > 0, let destination else { return nil }
        let ordered = depends(input: destination, dependencies: fences)
        return (ordered[0, 0 ..< count], ordered[1, 0 ..< count])
    }

    fileprivate func claim() -> Int {
        precondition(count < capacity, "selected-block batch is full")
        count += 1
        return count - 1
    }
}

public enum PagedSelectedGatherInvocation: Sendable {
    private static let lock = NSLock()
    private static let logger = Logger(subsystem: "darkbloom", category: "PagedSelectedGather")
    private static let diagnoseFirstPlan =
        Qwen4ExpEnvironment.snapshot[
            "DARKBLOOM_QWEN4_PAGED_SELECTED_GATHER_DIAGNOSTICS"] == "1"
    nonisolated(unsafe) private static var didRecord = false
    nonisolated(unsafe) private static var calls = 0

    static func record(pages: Int, segments: Int, passes: Int, selectedRows: Int) {
        guard diagnoseFirstPlan else { return }
        let first = lock.withLock {
            calls += 1
            if didRecord { return false }
            didRecord = true
            return true
        }
        if first {
            logger.info(
                "paged_selected_gather first_planned_call=1 pages=\(pages, privacy: .public) segments=\(segments, privacy: .public) passes=\(passes, privacy: .public) selected_rows=\(selectedRows, privacy: .public) max_bindings=\(PagedSelectedGather.maximumBindings, privacy: .public)"
            )
        }
    }

    public static func snapshot() -> Int { lock.withLock { calls } }
}
