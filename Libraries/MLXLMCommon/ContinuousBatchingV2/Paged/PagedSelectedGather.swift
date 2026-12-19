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
        let pageCount: Int

        init(table: MLXArray, segmentIDs: [Int], pageCount: Int? = nil) {
            let count = pageCount ?? table.size
            precondition(count >= 0 && count <= table.size)
            self.table = table
            self.segmentIDs = segmentIDs
            self.pageCount = count
        }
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
        precondition(length > 0 && plan.pageCount * group.pageSize >= length)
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
                    pages: plan.pageCount, segments: plan.segmentIDs.count,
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
                    let tail: [MLXArray]
                    if PagedSegmentBindingCache.isEnabled {
                        let metadata = PagedSegmentBindingCache.metadata(
                            bindingCount: bindingCount, segments: segments)
                        tail = [metadata.bounds, metadata.valueOffsets]
                    } else {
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
                        tail = [MLXArray(bounds), MLXArray(valueOffsets)]
                    }
                    fence =
                        segmentedKernel(bindings: bindingCount)(
                            storage
                                + [plan.table, indices, logicalLength, destination, fence] + tail,
                            template: common,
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
    /// Whether `gather(into: batch)` can take `queries` queries of `group`: a
    /// segmented unquantized group of the batch's geometry, with `queries`
    /// free slots. Checked before the row's write.
    static func accepts(
        group: PagedKVGroup, batch: PagedSelectedBlockBatch, queries: Int = 1
    ) -> Bool {
        guard group.key.quantization == nil, group.segmentLayout != nil,
            queries >= 1, batch.count + queries <= batch.capacity
        else { return false }
        guard let geometry = batch.geometry else { return true }
        return geometry.h == group.key.kvHeads && geometry.d == group.key.headDim
            && geometry.dtype == group.dtype
    }

    /// `gather` of `1 ... 6` queries (`selected` `[1, W, 512]`, the window's
    /// first query at `queryOffset`) written into the next `W` contiguous slots
    /// of `batch` instead of a destination of its own: the same passes, rows,
    /// zeros, fences and completion witness. The group must be `accepts`ed.
    /// Returns the first slot (`slot ..< slot + W`).
    static func gather(
        group: PagedKVGroup, plan: PagedSelectedGather.Plan, selected: MLXArray,
        queryOffset: Int, keyTokens: Int, length: Int, into batch: PagedSelectedBlockBatch,
        vectorized: Bool
    ) -> Int {
        precondition(
            selected.ndim == 3 && selected.dim(0) == 1 && (1 ... 6).contains(selected.dim(1))
                && selected.dim(2) == blockBudget && selected.dtype == .int32)
        let width = selected.dim(1)
        precondition(
            accepts(group: group, batch: batch, queries: width),
            "selected-block batch refused the row")
        precondition(length > 0 && plan.pageCount * group.pageSize >= length)
        precondition(queryOffset >= 0 && keyTokens >= queryOffset + width)
        let h = group.key.kvHeads
        let d = group.key.headDim
        let batches = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs)
        precondition(!batches.isEmpty, "selected gather needs at least one segment")
        batch.geometry = (h, d, group.dtype)
        let slot = batch.claim(count: width)
        let count = width * slotsPerQuery
        precondition(vectorized || width == 1)
        let gridX = vectorized ? copyThreads(headDim: d) : d
        let tgX = min(256, gridX)
        let kernelForPass = vectorized ? batchedKernel : Qwen4LegacyGather.batchedKernel
        let rowElements = h * slotsPerQuery * d
        let rowBase = MLXArray([Int64(slot * rowElements), Int64(batch.capacity * rowElements)])
        let rows = [
            plan.table, selected, MLXArray([Int32(queryOffset), Int32(keyTokens)]),
            MLXArray([Int32(length)]),
        ]
        var common: [(String, any KernelTemplateArg)] = [
            ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize),
        ]
        if !vectorized { common.append(("R", count)) }
        PagedSelectedGatherInvocation.record(
            pages: plan.pageCount, segments: plan.segmentIDs.count,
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
            let metadataTail: [MLXArray]
            if PagedSegmentBindingCache.isEnabled {
                let metadata = PagedSegmentBindingCache.metadata(
                    bindingCount: bindingCount, segments: segments)
                metadataTail = [metadata.bounds, metadata.valueOffsets]
            } else {
                var bounds = segments.flatMap {
                    [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)]
                }
                bounds.append(
                    contentsOf: repeatElement(
                        Int32(0), count: 2 * (bindingCount - segments.count)))
                var valueOffsets = segments.map { Int64($0.valueOffset) }
                valueOffsets.append(
                    contentsOf: repeatElement(Int64(0), count: bindingCount - segments.count))
                metadataTail = [MLXArray(bounds), MLXArray(valueOffsets)]
            }
            let tail = metadataTail + [rowBase]
            if let destination = batch.destination {
                fence =
                    kernelForPass(bindingCount, false, first)(
                        storage + rows + [destination, fence] + tail, template: common,
                        grid: (gridX, h, count), threadGroup: (tgX, 1, 1),
                        outputShapes: [[1]], outputDTypes: [.int32])[0]
            } else {
                let results = kernelForPass(bindingCount, true, true)(
                    storage + rows + [fence] + tail, template: common,
                    grid: (gridX, h, count), threadGroup: (tgX, 1, 1),
                    outputShapes: [[2, batch.capacity, h, slotsPerQuery, d], [1]],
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

    /// One threadgroup per `(kvHead, slot)` row: lane 0 resolves the slot's
    /// token, page and segment once, broadcasts through threadgroup memory, and
    /// all lanes copy the row with 4-element vectors when `D % 4 == 0`.
    private static func copyThreads(headDim d: Int) -> Int {
        min(256, d % 4 == 0 ? d / 4 : d)
    }

    /// The slot's token (or -1), computed once in threadgroup lane 0.
    private static let slotToken = """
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
        name: "cbv2_paged_selected_block_gather_v2",
        inputNames: ["keys", "values", "table", "selected", "q_offset", "length", "previous"],
        outputNames: ["output", "fence"],
        source: """
            threadgroup int tg_page;
            threadgroup int tg_slot;
            const int tid = int(thread_position_in_threadgroup.x);
            const int tgx = int(threads_per_threadgroup.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            constexpr int kBudget = 512;
            constexpr int kRatio = 4;
            constexpr int kSlots = kBudget * kRatio + kRatio - 1;
            const int q = r / kSlots;
            const int slot = r - q * kSlots;
            if (tid == 0) {
                \(slotToken)
                int page = -1;
                int page_slot = 0;
                if (token >= 0 && token < length[0]) {
                    page = table[token / S];
                    page_slot = token % S;
                }
                tg_page = page;
                tg_slot = page_slot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int page = tg_page;
            const size_t row_target = ((size_t)h * R + r) * D;
            device T* dst_k = output + row_target;
            device T* dst_v = dst_k + (size_t)H * R * D;
            if (page >= 0) {
                const size_t row_source = (((size_t)page * H + h) * S + tg_slot) * D;
                const device T* src_k = keys + row_source;
                const device T* src_v = values + row_source;
                if (D % 4 == 0) {
                    device vec<T, 4>* dk4 = reinterpret_cast<device vec<T, 4>*>(dst_k);
                    device vec<T, 4>* dv4 = reinterpret_cast<device vec<T, 4>*>(dst_v);
                    const device vec<T, 4>* sk4 = reinterpret_cast<const device vec<T, 4>*>(src_k);
                    const device vec<T, 4>* sv4 = reinterpret_cast<const device vec<T, 4>*>(src_v);
                    for (int idx = tid; idx < D / 4; idx += tgx) {
                        dk4[idx] = sk4[idx];
                        dv4[idx] = sv4[idx];
                    }
                } else {
                    for (int idx = tid; idx < D; idx += tgx) {
                        dst_k[idx] = src_k[idx];
                        dst_v[idx] = src_v[idx];
                    }
                }
            } else {
                if (D % 4 == 0) {
                    device vec<T, 4>* dk4 = reinterpret_cast<device vec<T, 4>*>(dst_k);
                    device vec<T, 4>* dv4 = reinterpret_cast<device vec<T, 4>*>(dst_v);
                    const vec<T, 4> z4 = vec<T, 4>(T(0));
                    for (int idx = tid; idx < D / 4; idx += tgx) {
                        dk4[idx] = z4;
                        dv4[idx] = z4;
                    }
                } else {
                    for (int idx = tid; idx < D; idx += tgx) {
                        dst_k[idx] = T(0);
                        dst_v[idx] = T(0);
                    }
                }
            }
            if (h == 0 && tid == 0 && r == 0) fence[0] = previous[0] + 1;
            """, ensureRowContiguous: true)

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var segmentedKernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func segmentCopies(bindings: Int, zeroElse: Bool, batched: Bool = false)
        -> String
    {
        let copies = (0 ..< bindings).map { index in
            "        case \(index): src = segment\(index); break;"
        }.joined(separator: "\n")
        return """
            threadgroup int tg_seg;
            threadgroup int tg_local;
            threadgroup int tg_slot;
            const int tid = int(thread_position_in_threadgroup.x);
            const int tgx = int(threads_per_threadgroup.x);
            const int h = int(thread_position_in_grid.y);
            const int r = int(thread_position_in_grid.z);
            constexpr int kBudget = 512;
            constexpr int kRatio = 4;
            constexpr int kSlots = kBudget * kRatio + kRatio - 1;
            const int q = r / kSlots;
            const int slot = r - q * kSlots;
            if (tid == 0) {
                \(slotToken)
                int seg = -1;
                int local = 0;
                int page_slot = 0;
                if (token >= 0 && token < length[0]) {
                    const int page = table[token / S];
                    page_slot = token % S;
                    for (int i = 0; i < \(bindings); ++i) {
                        const int lo = bounds[2 * i];
                        const int hi = bounds[2 * i + 1];
                        if (page > lo && page < hi) {
                            seg = i;
                            local = page - lo;
                            break;
                        }
                    }
                }
                tg_seg = seg;
                tg_local = local;
                tg_slot = page_slot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int seg = tg_seg;
            const size_t row_target = \(batched ? "size_t(row_base[0]) + (((size_t)q * H + h) * kSlots + slot) * D" : "((size_t)h * R + r) * D");
            const size_t v_dst_stride = \(batched ? "size_t(row_base[1])" : "(size_t)H * R * D");
            device T* dst_k = output + row_target;
            device T* dst_v = dst_k + v_dst_stride;
            if (seg >= 0) {
                const device T* src = segment0;
                switch (seg) {
            \(copies)
                default: break;
                }
                const size_t row_source = (((size_t)tg_local * H + h) * S + tg_slot) * D;
                const device T* src_k = src + row_source;
                const device T* src_v = src + size_t(value_offsets[seg]) + row_source;
                if (D % 4 == 0) {
                    device vec<T, 4>* dk4 = reinterpret_cast<device vec<T, 4>*>(dst_k);
                    device vec<T, 4>* dv4 = reinterpret_cast<device vec<T, 4>*>(dst_v);
                    const device vec<T, 4>* sk4 = reinterpret_cast<const device vec<T, 4>*>(src_k);
                    const device vec<T, 4>* sv4 = reinterpret_cast<const device vec<T, 4>*>(src_v);
                    for (int idx = tid; idx < D / 4; idx += tgx) {
                        dk4[idx] = sk4[idx];
                        dv4[idx] = sv4[idx];
                    }
                } else {
                    for (int idx = tid; idx < D; idx += tgx) {
                        dst_k[idx] = src_k[idx];
                        dst_v[idx] = src_v[idx];
                    }
                }
            } else if (\(zeroElse ? "true" : "false")) {
                if (D % 4 == 0) {
                    device vec<T, 4>* dk4 = reinterpret_cast<device vec<T, 4>*>(dst_k);
                    device vec<T, 4>* dv4 = reinterpret_cast<device vec<T, 4>*>(dst_v);
                    const vec<T, 4> z4 = vec<T, 4>(T(0));
                    for (int idx = tid; idx < D / 4; idx += tgx) {
                        dk4[idx] = z4;
                        dv4[idx] = z4;
                    }
                } else {
                    for (int idx = tid; idx < D; idx += tgx) {
                        dst_k[idx] = T(0);
                        dst_v[idx] = T(0);
                    }
                }
            }
            if (h == 0 && tid == 0 && r == 0) fence[0] = previous[0] + 1;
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
                    name: "cbv2_segment_selected_block_gather_v2_first\(bindings)",
                    inputNames: segments + rows + ["previous", "bounds", "value_offsets"],
                    outputNames: ["output", "fence"],
                    source: segmentCopies(bindings: bindings, zeroElse: true),
                    ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name: "cbv2_segment_selected_block_gather_v2_rest\(bindings)",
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
                    name: "cbv2_segment_selected_block_gather_v2_batch_first\(bindings)",
                    inputNames: segments + rows + [
                        "previous", "bounds", "value_offsets", "row_base",
                    ],
                    outputNames: ["output", "fence"], source: source, ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name:
                        "cbv2_segment_selected_block_gather_v2_batch_\(zeroElse ? "into" : "rest")\(bindings)",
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
        queryOffset: Int, keyTokens: Int, length: Int, vectorized: Bool
    ) -> (keys: MLXArray, values: MLXArray) {
        precondition(
            group.key.quantization == nil,
            "packed selected KV requires its typed native recent reader")
        precondition(
            selected.ndim == 3 && selected.dim(0) == 1 && selected.dim(2) == blockBudget
                && selected.dtype == .int32)
        precondition(length > 0 && plan.pageCount * group.pageSize >= length)
        precondition(queryOffset >= 0 && keyTokens >= queryOffset + selected.dim(1))
        let h = group.key.kvHeads
        let d = group.key.headDim
        let count = selected.dim(1) * slotsPerQuery
        let gridX = vectorized ? copyThreads(headDim: d) : d
        let tgX = min(256, gridX)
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
            let kernel = vectorized ? monolithic : Qwen4LegacyGather.monolithic
            let results = kernel(
                [group.kSlab, group.vSlab] + rows + [group.writeFence],
                template: common,
                grid: (gridX, h, count), threadGroup: (tgX, 1, 1),
                outputShapes: [outputShape, [1]], outputDTypes: [group.dtype, .int32])
            output = results[0]
            group.writeFence = results[1]
        } else {
            let batches = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs)
            precondition(!batches.isEmpty, "selected gather needs at least one segment")
            PagedSelectedGatherInvocation.record(
                pages: plan.pageCount, segments: plan.segmentIDs.count,
                passes: batches.count, selectedRows: count)
            var fence = group.writeFence
            let kernelForPass = vectorized ? segmentedKernel : Qwen4LegacyGather.segmentedKernel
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
                let tail: [MLXArray]
                if PagedSegmentBindingCache.isEnabled {
                    let metadata = PagedSegmentBindingCache.metadata(
                        bindingCount: bindingCount, segments: segments)
                    tail = [metadata.bounds, metadata.valueOffsets]
                } else {
                    var bounds = segments.flatMap {
                        [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)]
                    }
                    bounds.append(
                        contentsOf: repeatElement(
                            Int32(0), count: 2 * (bindingCount - segments.count)))
                    var valueOffsets = segments.map { Int64($0.valueOffset) }
                    valueOffsets.append(
                        contentsOf: repeatElement(Int64(0), count: bindingCount - segments.count))
                    tail = [MLXArray(bounds), MLXArray(valueOffsets)]
                }
                if let current = destination {
                    fence =
                        kernelForPass(bindingCount, false)(
                            storage + rows + [current, fence] + tail, template: common,
                            grid: (gridX, h, count), threadGroup: (tgX, 1, 1),
                            outputShapes: [[1]], outputDTypes: [.int32])[0]
                } else {
                    let results = kernelForPass(bindingCount, true)(
                        storage + rows + [fence] + tail, template: common,
                        grid: (gridX, h, count), threadGroup: (tgX, 1, 1),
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

/// Several rows' decode or verify gathers (`PagedSelectedBlockGather.gather`,
/// `1 ... 6` queries each) written into ONE `[2, slots, H, 2051, D]`
/// destination, each query's slot at `[_, slot]`, so a batched attention reads
/// every query's compact K/V in place (Qwen4 A3B batched sparse rows,
/// `Qwen4ExpBatchedSparseQSA`). Each row's passes copy the same rows (or zeros)
/// to the same positions of its slots as its own gather's output, in the same
/// fence order.
///
/// The destination is allocated at `capacity` query slots (a size stable across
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

    fileprivate func claim(count added: Int = 1) -> Int {
        precondition(added >= 1 && count + added <= capacity, "selected-block batch is full")
        let first = count
        count += added
        return first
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
