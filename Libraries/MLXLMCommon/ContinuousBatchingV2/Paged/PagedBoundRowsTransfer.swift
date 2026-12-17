import Foundation
import MLX

/// Several rows' decode K/V written and read in one launch per segment binding
/// batch, for Qwen4 A3B exact multirow attention (`PagedLayerCache.qwen4AttendRowsDense`,
/// `DARKBLOOM_QWEN4_DENSE_ROWS_READ`). Same slots, same bytes, same fences as
/// `PagedSegmentTransfers.write` / `gatherCombined`, which launch once per
/// segment the slots touch:
/// - `write` reads `[B, H, L, D]` keys and values through their strides (no
///   transposed copy per launch) and writes each column to the slot the caller
///   reserved, in every segment of the batch;
/// - `gather` reads the slots in order into `[2, 1, H, columns, D]`. Its first
///   pass writes every column (the slot's row, or zero: today's zero-filled
///   tail `[slots, columns)`); later passes write only their own slots. Every
///   slot belongs to exactly one segment, so every column ends with the row the
///   combined gather copies.
///
/// Both chain on the group's write fence and publish the same completion
/// witness kernel (`cbv2_segment_transfer_complete`) as the group's write fence.
/// Slot lists, page bounds and value offsets reach the kernels at run time; the
/// templates are the group's own dtype and geometry (fixed per model) and the
/// binding class (`PagedSegmentDispatchPlan.bindingClasses`).
enum PagedBoundRowsTransfer {
    /// Whether a group can be written and read this way (unquantized,
    /// segmented, symmetric).
    static func accepts(group: PagedKVGroup) -> Bool {
        group.key.quantization == nil && group.segmentLayout != nil && !group.key.isAsymmetric
    }

    /// The segment owning each slot's page, ascending and without repeats; the
    /// same pages `PagedSegmentTransfers.buckets` resolves (and checks).
    static func segmentIDs(group: PagedKVGroup, slots: [Int32]) -> [Int] {
        let layout = group.segmentLayout!
        let pageSize = Int32(group.pageSize)
        var ids = Set<Int>()
        var lastPage: Int32 = -1
        for position in slots {
            precondition(position >= 0)
            let page = position / pageSize
            if page != lastPage {
                precondition(group.isAllocatable(page))
                ids.insert(layout.segmentIndex(page: page))
                lastPage = page
            }
        }
        return ids.sorted()
    }

    /// One pass's segment bindings, padded to its binding class (padding binds
    /// the first segment again under empty bounds, so it owns no page).
    private static func bindings(group: PagedKVGroup, pass: [Int]) -> (
        count: Int, storage: [MLXArray], tail: [MLXArray]
    ) {
        let count = PagedSegmentDispatchPlan.bindingClasses.first { $0 >= pass.count }!
        let segments = pass.map { index -> PagedKVSegment in
            guard let segment = group.segments[index] else {
                preconditionFailure("bound rows transfer names an uncommitted segment")
            }
            return segment
        }
        var storage = segments.map(\.storage)
        storage.append(contentsOf: repeatElement(storage[0], count: count - storage.count))
        let tail: [MLXArray]
        if PagedSegmentBindingCache.isEnabled {
            let metadata = PagedSegmentBindingCache.metadata(
                bindingCount: count, segments: segments)
            tail = [metadata.bounds, metadata.valueOffsets]
        } else {
            var bounds = segments.flatMap {
                [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)]
            }
            bounds.append(contentsOf: repeatElement(Int32(0), count: 2 * (count - segments.count)))
            var valueOffsets = segments.map { Int64($0.valueOffset) }
            valueOffsets.append(contentsOf: repeatElement(Int64(0), count: count - segments.count))
            tail = [MLXArray(bounds), MLXArray(valueOffsets)]
        }
        return (count, storage, tail)
    }

    // MARK: - Write

    /// Each thread copies one element of one column to the binding that owns
    /// its slot's page (none of the others).
    private static func writeSource(bindings: Int) -> String {
        let copies = (0 ..< bindings).map { index in
            let branch = index == 0 ? "if" : "else if"
            return """
                    \(branch) (page > bounds[\(2 * index)] && page < bounds[\(2 * index + 1)]) {
                        const int local = page - bounds[\(2 * index)];
                        const size_t target = (((size_t)local * H + h) * S + slot) * D + d;
                        segment\(index)[target] = keys[source_k];
                        segment\(index)[size_t(value_offsets[\(index)]) + target] = values[source_v];
                    }
                """
        }.joined(separator: "\n")
        return """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int n = int(thread_position_in_grid.z);
            const int L = keys_shape[2];
            const int b = n / L;
            const int t = n - b * L;
            const size_t source_k = (size_t)b * keys_strides[0] + (size_t)h * keys_strides[1]
                + (size_t)t * keys_strides[2] + (size_t)d * keys_strides[3];
            const size_t source_v = (size_t)b * values_strides[0] + (size_t)h * values_strides[1]
                + (size_t)t * values_strides[2] + (size_t)d * values_strides[3];
            const int position = slots[n];
            const int page = position / S;
            const int slot = position - page * S;
            \(copies)
            if (h == 0 && d == 0 && n == 0) fence[0] = previous[0] + 1;
            """
    }

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func writeKernel(bindings: Int) -> MLXFast.MLXFastKernel {
        let key = "write\(bindings)"
        return kernelLock.withLock {
            if let cached = kernels[key] { return cached }
            let segments = (0 ..< bindings).map { "segment\($0)" }
            // Strided K/V: no implicit contiguous copy (the segments are
            // contiguous backing, which a mutable input must be).
            let kernel = MLXFast.metalKernel(
                name: "cbv2_bound_rows_write\(bindings)",
                inputNames: ["keys", "values"] + segments
                    + ["slots", "previous", "bounds", "value_offsets"],
                outputNames: ["fence"],
                source: writeSource(bindings: bindings),
                ensureRowContiguous: false, mutableInputs: segments)
            kernels[key] = kernel
            return kernel
        }
    }

    /// `PagedSegmentTransfers.write` of `[B, H, L, D]` keys and values (column
    /// `b * L + t` to `slots[b * L + t]`), one launch per binding batch. The
    /// caller validated dtype and shape exactly as `PagedKVPool.writeTokens`
    /// does and reserved `slots` (`PagedSequenceKV.reserveNativeWriteSlots`).
    static func write(group: PagedKVGroup, slots: [Int32], keys: MLXArray, values: MLXArray) {
        precondition(accepts(group: group), "bound rows write needs a segmented native group")
        let h = group.key.kvHeads
        let d = group.key.headDim
        precondition(keys.ndim == 4 && values.shape == keys.shape)
        precondition(keys.dim(1) == h && keys.dim(3) == d)
        let count = keys.dim(0) * keys.dim(2)
        precondition(count == slots.count && count > 0)
        let batches = PagedSelectedGather.bindingBatches(
            segmentIDs: segmentIDs(group: group, slots: slots))
        let slotArray = MLXArray(slots)
        let common: [(String, any KernelTemplateArg)] = [
            ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize),
        ]
        for pass in batches {
            let binding = bindings(group: group, pass: pass)
            group.writeFence =
                writeKernel(bindings: binding.count)(
                    [keys, values] + binding.storage + [slotArray, group.writeFence]
                        + binding.tail,
                    template: common,
                    grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])[0]
        }
    }

    // MARK: - Gather

    /// The copy of every output column the pass owns; `zeroElse` also writes
    /// zero wherever it owns none (the slots of other passes and the tail).
    private static func gatherSource(bindings: Int, zeroElse: Bool) -> String {
        let copies = (0 ..< bindings).map { index in
            let branch = index == 0 ? "if" : "else if"
            return """
                        \(branch) (page > bounds[\(2 * index)] && page < bounds[\(2 * index + 1)]) {
                            const int local = page - bounds[\(2 * index)];
                            const size_t source = (((size_t)local * H + h) * S + slot) * D + d;
                            k = segment\(index)[source];
                            v = segment\(index)[size_t(value_offsets[\(index)]) + source];
                            owned = true;
                        }
                """
        }.joined(separator: "\n")
        return """
            const int d = int(thread_position_in_grid.x);
            const int h = int(thread_position_in_grid.y);
            const int c = int(thread_position_in_grid.z);
            const int count = range[0];
            const int C = range[1];
            const size_t target = ((size_t)h * C + c) * D + d;
            T k = T(0), v = T(0);
            bool owned = false;
            if (c < count) {
                const int position = slots[c];
                const int page = position / S;
                const int slot = position - page * S;
            \(copies)
            }
            if (\(zeroElse ? "true" : "owned")) {
                output[target] = k;
                output[(size_t)H * C * D + target] = v;
            }
            if (h == 0 && d == 0 && c == 0) fence[0] = previous[0] + 1;
            """
    }

    /// `first`: makes the output and writes every column; otherwise writes its
    /// own slots into `output` in place.
    private static func gatherKernel(bindings: Int, first: Bool) -> MLXFast.MLXFastKernel {
        let key = "\(first ? "gather_first" : "gather_rest")\(bindings)"
        return kernelLock.withLock {
            if let cached = kernels[key] { return cached }
            let segments = (0 ..< bindings).map { "segment\($0)" }
            let inputs = segments + ["slots", "range"]
            let kernel =
                first
                ? MLXFast.metalKernel(
                    name: "cbv2_bound_rows_gather_first\(bindings)",
                    inputNames: inputs + ["previous", "bounds", "value_offsets"],
                    outputNames: ["output", "fence"],
                    source: gatherSource(bindings: bindings, zeroElse: true),
                    ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name: "cbv2_bound_rows_gather_rest\(bindings)",
                    inputNames: inputs + ["output", "previous", "bounds", "value_offsets"],
                    outputNames: ["fence"],
                    source: gatherSource(bindings: bindings, zeroElse: false),
                    ensureRowContiguous: true, mutableInputs: ["output"])
            kernels[key] = kernel
            return kernel
        }
    }

    /// `PagedSegmentTransfers`' completion witness, the same kernel (name and
    /// source): one real GPU consumer of the last pass's fence.
    private static let completionKernel = MLXFast.metalKernel(
        name: "cbv2_segment_transfer_complete", inputNames: ["previous"],
        outputNames: ["witness"], source: "witness[0] = previous[0] + 1;",
        ensureRowContiguous: true)

    /// `PagedSegmentTransfers.gatherCombined(group:slots:capacity:)` for an
    /// accepted group and at least one slot: `[2, 1, H, max(slots, capacity), D]`,
    /// the slots' rows in its first `slots.count` columns and zeros after them.
    /// Publishes the witness as the group's write fence; the output depends on it.
    static func gather(group: PagedKVGroup, slots: [Int32], capacity: Int?) -> MLXArray {
        precondition(accepts(group: group), "bound rows gather needs a segmented native group")
        let h = group.key.kvHeads
        let d = group.key.headDim
        let count = slots.count
        precondition(count > 0)
        let columns = max(count, capacity ?? count)
        let batches = PagedSelectedGather.bindingBatches(
            segmentIDs: segmentIDs(group: group, slots: slots))
        let rows = [MLXArray(slots), MLXArray([Int32(count), Int32(columns)])]
        let common: [(String, any KernelTemplateArg)] = [
            ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize),
        ]
        var fence = group.writeFence
        var output: MLXArray?
        for pass in batches {
            let binding = bindings(group: group, pass: pass)
            if let current = output {
                fence =
                    gatherKernel(bindings: binding.count, first: false)(
                        binding.storage + rows + [current, fence] + binding.tail,
                        template: common,
                        grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                        outputShapes: [[1]], outputDTypes: [.int32])[0]
            } else {
                let results = gatherKernel(bindings: binding.count, first: true)(
                    binding.storage + rows + [fence] + binding.tail, template: common,
                    grid: (d, h, columns), threadGroup: (min(256, d), 1, 1),
                    outputShapes: [[2, 1, h, columns, d], [1]],
                    outputDTypes: [group.dtype, .int32])
                output = results[0]
                fence = results[1]
            }
        }
        fence =
            completionKernel(
                [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32])[0]
        group.writeFence = fence
        return depends(input: output!, dependencies: [fence])
    }
}
