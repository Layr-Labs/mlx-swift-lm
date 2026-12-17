import Foundation
import MLX

/// A row's attended range `[start, start + count)` gathered for Qwen4 A3B
/// dense decode reads (`PagedLayerCache.qwen4AttendDense`,
/// `DARKBLOOM_QWEN4_DENSE_DECODE_READ`): the rows
/// `PagedSegmentTransfers.gatherCombined` copies, from the same segment
/// storage, with the same completion witness and the same fence publication,
/// but with no zero-filled destination. The first segment pass writes every
/// column (its own rows, zero for any other); later passes write only their
/// own rows. Every column of the range belongs to exactly one segment, so
/// every column ends with the row the combined gather copies. K and V are
/// views of the one output (an integer subscript would copy each half).
///
/// The range's start and count reach the kernels at run time; the templates
/// are the group's own dtype and geometry (fixed per model).
enum PagedCoveringRangeGather {
    /// Whether a group can be read this way (unquantized, segmented, symmetric).
    static func accepts(group: PagedKVGroup) -> Bool {
        group.key.quantization == nil && group.segmentLayout != nil && !group.key.isAsymmetric
    }

    /// The copy of every output row the pass owns; `zeroElse` also writes a
    /// zero row wherever it owns none.
    private static func source(bindings: Int, zeroElse: Bool) -> String {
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
            const int R = range[1];
            const int token = range[0] + r;
            const size_t target = ((size_t)h * R + r) * D + d;
            T k = T(0), v = T(0);
            bool owned = false;
            if (token >= 0 && token < range[2]) {
                const int page = table[token / S];
            \(copies)
            }
            if (\(zeroElse ? "true" : "owned")) {
                output[target] = k;
                output[(size_t)H * R * D + target] = v;
            }
            if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
            """
    }

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    /// `first`: makes the output and writes every column; otherwise writes
    /// its own rows into `output` in place.
    private static func kernel(bindings: Int, first: Bool) -> MLXFast.MLXFastKernel {
        let key = "\(first ? "first" : "rest")\(bindings)"
        return kernelLock.withLock {
            if let cached = kernels[key] { return cached }
            let segments = (0 ..< bindings).map { "segment\($0)" }
            let inputs = segments + ["table", "range"]
            let kernel =
                first
                ? MLXFast.metalKernel(
                    name: "cbv2_covering_range_gather_first\(bindings)",
                    inputNames: inputs + ["previous", "bounds", "value_offsets"],
                    outputNames: ["output", "fence"],
                    source: source(bindings: bindings, zeroElse: true),
                    ensureRowContiguous: true)
                : MLXFast.metalKernel(
                    name: "cbv2_covering_range_gather_rest\(bindings)",
                    inputNames: inputs + ["output", "previous", "bounds", "value_offsets"],
                    outputNames: ["fence"],
                    source: source(bindings: bindings, zeroElse: false),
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

    /// K and V `[1, H, count, D]` (views of one `[2, 1, H, count, D]` output)
    /// of the row whose page table `plan` describes, `length` its logical
    /// length; the group must be `accepts`ed and `count > 0`. Publishes the
    /// witness as the group's write fence, as `gatherCombined` does.
    static func gather(
        group: PagedKVGroup, plan: PagedSelectedGather.Plan, start: Int, count: Int, length: Int
    ) -> (keys: MLXArray, values: MLXArray) {
        precondition(accepts(group: group), "covering range gather needs a segmented native group")
        precondition(count > 0 && start >= 0 && start + count <= length)
        precondition(plan.table.size * group.pageSize >= length)
        let h = group.key.kvHeads
        let d = group.key.headDim
        let batches = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs)
        precondition(!batches.isEmpty, "covering range gather needs at least one segment")
        let rows = [plan.table, MLXArray([Int32(start), Int32(count), Int32(length)])]
        let common: [(String, any KernelTemplateArg)] = [
            ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize),
        ]
        var fence = group.writeFence
        var output: MLXArray?
        for pass in batches {
            let bindingCount = PagedSegmentDispatchPlan.bindingClasses.first { $0 >= pass.count }!
            let segments = pass.map { index -> PagedKVSegment in
                guard let segment = group.segments[index] else {
                    preconditionFailure("covering range gather names an uncommitted segment")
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
            if let current = output {
                fence =
                    kernel(bindings: bindingCount, first: false)(
                        storage + rows + [current, fence] + tail, template: common,
                        grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                        outputShapes: [[1]], outputDTypes: [.int32])[0]
            } else {
                let results = kernel(bindings: bindingCount, first: true)(
                    storage + rows + [fence] + tail, template: common,
                    grid: (d, h, count), threadGroup: (min(256, d), 1, 1),
                    outputShapes: [[2, 1, h, count, d], [1]], outputDTypes: [group.dtype, .int32])
                output = results[0]
                fence = results[1]
            }
        }
        fence =
            completionKernel(
                [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32])[0]
        group.writeFence = fence
        let ordered = depends(input: output!, dependencies: [fence])
        return (ordered[0 ..< 1].squeezed(axis: 0), ordered[1 ..< 2].squeezed(axis: 0))
    }
}
