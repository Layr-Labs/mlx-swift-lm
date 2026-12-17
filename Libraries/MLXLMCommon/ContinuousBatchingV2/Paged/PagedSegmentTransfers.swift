import Foundation
import MLX
import MLXFast

/// Bounded page transfers. A dispatch binds one segment and the request's input
/// or final output, never a concatenation of the pool's native backing.
enum PagedSegmentTransfers {
    private static let writeBody = """
        const int h = int(thread_position_in_grid.y);
        const int d = int(thread_position_in_grid.x);
        const int r = int(thread_position_in_grid.z);
        const int token = records[r * 3];
        const int page = records[r * 3 + 1];
        const int slot = records[r * 3 + 2];
        const int n = keys_shape[1];
        if (page > 0) {
            const size_t source = ((size_t)h * n + token) * D + d;
            const size_t target = (((size_t)page * H + h) * S + slot) * D + d;
            device T* destination = storage;
            destination[target] = keys[source];
            destination[VBASE + target] = values[source];
        }
        if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    private static let readBody = """
        const int h = int(thread_position_in_grid.y);
        const int d = int(thread_position_in_grid.x);
        const int r = int(thread_position_in_grid.z);
        const int token = records[r * 3];
        const int page = records[r * 3 + 1];
        const int slot = records[r * 3 + 2];
        const int count = output_shape[3];
        const size_t source = (((size_t)page * H + h) * S + slot) * D + d;
        const size_t target = ((size_t)h * count + token) * D + d;
        device T* destination = output;
        destination[target] = storage[source];
        destination[(size_t)H * count * D + target] = storage[VBASE + source];
        if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    /// Depends is a buffer alias, not an encoded Metal dependency. A later
    /// Slice may copy that alias, so force one real GPU consumer of the final
    /// transfer fence first. Its read-after-write barrier covers the hidden
    /// in-place destination writes; only four bytes of new output are needed.
    private static let completionKernel = MLXFast.metalKernel(
        name: "cbv2_segment_transfer_complete", inputNames: ["previous"],
        outputNames: ["witness"], source: "witness[0] = previous[0] + 1;",
        ensureRowContiguous: true)

    private struct WriteLaunchKey: Hashable {
        let dtype: DType
        let kvHeads: Int
        let headDim: Int
        let pageSize: Int
        let valueOffset: Int
        let count: Int
    }

    /// Upper bound on prepared Metal launch cache entries so long-lived server
    /// processes with varying segment offsets/batch counts cannot grow unboundedly.
    private static let maxCachedLaunches = 256

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var writeLaunches:
        [WriteLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func kernel(
        reading: Bool, dtype: DType,
        quantization: PagedKVQuantizationConfig? = nil
    ) -> MLXFast.MLXFastKernel {
        let key =
            "cbv2_segment_\(reading ? "read" : "write")_\(dtype)"
            + (quantization.map {
                "_k\($0.keyBits)v\($0.valueBits)g\($0.groupSize)r\($0.rotationBlockSize)"
            } ?? "")
        return lock.withLock {
            if let existing = kernels[key] { return existing }
            let made = MLXFast.metalKernel(
                name: key,
                inputNames: (reading
                    ? ["storage", "records", "output", "previous"]
                    : ["keys", "values", "storage", "records", "previous"])
                    + (quantization == nil ? [] : ["value_base"]),
                outputNames: ["fence"],
                source: quantization == nil
                    ? (reading ? readBody : writeBody)
                    : (reading
                        ? PagedQuantizedTransfers.readBody : PagedQuantizedTransfers.writeBody),
                header: quantization == nil ? "" : PagedQuantizedMetal.header,
                ensureRowContiguous: quantization == nil,
                mutableInputs: [reading ? "output" : "storage"])
            kernels[key] = made
            return made
        }
    }

    static func records(_ triples: [Int32]) -> MLXArray {
        precondition(triples.count % 3 == 0)
        return MLXArray(triples + Array(repeating: 0, count: max(0, 24 - triples.count)))
    }

    /// Runtime byte metadata follows the transfer fence's input ownership.
    /// Allocation length must never become a packed shader specialization.
    static func quantizedValueBase(_ segment: PagedKVSegment) -> MLXArray {
        precondition(segment.valueOffset >= 0 && segment.valueOffset <= segment.storage.nbytes)
        return MLXArray([Int64(segment.valueOffset)])
    }

    /// Each record is (input/output token index, local page, slot).
    /// Pages are resolved once per page, not once per token, and records are
    /// appended in place: a whole-history gather at a 30K context used to
    /// allocate a temporary array per token, on every layer of every prompt
    /// chunk. Same records, same order (ascending tokens within a segment).
    static func buckets(group: PagedKVGroup, slots: [Int32]) -> [(PagedKVSegment, [Int32])] {
        let layout = group.segmentLayout!
        let pageSize = Int32(group.pageSize)
        var records: [Int: [Int32]] = [:]
        var run: [Int32] = []
        run.reserveCapacity(slots.count * 3)
        var index = -1
        var local: Int32 = 0
        var lastPage: Int32 = -1
        func flush() {
            guard index >= 0, !run.isEmpty else { return }
            records[index, default: []].append(contentsOf: run)
            run.removeAll(keepingCapacity: true)
        }
        for (token, position) in slots.enumerated() {
            precondition(position >= 0)
            let page = position / pageSize
            if page != lastPage {
                precondition(group.isAllocatable(page))
                let next = layout.segmentIndex(page: page)
                if next != index {
                    flush()
                    index = next
                }
                local = Int32(layout.localPage(page))
                lastPage = page
            }
            run.append(Int32(token))
            run.append(local)
            run.append(position % pageSize)
        }
        flush()
        return records.keys.sorted().map { index in
            guard let segment = group.segments[index] else {
                preconditionFailure("transfer names an uncommitted segment")
            }
            return (segment, records[index]!)
        }
    }

    private static func quantizationTemplate(_ group: PagedKVGroup) -> [(
        String, any KernelTemplateArg
    )] {
        guard let q = group.key.quantization else { return [] }
        return [
            ("G", q.groupSize), ("KB", q.keyBits), ("VB", q.valueBits),
            ("R", q.resolvedRotationBlockSize(headDim: group.key.headDim)),
        ]
    }

    static func write(group: PagedKVGroup, slots: [Int32], keys: MLXArray, values: MLXArray) {
        guard group.writeValidation.validate(keys: keys, values: values, expected: group.dtype)
        else { return }
        guard
            group.writeValidation.validateShape(
                keys: keys, values: values, group: group.key,
                rank: 3, batch: nil, tokens: slots.count)
        else { return }
        if group.key.isAsymmetric {
            PagedAsymmetricTransfers.writeSegmented(
                group: group, slots: slots, keys: keys, values: values)
            return
        }
        precondition(keys.shape == [group.key.kvHeads, slots.count, group.key.headDim])
        precondition(values.shape == keys.shape)
        let k = keys
        let v = values
        for (segment, triples) in buckets(group: group, slots: slots) {
            if group.key.quantization == nil {
                let count = triples.count / 3
                let launchKey = WriteLaunchKey(
                    dtype: group.dtype, kvHeads: group.key.kvHeads, headDim: group.key.headDim,
                    pageSize: group.pageSize, valueOffset: segment.valueOffset, count: count)
                let launch: MLXFast.MLXFastKernel.Launch
                if let hit = lock.withLock({ writeLaunches[launchKey] }) {
                    launch = hit
                } else {
                    let kobj = kernel(reading: false, dtype: group.dtype, quantization: nil)
                    let made = kobj.prepare(
                        template: [
                            ("T", group.dtype), ("H", group.key.kvHeads),
                            ("D", group.key.headDim), ("S", group.pageSize),
                            ("VBASE", segment.valueOffset),
                        ],
                        grid: (group.key.headDim, group.key.kvHeads, count),
                        threadGroup: (min(256, group.key.headDim), 1, 1),
                        outputShapes: [[1]], outputDTypes: [.int32])
                    lock.withLock {
                        if writeLaunches.count >= maxCachedLaunches {
                            writeLaunches.removeAll(keepingCapacity: true)
                        }
                        writeLaunches[launchKey] = made
                    }
                    launch = made
                }
                group.writeFence =
                    launch([
                        k, v, segment.storage, records(triples), group.writeFence,
                    ])[0]
            } else {
                let offset = [quantizedValueBase(segment)]
                group.writeFence =
                    kernel(
                        reading: false, dtype: group.dtype, quantization: group.key.quantization)(
                        [k, v, segment.storage, records(triples), group.writeFence] + offset,
                        template: [
                            ("T", group.dtype), ("H", group.key.kvHeads),
                            ("D", group.key.headDim), ("S", group.pageSize),
                        ] + quantizationTemplate(group),
                        grid: (group.key.headDim, group.key.kvHeads, triples.count / 3),
                        threadGroup: (group.key.headDim, 1, 1),
                        outputShapes: [[1]], outputDTypes: [.int32])[0]
            }
        }
    }

    private static let copySameSegmentBody = """
        const int h = int(thread_position_in_grid.y);
        const int d = int(thread_position_in_grid.x);
        const int r = int(thread_position_in_grid.z);
        const int sp = records[r * 4];
        const int ss = records[r * 4 + 1];
        const int dp = records[r * 4 + 2];
        const int ds = records[r * 4 + 3];
        if (sp > 0 && dp > 0) {
            const size_t src = (((size_t)sp * H + h) * S + ss) * D + d;
            const size_t dst = (((size_t)dp * H + h) * S + ds) * D + d;
            const size_t vbase = size_t(vbase_arr[0]);
            device T* buf = storage;
            buf[dst] = buf[src];
            buf[vbase + dst] = buf[vbase + src];
        }
        if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    private static let copyCrossSegmentBody = """
        const int h = int(thread_position_in_grid.y);
        const int d = int(thread_position_in_grid.x);
        const int r = int(thread_position_in_grid.z);
        const int sp = records[r * 4];
        const int ss = records[r * 4 + 1];
        const int dp = records[r * 4 + 2];
        const int ds = records[r * 4 + 3];
        if (sp > 0 && dp > 0) {
            const size_t src = (((size_t)sp * H + h) * S + ss) * D + d;
            const size_t dst = (((size_t)dp * H + h) * S + ds) * D + d;
            const size_t svbase = size_t(vbase_arr[0]);
            const size_t dvbase = size_t(vbase_arr[1]);
            device T* out = dst_storage;
            out[dst] = src_storage[src];
            out[dvbase + dst] = src_storage[svbase + src];
        }
        if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    private struct CopyLaunchKey: Hashable {
        let cross: Bool
        let dtype: DType
        let kvHeads: Int
        let headDim: Int
        let pageSize: Int
        let count: Int
    }

    nonisolated(unsafe) private static var copyLaunches:
        [CopyLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var copyVBaseCache: [[Int]: MLXArray] = [:]

    private static func cachedCopyVBase(_ offsets: [Int]) -> MLXArray {
        lock.withLock {
            if let hit = copyVBaseCache[offsets] { return hit }
            let arr = MLXArray(offsets.map { Int64($0) })
            eval(arr)
            copyVBaseCache[offsets] = arr
            return arr
        }
    }

    private static func copyKernel(cross: Bool, dtype: DType) -> MLXFast.MLXFastKernel {
        let key = "cbv2_segment_copy_\(cross ? "cross" : "same")_\(dtype)"
        return lock.withLock {
            if let existing = kernels[key] { return existing }
            let made = MLXFast.metalKernel(
                name: key,
                inputNames: cross
                    ? ["src_storage", "dst_storage", "records", "vbase_arr", "previous"]
                    : ["storage", "records", "vbase_arr", "previous"],
                outputNames: ["fence"],
                source: cross ? copyCrossSegmentBody : copySameSegmentBody,
                ensureRowContiguous: true,
                mutableInputs: [cross ? "dst_storage" : "storage"])
            kernels[key] = made
            return made
        }
    }

    /// Pre-compiles same-segment and cross-segment branch-hit KV copy kernels
    /// on zero-page no-op records so the first branch hit pays zero Metal JIT cost.
    public static func warmCopyKernels(
        dtype: DType, kvHeads: Int, headDim: Int, pageSize: Int
    ) -> [MLXArray] {
        let dummyStorage = MLXArray.zeros([2 * kvHeads * pageSize * headDim], dtype: dtype)
        let dummyRec = MLXArray([Int32](repeating: 0, count: 16))
        let dummyFence = MLXArray([Int32(0)])
        let v1 = cachedCopyVBase([kvHeads * pageSize * headDim])
        let v2 = cachedCopyVBase([kvHeads * pageSize * headDim, kvHeads * pageSize * headDim])
        var outs = [MLXArray]()
        for cross in [false, true] {
            let launchKey = CopyLaunchKey(
                cross: cross, dtype: dtype, kvHeads: kvHeads, headDim: headDim,
                pageSize: pageSize, count: 1)
            let launch: MLXFast.MLXFastKernel.Launch
            if let hit = lock.withLock({ copyLaunches[launchKey] }) {
                launch = hit
            } else {
                let kobj = copyKernel(cross: cross, dtype: dtype)
                let made = kobj.prepare(
                    template: [
                        ("T", dtype), ("H", kvHeads), ("D", headDim), ("S", pageSize),
                    ],
                    grid: (headDim, kvHeads, 1),
                    threadGroup: (min(256, headDim), 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])
                lock.withLock {
                    if copyLaunches.count >= maxCachedLaunches {
                        copyLaunches.removeAll(keepingCapacity: true)
                    }
                    copyLaunches[launchKey] = made
                }
                launch = made
            }
            if cross {
                outs += launch([dummyStorage, dummyStorage, dummyRec, v2, dummyFence])
            } else {
                outs += launch([dummyStorage, dummyRec, v1, dummyFence])
            }
        }
        outs += completionKernel(
            [dummyFence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[1]], outputDTypes: [.int32])
        return outs
    }

    /// Batched in-place token K/V copy across layers sharing one unquantized KV group.
    static func copySlotsInPlace(group: PagedKVGroup, pairs: [(Int32, Int32)]) {
        guard !pairs.isEmpty, let layout = group.segmentLayout,
            !group.key.isAsymmetric, group.key.quantization == nil
        else { return }
        let pageSize = Int32(group.pageSize)
        struct SegPair: Hashable {
            let srcSeg: Int
            let dstSeg: Int
        }
        var grouped: [SegPair: [Int32]] = [:]
        for (srcSlot, dstSlot) in pairs {
            let sp = srcSlot / pageSize
            let dp = dstSlot / pageSize
            let sSeg = layout.segmentIndex(page: sp)
            let dSeg = layout.segmentIndex(page: dp)
            let spLocal = Int32(layout.localPage(sp))
            let dpLocal = Int32(layout.localPage(dp))
            grouped[SegPair(srcSeg: sSeg, dstSeg: dSeg), default: []] += [
                spLocal, srcSlot % pageSize, dpLocal, dstSlot % pageSize,
            ]
        }
        for (segPair, quads) in grouped {
            let count = quads.count / 4
            guard count > 0,
                let srcSegment = group.segments[segPair.srcSeg],
                let dstSegment = group.segments[segPair.dstSeg]
            else { continue }
            let cross = segPair.srcSeg != segPair.dstSeg
            let recArr = MLXArray(quads + Array(repeating: 0, count: max(0, 16 - quads.count)))
            let launchKey = CopyLaunchKey(
                cross: cross, dtype: group.dtype, kvHeads: group.key.kvHeads,
                headDim: group.key.headDim, pageSize: group.pageSize, count: count)
            let launch: MLXFast.MLXFastKernel.Launch
            if let hit = lock.withLock({ copyLaunches[launchKey] }) {
                launch = hit
            } else {
                let kobj = copyKernel(cross: cross, dtype: group.dtype)
                let made = kobj.prepare(
                    template: [
                        ("T", group.dtype), ("H", group.key.kvHeads),
                        ("D", group.key.headDim), ("S", group.pageSize),
                    ],
                    grid: (group.key.headDim, group.key.kvHeads, count),
                    threadGroup: (min(256, group.key.headDim), 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])
                lock.withLock {
                    if copyLaunches.count >= maxCachedLaunches {
                        copyLaunches.removeAll(keepingCapacity: true)
                    }
                    copyLaunches[launchKey] = made
                }
                launch = made
            }
            if cross {
                let vbase = cachedCopyVBase([srcSegment.valueOffset, dstSegment.valueOffset])
                group.writeFence =
                    launch([
                        srcSegment.storage, dstSegment.storage, recArr, vbase, group.writeFence,
                    ])[0]
            } else {
                let vbase = cachedCopyVBase([srcSegment.valueOffset])
                group.writeFence =
                    launch([
                        srcSegment.storage, recArr, vbase, group.writeFence,
                    ])[0]
            }
        }
    }

    /// `views` (Qwen4's prompt-chunk gather, `PagedLayerCache.qwen4PrefillGatherViews`):
    /// K and V are views of the one combined gather. The integer subscripts
    /// are `take`s that copy each half while the combined destination is still
    /// live, two ranges' bytes at once. Same values.
    static func gather(
        group: PagedKVGroup, pages: [Int32], firstSlot: Int, count: Int, views: Bool = false
    )
        -> (keys: MLXArray, values: MLXArray)
    {
        if group.key.isAsymmetric {
            return PagedAsymmetricTransfers.gatherSegmented(
                group: group, pages: pages, firstSlot: firstSlot, count: count)
        }
        let ordered = gatherCombined(group: group, pages: pages, firstSlot: firstSlot, count: count)
        if views {
            return (ordered[0 ..< 1].squeezed(axis: 0), ordered[1 ..< 2].squeezed(axis: 0))
        }
        return (ordered[0], ordered[1])
    }

    /// Historical owners retain this single output, avoiding two potentially
    /// materializing Slice views. The caller reserves every output/record/fence
    /// before calling and keeps its charge until the captured owner retires.
    /// `publishReadFence: false` requires the owning engine step to block all
    /// successor writes until the private read has completed or drained.
    static func gatherCombined(
        group: PagedKVGroup, pages: [Int32], firstSlot: Int, count: Int,
        publishReadFence: Bool = true, stream: StreamOrDevice = .default
    ) -> MLXArray {
        precondition(
            !group.key.isAsymmetric, "legacy combined gather cannot represent asymmetric roles")
        let h = group.key.kvHeads
        let d = group.key.headDim
        guard count > 0 else {
            return MLXArray.zeros([2, 1, h, 0, d], dtype: group.dtype, stream: stream)
        }
        precondition(firstSlot >= 0 && firstSlot < group.pageSize)
        precondition(pages.count * group.pageSize >= firstSlot + count)
        let slots = (0 ..< count).map { token -> Int32 in
            let offset = firstSlot + token
            return pages[offset / group.pageSize] * Int32(group.pageSize)
                + Int32(offset % group.pageSize)
        }
        return gatherCombined(
            group: group, slots: slots, publishReadFence: publishReadFence, stream: stream)
    }

    /// `gatherCombined` of arbitrary physical slots `[2, 1, H, slots, D]` in
    /// slot order: several rows' ranges concatenated read in one pass per
    /// segment (Qwen4 exact multirow attention); a row's columns hold the
    /// same values its own gather returns.
    ///
    /// `capacity` (unquantized groups only; `PagedGatherCapacity`): the
    /// output is `[2, 1, H, max(slots, capacity), D]`, the gathered slots in
    /// its first `slots.count` columns (the kernel indexes by the output's
    /// own column count) and zeros after them, which no caller reads. A
    /// stable capacity keeps the allocation's size across decode steps whose
    /// key counts grow, so it is reused from MLX's buffer cache.
    static func gatherCombined(
        group: PagedKVGroup, slots: [Int32], capacity: Int? = nil,
        publishReadFence: Bool = true, stream: StreamOrDevice = .default
    ) -> MLXArray {
        precondition(
            !group.key.isAsymmetric, "legacy combined gather cannot represent asymmetric roles")
        let h = group.key.kvHeads
        let d = group.key.headDim
        let count = slots.count
        guard count > 0 else {
            return MLXArray.zeros([2, 1, h, 0, d], dtype: group.dtype, stream: stream)
        }
        let columns =
            group.key.quantization == nil ? max(count, capacity ?? count) : count
        let output = MLXArray.zeros([2, 1, h, columns, d], dtype: group.dtype, stream: stream)
        var fence = group.writeFence
        for (segment, triples) in buckets(group: group, slots: slots) {
            let offset = group.key.quantization == nil ? [] : [quantizedValueBase(segment)]
            fence =
                kernel(reading: true, dtype: group.dtype, quantization: group.key.quantization)(
                    [segment.storage, records(triples), output, fence] + offset,
                    template: [
                        ("T", group.dtype), ("H", h), ("D", d),
                        ("S", group.pageSize),
                    ] + (group.key.quantization == nil ? [("VBASE", segment.valueOffset)] : [])
                        + quantizationTemplate(group),
                    grid: (d, h, triples.count / 3),
                    threadGroup: (group.key.quantization == nil ? min(256, d) : d, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32], stream: stream)[0]
        }
        fence =
            completionKernel(
                [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32], stream: stream)[0]
        // Keep the final destination; no second whole-gather allocation.
        if publishReadFence { group.writeFence = fence }
        // MLX Depends inherits its input primitive stream (ops.cpp); host
        // Int32 record arrays have no primitive or stream to drain. Source
        // storage/fence dependencies cross streams through MLX events.
        return depends(input: output, dependencies: [fence])
    }
}
