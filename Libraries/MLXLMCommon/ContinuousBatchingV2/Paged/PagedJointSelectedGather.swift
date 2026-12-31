// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX

/// The K/V writes and selected-block gathers of one sparse attention layer for
/// one to four requests, in one launch each.
///
/// Request by request, a layer writes a window's keys and values, gathers its
/// selected rows and publishes a completion witness, and every launch waits for
/// the one before on the group's write fence: nine launches in a row for three
/// requests, though no request touches another's slots. Here every request's
/// slots are reserved first, in the same order and with the same checks; one
/// launch (`PagedBoundRowsTransfer.write`) writes them all, one gathers every
/// window's rows, and one witness orders later writes behind both.
///
/// The gather copies a selected block's four tokens for both K/V heads in one
/// threadgroup, as `PagedSelectedBlockGather.blockCopies` does, with a page
/// table and window of its own per request. Copies only: every slot of the
/// result holds the bytes, or the zeros, that the per-request gathers leave
/// there (`check` compares them at load).
///
/// Off unless `DARKBLOOM_QWEN4_JOINT_KV=1`.
package enum PagedJointSelectedGather {
    package static let requested =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_JOINT_KV"] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal package static var override: Bool?
    /// Tests only: the request whose reservation is refused.
    @TaskLocal static var refusedRequest: Int?

    static let maximumRequests = 4
    static let slotsPerQuery = PagedSelectedBlockGather.slotsPerQuery
    /// Selected blocks and the incomplete tail of a query.
    static let blocksPerQuery = PagedSelectedBlockGather.blockBudget + 1
    /// From here on every query has a full budget of completed blocks.
    static let minimumOffset = 2_048

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdict: Bool?

    /// Requested and equal to the per-request kernels on this GPU.
    static var active: Bool {
        guard override ?? requested else { return false }
        if let known = lock.withLock({ verdict }) { return known }
        return false
    }

    static func resetForTesting() { lock.withLock { verdict = nil } }

    nonisolated(unsafe) private static var gathered = 0
    /// Gathers of two or more requests in one launch (graph-path evidence).
    package static var jointCalls: Int { lock.withLock { gathered } }

    /// The geometry the block copies are written for.
    static func accepts(group: PagedKVGroup) -> Bool {
        PagedBoundRowsTransfer.accepts(group: group) && group.key.kvHeads == 2
            && group.key.headDim == 256 && group.pageSize == 16 && group.dtype == .bfloat16
    }

    // MARK: Kernels

    /// Requests, width and layout are read at run time (`header`), so the
    /// segment binding class is the only thing that compiles a kernel, and
    /// `check` compiles every class at load.
    private static func source(bindings: Int) -> String {
        let copies = (0 ..< bindings).map { "        case \($0): src = segment\($0); break;" }
            .joined(separator: "\n")
        return """
            const int tid = int(thread_position_in_threadgroup.x);
            const int z = int(thread_position_in_grid.z);
            const int W = windows[12], Q = windows[13];
            const bool headsFirst = windows[14] != 0;
            const int all = z / 513, b = z % 513;
            const int request = all / W, q = all % W;
            const int keyTokens = windows[3 * request + 1], length = windows[3 * request + 2];
            const int h = tid / 128, j = (tid / 32) % 4, lane = tid % 32;
            const int last = windows[3 * request] + q;
            const int id = b == 512 ? (last + 1) / 4 : selected[all * 512 + b];
            const int base = (id >= 0 && id <= last / 4) ? id * 4 : -1;
            alignas(16) threadgroup int seg;
            alignas(16) threadgroup int pageBase;
            if (tid == 0) {
                seg = -1;
                pageBase = 0;
                if (base >= 0 && base < length && base < keyTokens) {
                    int page = -1;
                    switch (request) {
                        case 0: page = table0[base / S]; break;
                        case 1: page = table1[base / S]; break;
                        case 2: page = table2[base / S]; break;
                        case 3: page = table3[base / S]; break;
                        default: break;
                    }
                    for (int i = 0; i < \(bindings); ++i) {
                        const int lo = bounds[2 * i], hi = bounds[2 * i + 1];
                        if (page > lo && page < hi) {
                            seg = i;
                            pageBase = (page - lo) * H * S + base % S;
                            break;
                        }
                    }
                }
                if (z == 0) fence[0] = previous[0] + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!(b == 512 && j == 3)) {
                const bool hit = seg >= 0 && base + j <= last
                    && base + j < length && base + j < keyTokens;
                const device T* src = segment0;
                switch (seg) {
                \(copies)
                    default: break;
                }
                const size_t slot = 4 * b + j;
                const size_t dst = (headsFirst
                    ? (size_t(h) * W + q) * 2051 + slot
                    : size_t(all * H + h) * 2051 + slot) * D;
                const size_t strideV = size_t(Q) * H * 2051 * D;
                const size_t origin = (size_t(pageBase) + h * S + j) * D;
                for (int i = lane; i < 64; i += 32) {
                    vec<T, 4> k = vec<T, 4>(T(0)), v = vec<T, 4>(T(0));
                    if (hit) {
                        k = reinterpret_cast<const device vec<T, 4>*>(src + origin)[i];
                        v = reinterpret_cast<const device vec<T, 4>*>(
                            src + size_t(value_offsets[seg]) + origin)[i];
                    }
                    reinterpret_cast<device vec<T, 4>*>(output + dst)[i] = k;
                    reinterpret_cast<device vec<T, 4>*>(output + strideV + dst)[i] = v;
                }
            }
            \(KernelScratch.clear("seg pageBase"))
            """
    }

    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]

    private static func kernel(bindings: Int) -> MLXFast.MLXFastKernel {
        lock.withLock {
            if let cached = kernels[bindings] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "cbv2_joint_selected_block_gather_\(bindings)",
                inputNames: (0 ..< bindings).map { "segment\($0)" }
                    + (0 ..< maximumRequests).map { "table\($0)" }
                    + ["selected", "windows", "previous", "bounds", "value_offsets"],
                outputNames: ["output", "fence"],
                source: source(bindings: bindings), ensureRowContiguous: true)
            kernels[bindings] = kernel
            return kernel
        }
    }

    private static let complete = MLXFast.metalKernel(
        name: "cbv2_joint_selected_block_gather_complete", inputNames: ["previous"],
        outputNames: ["witness"], source: "witness[0] = previous[0] + 1;",
        ensureRowContiguous: true)

    /// `[2, Q, H, 2051, D]` (or `[2, 1, H, W * 2051, D]`, one request's window)
    /// and its fence. `windows`: each request's first position, end and length.
    private static func launch(
        storage: [MLXArray], bounds: MLXArray, valueOffsets: MLXArray, tables: [MLXArray],
        selected: MLXArray, windows: [Int32], width: Int, headsFirst: Bool, previous: MLXArray,
        dtype: DType, stream: StreamOrDevice = .default
    ) -> [MLXArray] {
        let queries = tables.count * width
        let unused = maximumRequests - tables.count
        let header = MLXArray(
            windows + repeatElement(0, count: 3 * unused)
                + [Int32(width), Int32(queries), headsFirst ? 1 : 0])
        return kernel(bindings: storage.count)(
            storage + tables + repeatElement(tables[0], count: unused)
                + [selected, header, previous, bounds, valueOffsets],
            template: [("T", dtype), ("H", 2), ("D", 256), ("S", 16)],
            grid: (256, 1, queries * blocksPerQuery), threadGroup: (256, 1, 1),
            outputShapes: [
                headsFirst
                    ? [2, 1, 2, queries * slotsPerQuery, 256]
                    : [2, queries, 2, slotsPerQuery, 256],
                [1],
            ],
            outputDTypes: [dtype, .int32], stream: stream)
    }

    // MARK: Gather

    struct Request {
        let plan: PagedSelectedGather.Plan
        let offset: Int
        let keyTokens: Int
        let length: Int
    }

    /// The selected rows of every request's `width` queries (`selected`
    /// `[1, requests * width, 512]`), or nil, with nothing changed, where they
    /// lie in more segments than one launch binds.
    static func gather(
        group: PagedKVGroup, requests: [Request], selected: MLXArray, width: Int,
        headsFirst: Bool = false
    ) -> MLXArray? {
        let ids = Array(Set(requests.flatMap(\.plan.segmentIDs))).sorted()
        guard accepts(group: group), (1 ... maximumRequests).contains(requests.count),
            !headsFirst || requests.count == 1, (1 ... 6).contains(width),
            ids.count <= PagedSelectedGather.maximumBindings, !ids.isEmpty,
            selected.shape == [1, requests.count * width, PagedSelectedBlockGather.blockBudget],
            selected.dtype == .int32,
            requests.allSatisfy({
                $0.offset >= minimumOffset && $0.keyTokens >= $0.offset + width && $0.length > 0
                    && $0.plan.pageCount * group.pageSize >= $0.length
            })
        else { return nil }
        let count = PagedSegmentDispatchPlan.bindingClasses.first { $0 >= ids.count }!
        let segments = ids.map { index -> PagedKVSegment in
            guard let segment = group.segments[index] else {
                preconditionFailure("joint selected gather names an uncommitted segment")
            }
            return segment
        }
        var storage = segments.map(\.storage)
        storage.append(contentsOf: repeatElement(storage[0], count: count - storage.count))
        let metadata = PagedSegmentBindingCache.metadata(bindingCount: count, segments: segments)
        let results = launch(
            storage: storage, bounds: metadata.bounds, valueOffsets: metadata.valueOffsets,
            tables: requests.map(\.plan.table), selected: selected,
            windows: requests.flatMap {
                [Int32($0.offset), Int32($0.keyTokens), Int32($0.length)]
            },
            width: width, headsFirst: headsFirst, previous: group.writeFence, dtype: group.dtype)
        let fence = complete(
            [results[1]], grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[1]], outputDTypes: [.int32])[0]
        group.writeFence = fence
        if requests.count > 1 { lock.withLock { gathered += 1 } }
        CBv2WayCounts.took(.jointCopy, requests.count)
        PagedSelectedGatherInvocation.record(
            pages: requests.reduce(0) { $0 + $1.plan.pageCount }, segments: ids.count, passes: 1,
            selectedRows: requests.count * width * slotsPerQuery)
        return depends(input: results[0], dependencies: [fence])
    }

    // MARK: Load check

    /// Compares the joint gather with the rows' own definition, slot by slot,
    /// for one to four requests of one to three queries: pages spread over one
    /// to 17 segments, a tail of every length, blocks a query may not see and
    /// both layouts. Once a process; serving never checks on first use.
    @discardableResult
    package static func check() -> Bool {
        if let known = lock.withLock({ verdict }) { return known }
        guard Device.defaultDevice().deviceType == .gpu else { return false }
        let passed =
            (try? withError { fault -> Bool in
                for (requests, width, bindings) in [
                    (1, 1, 1), (3, 2, 1), (1, 3, 4), (2, 2, 4), (3, 1, 4), (4, 1, 4), (3, 2, 8),
                    (1, 1, 17), (3, 3, 17),
                ] {
                    for headsFirst in requests == 1 ? [false, true] : [false] {
                        guard
                            try probe(
                                requests: requests, width: width, bindings: bindings,
                                headsFirst: headsFirst, fault: fault)
                        else { return false }
                    }
                }
                return true
            }) ?? false
        lock.withLock { verdict = passed }
        return passed
    }

    private static func probe(
        requests: Int, width: Int, bindings: Int, headsFirst: Bool, fault: ErrorBox
    ) throws -> Bool {
        // A segment's first page is reserved, so page `lower + 1` is its first.
        let pagesPerSegment = 5
        let half = (pagesPerSegment + 1) * 2 * 16 * 256
        let pages = (0 ..< bindings).map { i in
            MLXRandom.normal([2 * half], key: MLXRandom.key(UInt64(8_110 + i))).asType(.bfloat16)
        }
        let bounds = MLXArray(
            (0 ..< bindings).flatMap {
                [Int32($0 * pagesPerSegment - 1), Int32(($0 + 1) * pagesPerSegment)]
            })
        let values = MLXArray(Array(repeating: Int64(half), count: bindings))
        let total = Int32(bindings * pagesPerSegment)
        var tables: [[Int32]] = []
        var windows: [Int32] = []
        var blocks: [Int32] = []
        for r in 0 ..< requests {
            let offset = 2_048 + 517 * r + r
            tables.append((0 ..< 400).map { (Int32($0) * 7 + Int32(3 * r)) % total })
            windows += [Int32(offset), Int32(offset + width), Int32(offset + width)]
            for q in 0 ..< width {  // the last ones are not complete yet for this query
                let complete = (offset + q + 1) / 4
                blocks += (0 ..< 512).map { Int32($0 + complete - 510 + (r + q) % 2) }
            }
        }
        let got = launch(
            storage: pages, bounds: bounds, valueOffsets: values,
            tables: tables.map { MLXArray($0) },
            selected: MLXArray(blocks, [1, requests * width, 512]), windows: windows, width: width,
            headsFirst: headsFirst, previous: MLXArray([Int32(0)]), dtype: .bfloat16)
        eval(got)
        try fault.check()  // a kernel that failed has no bytes to read
        let raw = pages.map { $0.view(dtype: .uint16).asArray(UInt16.self) }
        let out = got[0].view(dtype: .uint16).asArray(UInt16.self)
        let queries = requests * width
        let plane = queries * 2 * slotsPerQuery * 256
        for r in 0 ..< requests {
            for q in 0 ..< width {
                let last = Int(windows[3 * r]) + q
                let end = Int(windows[3 * r + 1])
                let all = r * width + q
                let complete = (last + 1) / 4
                for slot in 0 ..< slotsPerQuery {
                    let token =
                        slot < 2_048
                        ? Int(blocks[all * 512 + slot / 4]) * 4 + slot % 4
                        : complete * 4 + slot - 2_048
                    let visible = token >= 0 && token <= last && token < end
                    for h in 0 ..< 2 {
                        let at =
                            (headsFirst
                                ? (h * width + q) * slotsPerQuery + slot
                                : (all * 2 + h) * slotsPerQuery + slot) * 256
                        let page = visible ? Int(tables[r][token / 16]) : 0
                        let from = (((page % pagesPerSegment + 1) * 2 + h) * 16 + token % 16) * 256
                        let memory = raw[page / pagesPerSegment]
                        for d in stride(from: slot % 3, to: 256, by: 85) {
                            guard out[at + d] == (visible ? memory[from + d] : 0),
                                out[plane + at + d] == (visible ? memory[half + from + d] : 0)
                            else { return false }
                        }
                    }
                }
            }
        }
        return got[1].item(Int32.self) == 1
    }
}
