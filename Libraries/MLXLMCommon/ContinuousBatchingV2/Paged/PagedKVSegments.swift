import Cmlx
import Foundation
import MLX

/// How a fresh segment demand larger than one full segment is split into a
/// tail segment. `.powerOfTwo` is the parent greedy binary decomposition (one
/// segment per set bit). `.boundedQuantum` pads one tail segment to a multiple
/// of `maximumUsablePages / 64` usable pages, so segment count is the minimum
/// `ceil(needed / maximumUsablePages)` and tail class reuse stays bounded.
public enum PagedKVSegmentTailPolicy: String, Sendable, Equatable {
    case powerOfTwo
    case boundedQuantum = "bounded-quantum-v1"
}

/// Stable address ranges, independent of a pool's current byte grant. Retired
/// ranges are reused by size class; live pages never move when the grant grows.
struct PagedKVSegmentLayout: Sendable {
    static let defaultTargetBytes = 64 << 20

    let pageBytes: Int
    let maximumUsablePages: Int
    let maximumAddressPages: Int
    let segmentTailPolicy: PagedKVSegmentTailPolicy
    /// 0 for `.powerOfTwo`; otherwise the padded tail granularity in usable pages.
    let tailQuantumPages: Int
    private(set) var ranges: [Range<Int>] = []
    private var segmentForPage: [Int32] = []
    /// Opt-in copy-free layout growth: a chunked page-to-segment map replaces
    /// the flat per-page array. false keeps the parent array path unchanged.
    let usesChunkedPageMap: Bool
    private var chunkedPageMap: PagedKVChunkedPageMap?

    init(
        pageBytes: Int, targetBytes: Int, maximumBufferBytes: Int,
        maximumAddressPages: Int = Int(Int32.max),
        chunkedPageMap: Bool = false,
        tailPolicy: PagedKVSegmentTailPolicy = .powerOfTwo
    ) throws {
        guard pageBytes > 0, targetBytes > 0, maximumBufferBytes > 0,
            maximumAddressPages >= 2, maximumAddressPages <= Int(Int32.max)
        else {
            throw CBv2KVError.backendIneligible(reason: "invalid paged segment geometry")
        }
        let physical = min(targetBytes, maximumBufferBytes) / pageBytes
        guard physical >= 2 else {
            throw CBv2KVError.backendIneligible(
                reason: "paged segment must fit a poison page and a usable page")
        }
        self.pageBytes = pageBytes
        self.maximumAddressPages = maximumAddressPages
        self.segmentTailPolicy = tailPolicy
        let usable = Self.sizeClass(atMost: physical - 1)
        self.maximumUsablePages = usable
        self.tailQuantumPages =
            tailPolicy == .boundedQuantum ? max(1, usable / 64) : 0
        self.usesChunkedPageMap = chunkedPageMap
        self.chunkedPageMap = chunkedPageMap ? PagedKVChunkedPageMap() : nil
    }

    /// Eager geometry used by diagnostics. Runtime pools start empty instead.
    init(
        pageCount: Int, pageBytes: Int, targetBytes: Int, maximumBufferBytes: Int,
        chunkedPageMap: Bool = false,
        tailPolicy: PagedKVSegmentTailPolicy = .powerOfTwo
    ) throws {
        try self.init(
            pageBytes: pageBytes, targetBytes: targetBytes,
            maximumBufferBytes: maximumBufferBytes, chunkedPageMap: chunkedPageMap,
            tailPolicy: tailPolicy)
        guard pageCount >= 2 else {
            throw CBv2KVError.backendIneligible(reason: "invalid paged segment page count")
        }
        var remaining = pageCount
        if tailQuantumPages > 0, remaining >= maximumUsablePages + 1 {
            while remaining >= maximumUsablePages + 1 {
                try appendRange(usablePages: maximumUsablePages)
                remaining -= maximumUsablePages + 1
            }
            if remaining >= tailQuantumPages + 1 {
                let padded =
                    min(maximumUsablePages, ((remaining - 1) / tailQuantumPages) * tailQuantumPages)
                if padded > 0 { try appendRange(usablePages: padded) }
            }
            return
        }
        while remaining >= 2 {
            let usable = Self.sizeClass(atMost: min(maximumUsablePages, remaining - 1))
            try appendRange(usablePages: usable)
            remaining -= usable + 1
        }
    }

    var pageCount: Int { chunkedPageMap?.count ?? segmentForPage.count }
    /// Copy accounting for the opt-in chunked page map; nil on the parent map.
    var chunkedPageMapCopiedValues: Int? { chunkedPageMap?.copiedValues }
    var segmentCount: Int { ranges.count }
    var usablePageCount: Int { pageCount - segmentCount }
    var physicalBytes: Int { pageCount * pageBytes }

    /// Padded usable pages of one bounded-quantum tail segment, or nil on
    /// arithmetic overflow. Caller guarantees `remainder > 0`.
    private func paddedTailPages(forRemainder remainder: Int) -> Int? {
        let (rounded, addOverflow) = remainder.addingReportingOverflow(tailQuantumPages - 1)
        guard !addOverflow else { return nil }
        let multiples = rounded / tailQuantumPages
        let (padded, multiplyOverflow) = multiples.multipliedReportingOverflow(
            by: tailQuantumPages)
        guard !multiplyOverflow else { return nil }
        return min(maximumUsablePages, padded)
    }

    /// Exact eager capacity arithmetic without building a grant-sized map.
    func usablePages(fittingPhysicalPages pages: Int) -> Int {
        guard pages >= 2 else { return 0 }
        let whole = pages / (maximumUsablePages + 1)
        var usable = whole * maximumUsablePages
        let remainder = pages % (maximumUsablePages + 1)
        if tailQuantumPages > 0, pages >= maximumUsablePages + 1 {
            if remainder >= tailQuantumPages + 1 {
                let padded = ((remainder - 1) / tailQuantumPages) * tailQuantumPages
                usable += min(maximumUsablePages, padded)
            }
            return usable
        }
        var remaining = remainder
        while remaining >= 2 {
            let count = Self.sizeClass(atMost: remaining - 1)
            usable += count
            remaining -= count + 1
        }
        return usable
    }

    /// Exact bytes for a new batch of size-class segments, without building a
    /// page-address map. Each full class and each binary remainder class owns
    /// one poison page. Under `.boundedQuantum`, a demand beyond one full
    /// segment owns one padded-quantum tail (charged at its padded range).
    func physicalBytes(addingUsablePages usable: Int) -> Int? {
        guard usable >= 0 else { return nil }
        if tailQuantumPages == 0 || usable <= maximumUsablePages {
            let segments =
                usable / maximumUsablePages
                + (usable % maximumUsablePages).nonzeroBitCount
            let (pages, pageOverflow) = usable.addingReportingOverflow(segments)
            let (bytes, byteOverflow) = pages.multipliedReportingOverflow(by: pageBytes)
            guard !pageOverflow, !byteOverflow, pages <= maximumAddressPages else { return nil }
            return bytes
        }
        let whole = usable / maximumUsablePages
        let remainder = usable % maximumUsablePages
        var tailPages = 0
        if remainder > 0 {
            guard let padded = paddedTailPages(forRemainder: remainder) else { return nil }
            tailPages = padded + 1
        }
        let (fullPages, fullOverflow) = whole.multipliedReportingOverflow(
            by: maximumUsablePages + 1)
        let (pages, pageOverflow) = fullPages.addingReportingOverflow(tailPages)
        let (bytes, byteOverflow) = pages.multipliedReportingOverflow(by: pageBytes)
        guard !fullOverflow, !pageOverflow, !byteOverflow, pages <= maximumAddressPages
        else { return nil }
        return bytes
    }

    /// One bound per allocator buffer, including poison and size-class padding.
    /// This prices complete classes arithmetically without a page-address map.
    func allocationBytes(addingUsablePages usable: Int) -> Int? {
        guard usable >= 0, physicalBytes(addingUsablePages: usable) != nil else { return nil }
        do {
            let whole = usable / maximumUsablePages
            var total = 0
            if whole > 0 {
                let bytes = try allocationBytes(usablePages: maximumUsablePages)
                let (product, overflow) = whole.multipliedReportingOverflow(by: bytes)
                guard !overflow else { return nil }
                total = product
            }
            let remainder = usable % maximumUsablePages
            if tailQuantumPages > 0, usable > maximumUsablePages {
                if remainder > 0 {
                    guard let padded = paddedTailPages(forRemainder: remainder),
                        let tail = try? allocationBytes(usablePages: padded)
                    else { return nil }
                    let (next, overflow) = total.addingReportingOverflow(tail)
                    guard !overflow else { return nil }
                    total = next
                }
                return total
            }
            var remaining = remainder
            while remaining > 0 {
                let count = Self.sizeClass(atMost: remaining)
                let (next, overflow) = total.addingReportingOverflow(
                    try allocationBytes(usablePages: count))
                guard !overflow else { return nil }
                total = next
                remaining -= count
            }
            return total
        } catch { return nil }
    }

    func allocationBytes(forSegment index: Int) throws -> Int {
        try allocationBytes(usablePages: ranges[index].count - 1)
    }

    private func allocationBytes(usablePages: Int) throws -> Int {
        let (bytes, overflow) = (usablePages + 1).multipliedReportingOverflow(by: pageBytes)
        guard !overflow else { throw CBv2CompleteCheckpointError.invalidManifest }
        return try Memory.allocationFootprintUpperBound(byteCount: bytes)
    }

    func range(_ index: Int) -> Range<Int> { ranges[index] }
    func segmentIndex(page: Int32) -> Int {
        precondition(page >= 0 && Int(page) < pageCount)
        if let chunkedPageMap { return Int(chunkedPageMap[Int(page)]) }
        return Int(segmentForPage[Int(page)])
    }
    func localPage(_ page: Int32) -> Int {
        Int(page) - ranges[segmentIndex(page: page)].lowerBound
    }
    func isUsable(_ page: Int32) -> Bool {
        page >= 0 && Int(page) < pageCount && localPage(page) != 0
    }

    /// Prepare exact additional usable demand without mutating the live map.
    /// Reusing the same size class bounds historical address growth by peak
    /// concurrent demand per class, rather than the number of requests served.
    func adding(usablePages: Int, excluding committed: Set<Int>) throws
        -> (layout: PagedKVSegmentLayout, segmentIDs: [Int])
    {
        precondition(usablePages >= 0)
        var result = self
        var reusable: [Int: [Int]] = [:]
        for index in ranges.indices.reversed() where !committed.contains(index) {
            reusable[ranges[index].count - 1, default: []].append(index)
        }
        var selected: [Int] = []
        func select(_ usable: Int) throws {
            let index: Int
            if let available = reusable[usable]?.popLast() {
                index = available
            } else {
                index = result.segmentCount
                try result.appendRange(usablePages: usable)
            }
            selected.append(index)
        }
        if tailQuantumPages == 0 || usablePages <= maximumUsablePages {
            var needed = usablePages
            while needed > 0 {
                let usable = Self.sizeClass(atMost: min(maximumUsablePages, needed))
                try select(usable)
                needed -= usable
            }
        } else {
            let whole = usablePages / maximumUsablePages
            let remainder = usablePages % maximumUsablePages
            for _ in 0 ..< whole { try select(maximumUsablePages) }
            if remainder > 0 {
                guard let padded = paddedTailPages(forRemainder: remainder), padded > 0 else {
                    throw CBv2KVError.backendIneligible(reason: "paged tail padding overflow")
                }
                try select(padded)
            }
        }
        return (result, selected)
    }

    private mutating func appendRange(usablePages: Int) throws {
        let (count, overflow) = pageCount.addingReportingOverflow(usablePages + 1)
        let (_, byteOverflow) = count.multipliedReportingOverflow(by: pageBytes)
        guard !overflow, !byteOverflow, count <= maximumAddressPages else {
            throw CBv2KVError.backendIneligible(reason: "paged range exceeds checked page-ID limit")
        }
        let start = pageCount
        let index = Int32(ranges.count)
        if chunkedPageMap != nil {
            chunkedPageMap!.append(contentsOf: index, count: usablePages + 1)
        } else {
            segmentForPage.append(contentsOf: repeatElement(index, count: usablePages + 1))
        }
        ranges.append(start ..< count)
    }

    private static func sizeClass(atMost value: Int) -> Int {
        precondition(value > 0)
        return 1 << (Int.bitWidth - 1 - value.leadingZeroBitCount)
    }
}

/// One stable, evaluated native buffer. The first local page in both regions
/// is poison. Kernels receive this array as an input and order in-place writes
/// with the owning group's fence; they never create a second writable alias.
/// Exclusive staging or the engine queue owns cover/retirement mutations.
/// Rebased segment wrappers share this evaluated allocation and one credit.
/// Invalidating coverage never drops the array or refunds its native charge.
final class PagedKVSegmentBacking {
    let array: MLXArray
    let allocatedBytes: Int
    private var coverage: CBv2MemoryCoverage?
    private var admissionIdentity: ObjectIdentifier?

    init(_ array: MLXArray, allocationBound: Int) throws {
        guard let info = try array.evaluatedBufferInfo(), info.isUnique,
            info.dataOffset == 0, info.dataElements == array.size, info.isRowContiguous,
            info.allocatedBytes >= array.nbytes, info.allocatedBytes <= allocationBound
        else { throw CBv2CompleteCheckpointError.allocationFailed }
        self.array = array
        self.allocatedBytes = info.allocatedBytes
    }

    func belongs(to admission: AdmissionV2) -> Bool {
        admissionIdentity == nil || admissionIdentity == ObjectIdentifier(admission)
    }

    func cover(using admission: AdmissionV2, bytes: Int) throws {
        guard admission.hasProcessMemoryOwner else { return }
        guard belongs(to: admission) else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        if coverage != nil { return }
        guard array.nbytes == bytes else { throw CBv2CompleteCheckpointError.allocationFailed }
        coverage = try admission.coverEvaluatedAllocation(bytes: allocatedBytes)
        admissionIdentity = ObjectIdentifier(admission)
    }

    func invalidateCoverage() {
        coverage?.invalidate()
        coverage = nil
    }

    deinit { coverage?.invalidate() }
}

final class PagedKVSegment {
    let index: Int
    let pages: Range<Int>
    let backing: PagedKVSegmentBacking
    var storage: MLXArray { backing.array }
    let valueOffset: Int
    let byteCount: Int
    var allocatedBytes: Int { backing.allocatedBytes }

    /// Ownership metadata changes; native storage and byte offsets do not.
    /// Both ranges use the same size class, so this creates no KV copy.
    init(rebasing source: PagedKVSegment, index: Int, layout: PagedKVSegmentLayout) {
        precondition(source.pages.count == layout.range(index).count)
        self.index = index
        self.pages = layout.range(index)
        self.backing = source.backing
        self.valueOffset = source.valueOffset
        self.byteCount = source.byteCount
    }

    /// `hostMaterialized` copies host zeros into a fresh allocator buffer
    /// (`cbv2HostZeros`) for an evaluator that skips available arrays.
    /// `hostZeroed` wraps zero-fill-on-demand pages without a copy and skips
    /// the evaluator and fence; a size that is not page-granular falls back.
    init(
        index: Int, layout: PagedKVSegmentLayout, key: PagedKVGroupKey,
        pageSize: Int, dtype: DType, evaluate: (MLXArray) throws -> Void,
        admission: AdmissionV2? = nil, hostMaterialized: Bool = false,
        hostZeroed: Bool = false
    ) throws {
        self.index = index
        let pages = layout.range(index)
        let packedKey = try key.quantization?.rowLayout(headDim: key.headDim)
        guard key.geometry != nil, dtype == key.dtype,
            (try key.bytesPerToken()) * pageSize == layout.pageBytes,
            let logicalBytes = CBv2KVGeometry.multiply(pages.count, layout.pageBytes),
            !key.isAsymmetric || logicalBytes / dtype.size <= Int(Int32.max),
            let keyElements = CBv2KVGeometry.multiply(pages.count, key.kvHeads),
            let keyRows = CBv2KVGeometry.multiply(keyElements, pageSize),
            let keyCount = CBv2KVGeometry.multiply(keyRows, packedKey?.keyRowBytes ?? key.headDim)
        else {
            throw CBv2KVError.backendIneligible(reason: "invalid segmented native K/V byte layout")
        }
        self.pages = pages
        self.valueOffset = keyCount
        self.byteCount = logicalBytes
        let allocationStream = StreamOrDevice.default
        let storage = try withError { fault in
            let shape =
                packedKey != nil
                ? [logicalBytes]
                : (key.isAsymmetric
                    ? [logicalBytes / dtype.size]
                    : [2, pages.count, key.kvHeads, pageSize, key.headDim])
            let storageType = packedKey != nil ? DType.uint8 : dtype
            // Wrapped host pages arrive zeroed and available: nothing to
            // evaluate or fence, so growth never waits behind queued GPU work
            // or for the MLX eval lock that the pool's evaluator takes.
            if hostZeroed, let array = MLXArray.cbv2ZeroFilledPages(shape, dtype: storageType) {
                CBv2NativePagedOperation.constructing?.retain(array)
                try fault.check()
                return array
            }
            let array =
                try hostMaterialized
                ? MLXArray.cbv2HostZeros(shape, dtype: storageType)
                : MLXArray.zeros(shape, dtype: storageType, stream: allocationStream)
            // Only device work needs a completion fence; host data has none.
            let fenced = !hostMaterialized
            CBv2NativePagedOperation.constructing?.retain(array)
            do {
                try fault.check()
                try evaluate(array)
            } catch {
                if fenced { allocationStream.stream.synchronize() }
                if error is MLXError { throw error }
                try fault.check()
                throw error
            }
            // Evaluation signals before Metal completion handlers drop temporary references.
            if fenced { allocationStream.stream.synchronize() }
            try fault.check()
            return array
        }
        self.backing = try PagedKVSegmentBacking(
            storage, allocationBound: layout.allocationBytes(forSegment: index))
        CBv2NativePagedOperation.constructing?.retain(owner: backing)
        if let admission { try backing.cover(using: admission, bytes: byteCount) }
    }
}

extension MLXArray {
    /// Zero-fill-on-demand anonymous pages wrapped as the array's Metal buffer
    /// without a copy (MLX `make_buffer`; active memory counts the exact
    /// length). Available on creation: no stream work, completion fence or
    /// MLX eval lock. The kernel zeroes each page when it is first mapped.
    /// Unlike `cbv2HostZeros`, nothing is copied and no transient host buffer
    /// exists beside the one MLX counts. nil unless the byte size is
    /// page-granular; MLX itself falls back to a copied allocation if Metal
    /// refuses the wrap.
    static func cbv2ZeroFilledPages(_ shape: [Int], dtype: DType) -> MLXArray? {
        let byteCount = shape.reduce(dtype.size, *)
        let page = Int(getpagesize())
        let dims = shape.compactMap { Int32(exactly: $0) }
        guard byteCount > 0, page > 0, byteCount % page == 0, dims.count == shape.count,
            let base = mmap(nil, byteCount, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
            base != MAP_FAILED
        else { return nil }
        var result: MLXArray?
        CBv2HostPages(onRelease: { precondition(munmap(base, byteCount) == 0) }).transfer { token in
            let raw = mlx_array_new_data_managed_payload(
                base, dims, Int32(dims.count), dtype.cmlxDtype, token
            ) { payload in
                if let payload { CBv2HostPages.destroy(payload) }
            }
            guard raw.ctx != nil else { return false }
            result = MLXArray(raw)
            return true
        }
        return result
    }
}

/// MLX may fail before installing the destructor or after calling it. Both
/// paths consume the same single-use token, never a possibly freed pointer.
struct CBv2HostPages {
    private static let lock = NSLock()
    private nonisolated(unsafe) static var next = 0
    private nonisolated(unsafe) static var releases: [Int: () -> Void] = [:]
    let onRelease: () -> Void

    func transfer(_ wrap: (UnsafeMutableRawPointer) -> Bool) {
        let token = Self.lock.withLock {
            Self.next += 1
            Self.releases[Self.next] = onRelease
            return UnsafeMutableRawPointer(bitPattern: Self.next)!
        }
        if !wrap(token) { Self.destroy(token) }
    }

    static func destroy(_ token: UnsafeMutableRawPointer) {
        let release = lock.withLock { releases.removeValue(forKey: Int(bitPattern: token)) }
        release?()
    }
}
