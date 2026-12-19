import Foundation

/// Default-on allocator overhaul for segmented paged-KV pools
/// (`DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2`). Setting `0`, `false`, `no`, or `off`
/// keeps every parent allocator path, page placement order and metadata copy
/// unchanged. On (the default) selects the copy-free chunked metadata stores
/// and the fragmentation-aware placement policy in this file. Placement changes
/// only where a page id lives, never what a page holds, who reads it, or the
/// order of attention partitions.
public enum CBv2PagedAllocatorV2: Sendable {
    public static let environmentKey = "DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2"

    /// Default on. `0`, `false`, `no`, or `off` (trimmed, any case) roll back
    /// to the parent allocator; unset, empty, or any other value enables v2.
    public static func enabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return raw != "0" && raw != "false" && raw != "no" && raw != "off"
    }
}

/// Per-allocator counters used by tests and the CPU allocator bench.
struct PagedKVAllocatorV2Stats: Equatable, Sendable {
    var segmentsExtended = 0
    var pageMapCopiedValues = 0
    var roomiestQueries = 0
    var lowestQueries = 0
    var holePlacements = 0
    var placements = 0
    var bitmapWordsRead = 0
}

/// Copy-free page-id to segment-id map. Appending new address ranges copies at
/// most the partial tail chunk (bounded by one chunk), never the existing
/// pages; the parent layout's flat `segmentForPage` array copies every page on
/// each growth transaction.
struct PagedKVChunkedPageMap: Sendable, Equatable {
    static let chunkShift = 10
    static let chunkSize = 1 << chunkShift
    static let chunkMask = chunkSize - 1

    private var chunks: [[Int32]] = []
    private(set) var count = 0
    private(set) var copiedValues = 0

    var isEmpty: Bool { count == 0 }

    mutating func append(contentsOf value: Int32, count additional: Int) {
        guard additional > 0 else { return }
        var remaining = additional
        if let last = chunks.last, last.count < Self.chunkSize {
            let tail = last.count
            let take = min(remaining, Self.chunkSize - tail)
            var replacement = [Int32](last)
            replacement.append(contentsOf: repeatElement(value, count: take))
            copiedValues += tail
            chunks[chunks.count - 1] = replacement
            remaining -= take
        }
        while remaining > 0 {
            let take = min(remaining, Self.chunkSize)
            chunks.append([Int32](repeating: value, count: take))
            remaining -= take
        }
        count += additional
    }

    subscript(page: Int) -> Int32 {
        precondition(page >= 0 && page < count, "chunked page map index out of range")
        return chunks[page >> Self.chunkShift][page & Self.chunkMask]
    }

    static func == (lhs: Self, rhs: Self) -> Bool {
        guard lhs.count == rhs.count else { return false }
        if lhs.chunks.count == rhs.chunks.count {
            for (l, r) in zip(lhs.chunks, rhs.chunks) where l != r { return false }
            return true
        }
        for i in 0 ..< lhs.count where lhs[i] != rhs[i] { return false }
        return true
    }
}

/// Page-indexed metadata (`refCounts`, `generations`) with two storage modes.
/// `.flat` is the parent contiguous array and retains its copy-on-append
/// behavior for exact rollback. `.chunked` appends new address ranges without
/// copying existing pages: only a bounded partial tail chunk can be copied.
struct PagedKVPageMetadata<Element: FixedWidthInteger & Sendable>: Equatable, Sendable {
    static var chunkShift: Int { 10 }
    static var chunkSize: Int { 1 << chunkShift }
    static var chunkMask: Int { chunkSize - 1 }

    private var flatStorage: [Element]?
    private var chunkStorage: [[Element]]?
    private var storedCount: Int
    private(set) var copiedValues: Int = 0

    static func flat(_ values: [Element]) -> Self {
        Self(flatStorage: values, chunkStorage: nil, storedCount: values.count)
    }

    static func chunkedRepeating(_ value: Element, count: Int) -> Self {
        precondition(count >= 0)
        var chunks: [[Element]] = []
        var remaining = count
        while remaining > 0 {
            let take = min(remaining, chunkSize)
            chunks.append([Element](repeating: value, count: take))
            remaining -= take
        }
        return Self(flatStorage: nil, chunkStorage: chunks, storedCount: count)
    }

    var count: Int { storedCount }
    /// Page-id range, matching the parent array surface (`generations.indices`).
    var indices: Range<Int> { 0 ..< storedCount }
    /// Parent array compatibility snapshot; flat mode shares its backing store.
    var values: [Element] {
        if let flatStorage { return flatStorage }
        var result: [Element] = []
        result.reserveCapacity(storedCount)
        for chunk in chunkStorage ?? [] { result.append(contentsOf: chunk) }
        return result
    }
    var isChunked: Bool { chunkStorage != nil }

    subscript(index: Int) -> Element {
        get {
            precondition(index >= 0 && index < storedCount, "page metadata index out of range")
            if let flatStorage { return flatStorage[index] }
            let chunks = chunkStorage!
            return chunks[index >> Self.chunkShift][index & Self.chunkMask]
        }
        set {
            precondition(index >= 0 && index < storedCount, "page metadata index out of range")
            if flatStorage != nil {
                flatStorage![index] = newValue
            } else {
                chunkStorage![index >> Self.chunkShift][index & Self.chunkMask] = newValue
            }
        }
    }

    mutating func append(contentsOf value: Element, count additional: Int) {
        guard additional > 0 else { return }
        if flatStorage != nil {
            flatStorage!.append(contentsOf: repeatElement(value, count: additional))
            storedCount += additional
            return
        }
        var chunks = chunkStorage!
        var remaining = additional
        if let last = chunks.last, last.count < Self.chunkSize {
            let tail = last.count
            let take = min(remaining, Self.chunkSize - tail)
            var replacement = [Element](last)
            replacement.append(contentsOf: repeatElement(value, count: take))
            copiedValues += tail
            chunks[chunks.count - 1] = replacement
            remaining -= take
        }
        while remaining > 0 {
            let take = min(remaining, Self.chunkSize)
            chunks.append([Element](repeating: value, count: take))
            remaining -= take
        }
        chunkStorage = chunks
        storedCount += additional
    }

    static func == (lhs: Self, rhs: Self) -> Bool {
        guard lhs.storedCount == rhs.storedCount else { return false }
        if let lf = lhs.flatStorage, let rf = rhs.flatStorage { return lf == rf }
        if let lc = lhs.chunkStorage, let rc = rhs.chunkStorage,
            lc.count == rc.count, lc.map(\.count) == rc.map(\.count)
        {
            for (l, r) in zip(lc, rc) where l != r { return false }
            return true
        }
        for i in 0 ..< lhs.storedCount where lhs[i] != rhs[i] { return false }
        return true
    }
}

/// Sparse eviction queue for cached (zero-ref, prefix-aliased) pages. Unlike
/// the parent's page-indexed doubly-linked arrays, an empty queue owns no
/// page-count-sized storage, so extending a pool copies nothing.
struct PagedKVBlockFreeQueueV2: Sendable {
    private static let none: Int32 = -1
    private var previous: [Int32: Int32] = [:]
    private var next: [Int32: Int32] = [:]
    private(set) var first: Int32 = none
    private(set) var last: Int32 = none
    private(set) var count = 0

    @inline(__always)
    func contains(_ page: Int32) -> Bool { count > 0 && next[page] != nil }

    var elements: [Int32] {
        var result: [Int32] = []
        result.reserveCapacity(count)
        var cursor = first
        while cursor != Self.none {
            result.append(cursor)
            cursor = next[cursor] ?? Self.none
        }
        return result
    }

    mutating func remove(_ page: Int32) {
        guard let after = next[page] else {
            preconditionFailure("removing a page that is not in the cached queue")
        }
        let before = previous[page] ?? Self.none
        if before == Self.none {
            first = after
        } else {
            next[before] = after
        }
        if after == Self.none {
            last = before
        } else {
            previous[after] = before
        }
        previous.removeValue(forKey: page)
        next.removeValue(forKey: page)
        count -= 1
    }

    mutating func append(_ page: Int32) {
        precondition(next[page] == nil, "page already in the cached queue")
        let oldLast = last
        previous[page] = oldLast
        next[page] = Self.none
        if oldLast == Self.none {
            first = page
        } else {
            next[oldLast] = page
        }
        last = page
        count += 1
    }

    mutating func append<S: Sequence>(contentsOf pages: S) where S.Element == Int32 {
        for page in pages { append(page) }
    }
}

/// Copy-free, fragmentation-aware free-page index for one segmented group.
///
/// Representation: one `SegmentState` per committed address range (small arrays
/// owned by that segment), a chunked page-to-segment map, and two indexed heaps
/// (roomiest segment with a fully free run; lowest segment with a free page).
/// Growing the layout appends one segment state and map range; existing page
/// bitmaps and segment states are never rewritten.
///
/// Placement: the parent's row-layer placement rules first (finish the hint's
/// run, then a fully free run in the hint segment, then the roomiest segment's
/// first full run), then the fragmentation repair: when no fully free run is
/// available in the hint's segment, stay there and fill one of its holes
/// before hopping to another segment. Parent fell through to the globally
/// lowest free page, spreading one row layer's pages across many segments.
struct PagedKVFreePagesV2 {
    let runPages: Int

    private struct SegmentState {
        let lower: Int
        let upper: Int
        var usable: Int { upper - lower - 1 }
        var runFree: [Int32]
        var uncachedBits: [UInt64]
        var uncachedCount: Int = 0
        var fullRunPages: Int = 0
        var roomHeapIndex: Int? = nil
        var lowHeapIndex: Int? = nil
        var roomDirty: Bool = false
    }

    private var segments: [SegmentState] = []
    private var pageMap = PagedKVChunkedPageMap()
    private var roomHeap: [Int] = []
    private var lowHeap: [Int] = []
    private var uncachedCountValue = 0
    private var roomHeapDirty = false
    private var cached = PagedKVBlockFreeQueueV2()
    private(set) var stats = PagedKVAllocatorV2Stats()

    init(fixedPageCount: Int, runPages: Int = PagedSegmentDispatchPlan.maximumBindings - 1) {
        precondition(fixedPageCount >= 0 && runPages > 0)
        self.runPages = runPages
        if fixedPageCount > 0 {
            appendSegment(range: 0 ..< fixedPageCount)
            for page in 1 ..< fixedPageCount { insertUncached(Int32(page)) }
        }
    }

    init(layout: PagedKVSegmentLayout, runPages: Int = PagedSegmentDispatchPlan.maximumBindings - 1)
    {
        precondition(runPages > 0)
        self.runPages = runPages
        extend(to: layout)
    }

    var count: Int { uncachedCountValue + cached.count }

    /// Uncached pages by address, then cached pages in eviction order.
    var elements: [Int32] {
        var result: [Int32] = []
        result.reserveCapacity(count)
        for segment in segments.indices {
            let state = segments[segment]
            for (wordIndex, bits) in state.uncachedBits.enumerated() {
                var remaining = bits
                while remaining != 0 {
                    let local = wordIndex * 64 + remaining.trailingZeroBitCount
                    precondition(local < state.usable)
                    result.append(Int32(state.lower + 1 + local))
                    remaining &= remaining - 1
                }
            }
        }
        return result + cached.elements
    }

    func contains(_ page: Int32) -> Bool {
        guard let segment = segmentIndex(of: page) else { return false }
        return isUncached(page, in: segment) || cached.contains(page)
    }

    mutating func extend(to layout: PagedKVSegmentLayout) {
        let ranges = layout.ranges
        precondition(ranges.count >= segments.count)
        for index in 0 ..< segments.count {
            precondition(
                segments[index].lower == ranges[index].lowerBound
                    && segments[index].upper == ranges[index].upperBound)
        }
        for index in segments.count ..< ranges.count {
            appendSegment(range: ranges[index])
            stats.segmentsExtended += 1
        }
        stats.pageMapCopiedValues = pageMap.copiedValues
    }

    private mutating func appendSegment(range: Range<Int>) {
        precondition(range.count >= 2)
        let usable = range.count - 1
        let runs = (usable + runPages - 1) / runPages
        let words = (usable + 63) / 64
        let index = segments.count
        segments.append(
            SegmentState(
                lower: range.lowerBound, upper: range.upperBound,
                runFree: [Int32](repeating: 0, count: runs),
                uncachedBits: [UInt64](repeating: 0, count: words)))
        pageMap.append(contentsOf: Int32(index), count: range.count)
    }

    // MARK: - Placement

    /// The page the next allocation takes, without removing it. `hint` is the
    /// page the same row layer allocated last, if any.
    mutating func next(after hint: Int32?) -> Int32? {
        guard uncachedCountValue > 0 else {
            return cached.count > 0 ? cached.first : nil
        }
        stats.placements += 1
        if let hint, let segment = segmentIndex(of: hint) {
            let hintLocal = Int(hint) - segments[segment].lower - 1
            let run = hintLocal / runPages
            let runUpper = min((run + 1) * runPages, segments[segment].usable)
            if let local = firstUncachedLocal(
                in: segment, range: (hintLocal + 1) ..< runUpper)
            {
                return Int32(segments[segment].lower + 1 + local)
            }
            if segments[segment].fullRunPages > 0 {
                return firstFullRun(in: segment)
            }
            if let local = firstUncachedLocal(
                in: segment, range: (hintLocal + 1) ..< segments[segment].usable)
            {
                stats.holePlacements += 1
                return Int32(segments[segment].lower + 1 + local)
            }
            if hintLocal > 0,
                let local = firstUncachedLocal(
                    in: segment, range: 0 ..< hintLocal)
            {
                stats.holePlacements += 1
                return Int32(segments[segment].lower + 1 + local)
            }
        }
        if let segment = roomiestSegment() {
            return firstFullRun(in: segment)
        }
        if let segment = lowestFreeSegment(),
            let local = firstUncachedLocal(
                in: segment, range: 0 ..< segments[segment].usable)
        {
            return Int32(segments[segment].lower + 1 + local)
        }
        return nil
    }

    private mutating func roomiestSegment() -> Int? {
        stats.roomiestQueries += 1
        if roomHeapDirty { rebuildRoomHeap() }
        return roomHeap.first
    }

    private mutating func lowestFreeSegment() -> Int? {
        stats.lowestQueries += 1
        return lowHeap.first
    }

    @inline(__always)
    private func firstFullRun(in segment: Int) -> Int32 {
        let lower = segments[segment].lower
        let upper = segments[segment].upper
        for run in 0 ..< segments[segment].runFree.count {
            let start = lower + 1 + run * runPages
            let length = min(runPages, upper - start)
            if Int(segments[segment].runFree[run]) == length {
                return Int32(start)
            }
        }
        preconditionFailure("segment \(segment) counts a full run it does not have")
    }

    @inline(__always)
    private mutating func firstUncachedLocal(in segment: Int, range: Range<Int>) -> Int? {
        guard !range.isEmpty else { return nil }
        let usable = segments[segment].usable
        precondition(range.lowerBound >= 0 && range.upperBound <= usable)
        let firstWord = range.lowerBound >> 6
        let lastWord = (range.upperBound - 1) >> 6
        for wordIndex in firstWord ... lastWord {
            stats.bitmapWordsRead += 1
            var word = segments[segment].uncachedBits[wordIndex]
            let low = wordIndex == firstWord ? UInt64(range.lowerBound & 63) : 0
            let high = wordIndex == lastWord ? UInt64((range.upperBound - 1) & 63) : 63
            if low > 0 { word &= ~UInt64(0) << low }
            if high < 63 { word &= (UInt64(1) << (high + 1)) - 1 }
            if word != 0 {
                let local = wordIndex * 64 + word.trailingZeroBitCount
                if local < usable { return local }
            }
        }
        return nil
    }

    // MARK: - Free-page tiers

    @inline(__always)
    private func segmentIndex(of page: Int32) -> Int? {
        guard page >= 0 else { return nil }
        let raw = Int(page)
        guard raw < pageMap.count else { return nil }
        let segment = Int(pageMap[raw])
        guard segment < segments.count, raw > segments[segment].lower,
            raw < segments[segment].upper
        else { return nil }
        return segment
    }

    @inline(__always)
    private func isUncached(_ page: Int32, in segment: Int) -> Bool {
        let local = Int(page) - segments[segment].lower - 1
        guard local >= 0, local < segments[segment].usable else { return false }
        return segments[segment].uncachedBits[local >> 6] & (UInt64(1) << UInt64(local & 63)) != 0
    }

    private mutating func insertUncached(_ page: Int32) {
        guard let segment = segmentIndex(of: page) else {
            preconditionFailure("free page \(page) is poison or unknown")
        }
        let local = Int(page) - segments[segment].lower - 1
        let word = local >> 6
        let bit = UInt64(1) << UInt64(local & 63)
        precondition(
            segments[segment].uncachedBits[word] & bit == 0, "free page \(page) is already free")
        if cached.count > 0 {
            precondition(!cached.contains(page), "free page \(page) is already cached")
        }
        segments[segment].uncachedBits[word] |= bit
        if segments[segment].uncachedCount == 0 {
            insertLowHeap(segment)
        }
        segments[segment].uncachedCount += 1
        uncachedCountValue += 1
        let run = local / runPages
        let start = segments[segment].lower + 1 + run * runPages
        let length = min(runPages, segments[segment].upper - start)
        segments[segment].runFree[run] += 1
        if Int(segments[segment].runFree[run]) == length {
            segments[segment].fullRunPages += length
            markRoomDirty(segment)
        }
    }

    private mutating func removeUncached(_ page: Int32) {
        guard let segment = segmentIndex(of: page), isUncached(page, in: segment) else {
            preconditionFailure("page \(page) is not uncached-free")
        }
        let local = Int(page) - segments[segment].lower - 1
        let run = local / runPages
        let start = segments[segment].lower + 1 + run * runPages
        let length = min(runPages, segments[segment].upper - start)
        if Int(segments[segment].runFree[run]) == length {
            segments[segment].fullRunPages -= length
            markRoomDirty(segment)
        }
        let word = local >> 6
        let bit = UInt64(1) << UInt64(local & 63)
        precondition(segments[segment].uncachedBits[word] & bit != 0)
        segments[segment].uncachedBits[word] &= ~bit
        segments[segment].runFree[run] -= 1
        segments[segment].uncachedCount -= 1
        uncachedCountValue -= 1
        if segments[segment].uncachedCount == 0 {
            removeLowHeap(segment)
        }
    }

    mutating func addFresh<S: Sequence>(_ pages: S) where S.Element == Int32 {
        for page in pages { insertUncached(page) }
    }

    mutating func addReleased(uncached pages: [Int32], cached aliased: [Int32]) {
        for page in pages { insertUncached(page) }
        if !aliased.isEmpty { cached.append(contentsOf: aliased) }
    }

    mutating func markUncached(_ page: Int32) {
        guard cached.contains(page) else { return }
        cached.remove(page)
        insertUncached(page)
    }

    mutating func remove(_ page: Int32) {
        if let segment = segmentIndex(of: page), isUncached(page, in: segment) {
            removeUncached(page)
        } else {
            cached.remove(page)
        }
    }

    // MARK: - Indexed heaps

    private func roomHigher(_ a: Int, _ b: Int) -> Bool {
        let pa = segments[a].fullRunPages
        let pb = segments[b].fullRunPages
        if pa != pb { return pa > pb }
        return a < b
    }

    private mutating func markRoomDirty(_ segment: Int) {
        if !segments[segment].roomDirty {
            segments[segment].roomDirty = true
            roomHeapDirty = true
        }
    }

    /// Rebuild the roomiest heap from current per-segment counts only when a
    /// query needs it. Page allocation/removal never pays O(log segments)
    /// heap maintenance while the hint segment still has a fully free run.
    private mutating func rebuildRoomHeap() {
        roomHeap.removeAll(keepingCapacity: true)
        for index in segments.indices {
            segments[index].roomHeapIndex = nil
            segments[index].roomDirty = false
        }
        for index in segments.indices where segments[index].fullRunPages > 0 {
            let position = roomHeap.count
            roomHeap.append(index)
            segments[index].roomHeapIndex = position
            siftRoomUp(position)
        }
        roomHeapDirty = false
    }

    private mutating func siftRoomUp(_ start: Int) {
        var index = start
        while index > 0 {
            let parent = (index - 1) / 2
            if roomHigher(roomHeap[index], roomHeap[parent]) {
                swapRoom(index, parent)
                index = parent
            } else {
                break
            }
        }
    }

    private mutating func siftRoomDown(_ start: Int) {
        var index = start
        let n = roomHeap.count
        while true {
            let left = 2 * index + 1
            let right = left + 1
            var best = index
            if left < n, roomHigher(roomHeap[left], roomHeap[best]) { best = left }
            if right < n, roomHigher(roomHeap[right], roomHeap[best]) { best = right }
            if best == index { break }
            swapRoom(index, best)
            index = best
        }
    }

    private mutating func swapRoom(_ a: Int, _ b: Int) {
        let first = roomHeap[a]
        let second = roomHeap[b]
        roomHeap[a] = second
        roomHeap[b] = first
        segments[second].roomHeapIndex = a
        segments[first].roomHeapIndex = b
    }

    private mutating func insertLowHeap(_ segment: Int) {
        if let index = segments[segment].lowHeapIndex {
            siftLowUp(index)
            return
        }
        let index = lowHeap.count
        lowHeap.append(segment)
        segments[segment].lowHeapIndex = index
        siftLowUp(index)
    }

    private mutating func removeLowHeap(_ segment: Int) {
        guard let index = segments[segment].lowHeapIndex else { return }
        let last = lowHeap.removeLast()
        segments[segment].lowHeapIndex = nil
        if index < lowHeap.count {
            lowHeap[index] = last
            segments[last].lowHeapIndex = index
            siftLowUp(index)
            siftLowDown(index)
        }
    }

    private mutating func siftLowUp(_ start: Int) {
        var index = start
        while index > 0 {
            let parent = (index - 1) / 2
            if lowHeap[index] < lowHeap[parent] {
                swapLow(index, parent)
                index = parent
            } else {
                break
            }
        }
    }

    private mutating func siftLowDown(_ start: Int) {
        var index = start
        let n = lowHeap.count
        while true {
            let left = 2 * index + 1
            let right = left + 1
            var best = index
            if left < n, lowHeap[left] < lowHeap[best] { best = left }
            if right < n, lowHeap[right] < lowHeap[best] { best = right }
            if best == index { break }
            swapLow(index, best)
            index = best
        }
    }

    private mutating func swapLow(_ a: Int, _ b: Int) {
        let first = lowHeap[a]
        let second = lowHeap[b]
        lowHeap[a] = second
        lowHeap[b] = first
        segments[second].lowHeapIndex = a
        segments[first].lowHeapIndex = b
    }
}
