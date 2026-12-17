import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// The opt-in segmented paged-KV allocator overhaul
    /// (`DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2`): copy-free chunked metadata and
    /// layout maps, sparse cached tier, fragmentation-repair placement, and
    /// exact parent rollback.
    @Suite struct PagedKVAllocatorV2Tests {

        private func twoSegmentLayout() throws -> PagedKVSegmentLayout {
            let empty = try PagedKVSegmentLayout(
                pageBytes: 1, targetBytes: 65, maximumBufferBytes: 1 << 20)
            return try empty.adding(usablePages: 128, excluding: []).layout
        }

        private func fresh(
            _ layout: PagedKVSegmentLayout
        ) -> (v2: PagedKVFreePagesV2, legacy: PagedKVFreePages) {
            var v2 = PagedKVFreePagesV2(layout: layout)
            var legacy = PagedKVFreePages(layout: layout)
            for range in layout.ranges {
                let pages = range.dropFirst().map { Int32($0) }
                v2.addFresh(pages)
                legacy.addFresh(pages)
            }
            return (v2, legacy)
        }

        private enum DeviceEvaluation: Error { case refused }

        private func take(_ free: inout PagedKVFreePagesV2, after hint: Int32?) -> Int32 {
            let page = free.next(after: hint)!
            free.remove(page)
            return page
        }

        @Test func environmentSwitchDefaultsOffAndAcceptsOnWords() {
            #expect(!CBv2PagedAllocatorV2.enabled(environment: [:]))
            for value in ["0", "off", "false", "no", "", "  ", "2", "enabled"] {
                #expect(
                    !CBv2PagedAllocatorV2.enabled(
                        environment: [CBv2PagedAllocatorV2.environmentKey: value]),
                    "value \(value)")
            }
            for value in ["1", "true", "TRUE", "yes", "on", " On "] {
                #expect(
                    CBv2PagedAllocatorV2.enabled(
                        environment: [CBv2PagedAllocatorV2.environmentKey: value]),
                    "value \(value)")
            }
        }

        @Test func fixedPoolTiersMatchTheParentAllocator() {
            var free = PagedKVFreePagesV2(fixedPageCount: 12)
            #expect(free.count == 11 && !free.contains(0))
            var held: [Int32] = []
            while free.count > 0 { held.append(take(&free, after: held.last)) }
            #expect(held == Array(1 ... 11))

            free.addReleased(uncached: [], cached: [5, 3, 9])
            free.addReleased(uncached: [7], cached: [])
            #expect(free.elements == [7, 5, 3, 9])
            #expect(take(&free, after: nil) == 7)
            #expect(take(&free, after: nil) == 5)
            free.markUncached(9)
            #expect(free.elements == [9, 3])
            #expect(take(&free, after: nil) == 9)

            free.addReleased(uncached: [2, 4], cached: [6, 8])
            free.remove(4)
            free.remove(6)
            #expect(free.elements == [2, 3, 8])
            #expect(free.contains(3) && free.contains(2) && !free.contains(6))
        }

        @Test func rowLayerPlacementMatchesTheParentOrder() throws {
            let layout = try twoSegmentLayout()
            #expect(layout.ranges == [0 ..< 65, 65 ..< 130])
            var (v2, legacy) = fresh(layout)
            var firstV2: [Int32] = []
            var secondV2: [Int32] = []
            for _ in 0 ..< 40 {
                firstV2.append(take(&v2, after: firstV2.last))
                secondV2.append(take(&v2, after: secondV2.last))
            }
            #expect(firstV2 == Array(1 ... 40))
            #expect(secondV2 == Array(66 ... 105))
            var firstLegacy: [Int32] = []
            var secondLegacy: [Int32] = []
            for _ in 0 ..< 40 {
                let a = legacy.next(after: firstLegacy.last)!
                legacy.remove(a)
                firstLegacy.append(a)
                let b = legacy.next(after: secondLegacy.last)!
                legacy.remove(b)
                secondLegacy.append(b)
            }
            #expect(firstV2 == firstLegacy && secondV2 == secondLegacy)
            #expect(v2.elements == legacy.elements)
        }

        @Test func fullRunRoomiestAndFullRunContinuationMatchParent() throws {
            let layout = try twoSegmentLayout()
            var (v2, legacy) = fresh(layout)
            for page in Int32(1) ... 48 {
                v2.remove(page)
                legacy.remove(page)
            }
            for page in Int32(66) ... 97 {
                v2.remove(page)
                legacy.remove(page)
            }
            var hint: Int32? = 48
            for _ in 0 ..< 33 {
                let a = v2.next(after: hint)!
                let b = legacy.next(after: hint)!
                #expect(a == b)
                v2.remove(a)
                legacy.remove(b)
                hint = a
            }
            #expect(hint == 114)
            #expect(v2.elements == legacy.elements)
        }

        @Test func fragmentedHintStaysInSegmentWhileParentHops() throws {
            let empty = try PagedKVSegmentLayout(
                pageBytes: 1, targetBytes: 65, maximumBufferBytes: 1 << 20)
            let layout = try empty.adding(usablePages: 256, excluding: []).layout
            #expect(layout.ranges == [0 ..< 65, 65 ..< 130, 130 ..< 195, 195 ..< 260])
            var (v2, legacy) = fresh(layout)
            let holes: Set<Int32> = [10, 11, 12, 13, 160, 161, 162, 163]
            for range in layout.ranges {
                for page in range.dropFirst().map({ Int32($0) }) where !holes.contains(page) {
                    v2.remove(page)
                    legacy.remove(page)
                }
            }
            let hint: Int32 = 139
            let v2Choice = v2.next(after: hint)!
            let parentChoice = legacy.next(after: hint)!
            #expect(v2Choice == 160)
            #expect(parentChoice == 10)
            #expect(v2.stats.holePlacements == 1)
            v2.remove(v2Choice)
            #expect(v2.next(after: v2Choice) == 161)
        }

        @Test func chunkedLayoutMapMatchesParentArrayAndBoundsCopies() throws {
            let target = 64 << 20
            let flat = try PagedKVSegmentLayout(
                pageBytes: 4096, targetBytes: target, maximumBufferBytes: 1 << 30)
            let chunked = try PagedKVSegmentLayout(
                pageBytes: 4096, targetBytes: target, maximumBufferBytes: 1 << 30,
                chunkedPageMap: true)
            var f = flat
            var c = chunked
            for demand in [1, 7, 64, 513, 2048, 128, 4096] {
                let pf = try f.adding(usablePages: demand, excluding: [])
                let pc = try c.adding(usablePages: demand, excluding: [])
                #expect(pf.layout.ranges == pc.layout.ranges)
                #expect(pf.layout.pageCount == pc.layout.pageCount)
                for page in 0 ..< pc.layout.pageCount {
                    #expect(
                        pf.layout.segmentIndex(page: Int32(page))
                            == pc.layout.segmentIndex(page: Int32(page)))
                }
                f = pf.layout
                c = pc.layout
            }
            let copied = try #require(c.chunkedPageMapCopiedValues)
            #expect(copied < c.pageCount * 2)
            #expect(f.usesChunkedPageMap == false && c.usesChunkedPageMap)
        }

        @Test func chunkedMetadataGrowthCopiesOnlyABoundedTail() {
            let chunk = PagedKVPageMetadata<Int>.chunkSize
            var meta = PagedKVPageMetadata<Int>.chunkedRepeating(0, count: 8192)
            var expected = 8192
            for growth in 0 ..< 24 {
                var next = meta
                next[0] = next[0] + 1
                next.append(contentsOf: growth + 1, count: 37 + growth)
                expected += 37 + growth
                #expect(next.count == expected)
                #expect(next[0] == meta[0] + 1)
                meta = next
            }
            #expect(meta.copiedValues <= 24 * chunk)
            let snapshot = meta
            var grown = meta
            grown.append(contentsOf: 9, count: 4)
            #expect(grown[meta.count] == 9)
            #expect(snapshot.count == meta.count && snapshot[0] == meta[0])
            #expect(snapshot == meta)
            #expect(grown != meta)
            let flat = PagedKVPageMetadata<Int>.flat([Int](repeating: 0, count: 8192))
            #expect(!flat.isChunked && flat[8191] == 0)
        }

        @Test func sparseCachedQueueKeepsEvictionOrder() {
            var queue = PagedKVBlockFreeQueueV2()
            #expect(queue.count == 0 && queue.first == -1 && !queue.contains(1))
            queue.append(contentsOf: [5, 3, 9])
            #expect(queue.elements == [5, 3, 9] && queue.count == 3)
            queue.remove(3)
            #expect(queue.elements == [5, 9] && !queue.contains(3))
            queue.append(1)
            #expect(queue.elements == [5, 9, 1])
            queue.remove(5)
            queue.remove(9)
            queue.remove(1)
            #expect(queue.count == 0 && queue.first == -1 && queue.elements.isEmpty)
        }

        @Test func groupSwitchSelectsChunkedMetadataAndRollsBackWithParent() throws {
            let pageBytes = 16 << 10
            let key = PagedKVGroupKey(kvHeads: 1, headDim: 256, dtype: .bfloat16)
            func makeGroup(allocatorV2: Bool) throws -> PagedKVGroup {
                let layout = try PagedKVSegmentLayout(
                    pageBytes: pageBytes, targetBytes: pageBytes * 17,
                    maximumBufferBytes: 1 << 30)
                return PagedKVGroup(
                    key: key, pageCount: 0, pageSize: 16, dtype: .bfloat16,
                    segmentLayout: layout, allocatorV2: allocatorV2)
            }
            let parent = try makeGroup(allocatorV2: false)
            let v2 = try makeGroup(allocatorV2: true)
            let fixed = PagedKVGroup(
                key: key, pageCount: 17, pageSize: 16, dtype: .bfloat16, allocatorV2: true)
            #expect(!parent.allocatorV2Enabled && v2.allocatorV2Enabled)
            #expect(!fixed.allocatorV2Enabled)
            #expect(parent.allocatorV2Stats == nil && v2.allocatorV2Stats != nil)
            #expect(!parent.refCounts.isChunked && v2.refCounts.isChunked)
            #expect(!parent.generations.isChunked && v2.generations.isChunked)

            for group in [parent, v2] {
                let plan = try group.planGrowth(usablePages: 32)
                #expect(plan.segmentIDs.count == 2)
                let prepared = try group.prepareGrowth(
                    plan, evaluate: { _ in throw DeviceEvaluation.refused }, hostZeroed: true)
                #expect(group.freeList.isEmpty, "prepareGrowth must not publish free pages")
                group.installGrowth(prepared)
            }
            #expect(parent.pageCount == v2.pageCount)
            #expect(parent.freeList == v2.freeList)
            #expect(parent.refCounts == v2.refCounts)
            #expect(parent.generations == v2.generations)

            var parentPages: [Int32] = []
            var v2Pages: [Int32] = []
            var parentHint: Int32?
            var v2Hint: Int32?
            for _ in 0 ..< 20 {
                let p = parent.allocatePage(after: parentHint) { _ in }
                let q = v2.allocatePage(after: v2Hint) { _ in }
                parentPages.append(p)
                v2Pages.append(q)
                parentHint = p
                v2Hint = q
            }
            #expect(parentPages == v2Pages)
            #expect(parent.refCounts == v2.refCounts)
            #expect(parent.generations == v2.generations)
            #expect(v2.allocatorV2Stats?.placements == 20)

            parent.release(parentPages) { _ in false }
            v2.release(v2Pages) { _ in false }
            #expect(parent.freeList == v2.freeList)
            #expect(parent.refCounts == v2.refCounts)

            for group in [parent, v2] {
                group.pagesReserved = 0
                group.trimSegments { _ in }
            }
            #expect(parent.segments.isEmpty && v2.segments.isEmpty)
            #expect(parent.freeList == v2.freeList)
            #expect(parent.refCounts == v2.refCounts)
            #expect(parent.generations == v2.generations)
        }
    }
}
