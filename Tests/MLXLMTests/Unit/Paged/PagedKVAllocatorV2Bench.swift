import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// CPU-only bench for the opt-in allocator overhaul. Opt in with
    /// DARKBLOOM_CBV2_PAGED_ALLOCATOR_BENCH=1; otherwise it returns without
    /// work so normal unit shards stay fast. Prints one JSON line per arm.
    @Suite struct PagedKVAllocatorV2BenchTests {

        @Test func benchAllocatorV2() throws {
            guard ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_PAGED_ALLOCATOR_BENCH"] == "1"
            else { return }
            let clock = ContinuousClock()
            let pageCount = 131_072
            let growths = 64
            let growthPages = 512
            let target = 64 << 20

            var flatMeta = PagedKVPageMetadata<Int>.flat(
                [Int](repeating: 0, count: pageCount))
            var flatCheck = 0
            let flatElapsed = clock.measure {
                for growth in 0 ..< growths {
                    var next = flatMeta
                    next.append(contentsOf: growth, count: growthPages)
                    next[0] = next[0] + 1
                    flatMeta = next
                }
                flatCheck = flatMeta[0] ^ flatMeta[flatMeta.count - 1] ^ flatMeta.count
            }
            var chunkMeta = PagedKVPageMetadata<Int>.chunkedRepeating(0, count: pageCount)
            var chunkCheck = 0
            let chunkElapsed = clock.measure {
                for growth in 0 ..< growths {
                    var next = chunkMeta
                    next.append(contentsOf: growth, count: growthPages)
                    next[0] = next[0] + 1
                    chunkMeta = next
                }
                chunkCheck = chunkMeta[0] ^ chunkMeta[chunkMeta.count - 1] ^ chunkMeta.count
            }
            print(
                "{\"arm\":\"metadata-growth\",\"flat_ms\":\(ms(flatElapsed)),\"chunked_ms\":\(ms(chunkElapsed)),\"parent_estimated_copied_values\":\(pageCount * growths),\"v2_copied_values\":\(chunkMeta.copiedValues),\"growths\":\(growths),\"pages_per_growth\":\(growthPages),\"checksum_ok\":\(flatCheck == chunkCheck)}"
            )

            let flatLayout = try PagedKVSegmentLayout(
                pageBytes: 4096, targetBytes: target, maximumBufferBytes: 1 << 30)
            let chunkLayout = try PagedKVSegmentLayout(
                pageBytes: 4096, targetBytes: target, maximumBufferBytes: 1 << 30,
                chunkedPageMap: true)
            var flatLayoutCheck = 0
            let flatLayoutElapsed = clock.measure {
                var layout = flatLayout
                for _ in 0 ..< growths {
                    let planned = try! layout.adding(usablePages: 256, excluding: [])
                    layout = planned.layout
                }
                flatLayoutCheck = layout.pageCount
            }
            var chunkLayoutCheck = 0
            let chunkLayoutElapsed = clock.measure {
                var layout = chunkLayout
                for _ in 0 ..< growths {
                    let planned = try! layout.adding(usablePages: 256, excluding: [])
                    layout = planned.layout
                }
                chunkLayoutCheck = layout.pageCount
            }
            print(
                "{\"arm\":\"layout-map-growth\",\"flat_ms\":\(ms(flatLayoutElapsed)),\"chunked_ms\":\(ms(chunkLayoutElapsed)),\"parent_estimated_copied_values\":\(pageCount * growths),\"v2_copied_values\":\(chunkLayoutCopied(chunkLayout, growths: growths)),\"page_counts_match\":\(flatLayoutCheck == chunkLayoutCheck)}"
            )

            var ranges: [Range<Int>] = []
            var start = 0
            for _ in 0 ..< 64 {
                ranges.append(start ..< (start + 1025))
                start += 1025
            }
            let recycleLayout = PagedKVSegmentLayout(ranges: ranges)
            func recycle(_ useV2: Bool) -> (ms: Double, checksum: Int) {
                var v2 = PagedKVFreePagesV2(layout: recycleLayout)
                var legacy = PagedKVFreePages(layout: recycleLayout)
                for range in ranges {
                    let pages = range.dropFirst().map { Int32($0) }
                    v2.addFresh(pages)
                    legacy.addFresh(pages)
                }
                var hint: Int32? = nil
                var checksum = 0
                let started = clock.now
                if useV2 {
                    for _ in 0 ..< 50_000 {
                        let page = v2.next(after: hint)!
                        v2.remove(page)
                        v2.addReleased(uncached: [page], cached: [])
                        hint = page
                        checksum = (checksum &* 31) &+ Int(page)
                    }
                } else {
                    for _ in 0 ..< 50_000 {
                        let page = legacy.next(after: hint)!
                        legacy.remove(page)
                        legacy.addReleased(uncached: [page], cached: [])
                        hint = page
                        checksum = (checksum &* 31) &+ Int(page)
                    }
                }
                return (ms(started.duration(to: clock.now)), checksum)
            }
            let parentRecycle = recycle(false)
            let v2Recycle = recycle(true)
            print(
                "{\"arm\":\"recycle-50000\",\"parent_ms\":\(parentRecycle.ms),\"v2_ms\":\(v2Recycle.ms),\"same_sequence\":\(parentRecycle.checksum == v2Recycle.checksum)}"
            )
        }

        private func chunkLayoutCopied(
            _ base: PagedKVSegmentLayout, growths: Int
        ) -> Int {
            var layout = base
            for _ in 0 ..< growths {
                guard let planned = try? layout.adding(usablePages: 256, excluding: []) else {
                    return -1
                }
                layout = planned.layout
            }
            return layout.chunkedPageMapCopiedValues ?? 0
        }

        private func ms(_ duration: Duration) -> Double {
            Double(duration.components.seconds) * 1000
                + Double(duration.components.attoseconds) / 1e15
        }
    }
}

