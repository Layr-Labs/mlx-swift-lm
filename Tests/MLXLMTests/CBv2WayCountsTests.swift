// Copyright © 2026 Eigen Labs.

import Testing

@testable import MLXLMCommon

/// Counts are for the whole process, so only their growth is compared.
struct CBv2WayCountsTests {
    @Test func waysAreCountedBySize() throws {
        let before = CBv2WayCounts.bySize(.jointWrite)
        let others = CBv2WayCounts.bySize(.jointIndex)[14]
        CBv2WayCounts.took(.jointWrite, 13)
        CBv2WayCounts.took(.jointWrite, 13)
        CBv2WayCounts.took(.jointWrite, 99)
        let after = CBv2WayCounts.bySize(.jointWrite)
        #expect(after[13] == (before[13] ?? 0) + 2)
        #expect(after[16] == (before[16] ?? 0) + 1)
        #expect(CBv2WayCounts.bySize(.jointIndex)[14] == others)
        let line = try #require(CBv2WayCounts.summary())
        #expect(line.contains("joint-write(requests)") && line.contains(" 13:\(after[13]!)"))
    }

    /// Five passes a second for ten minutes with news on each: one line a minute, and the news
    /// after the last line still gets one.
    @Test func theLogGetsAtMostOneLineAMinute() {
        var pace = CBv2WayCounts.LinePace()
        let start = ContinuousClock.now
        var lines = 0
        var due: ContinuousClock.Instant?
        for pass in 0 ..< 3_000 {
            let now = start + .milliseconds(200 * pass)
            if let timer = due, now >= timer {
                due = nil
                if pace.answer(news: true, now: timer) == .write { lines += 1 }
            }
            switch pace.answer(news: true, now: now) {
            case .write: lines += 1
            case .writeIn(let wait): due = now + wait
            case .nothing: break
            }
        }
        #expect(lines == 10)
        #expect(due != nil)
        #expect(pace.answer(news: false, now: start + .seconds(3_600)) == .nothing)
        #expect(pace.answer(news: true, now: start + .seconds(3_600)) == .write)
    }
}
