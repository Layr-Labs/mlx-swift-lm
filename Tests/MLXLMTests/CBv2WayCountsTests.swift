// Copyright © 2026 Eigen Labs.

import Testing

@testable import MLXLMCommon

/// Counts are for the whole process, so only their growth is compared.
struct CBv2WayCountsTests {
    @Test func waysAreCountedBySize() throws {
        let before = CBv2WayCounts.bySize(.jointWrite), others = CBv2WayCounts.bySize(.jointIndex)[14]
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
}
