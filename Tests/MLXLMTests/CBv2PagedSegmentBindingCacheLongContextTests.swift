// Copyright © 2026 Eigen Labs / Darkbloom.

import Dispatch
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// Long-context proof for `PagedSegmentBindingCache`
/// (`DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE=1`). The switch is off by
/// default; these tests force it only through `enabledOverride` and prove
/// that every hooked segmented gather/scatter path stays byte-identical to the
/// parent per-pass construction across multi-hundred-segment, 128K+ token rows,
/// chunked growth, rollback/page reuse, cache eviction and concurrent callers.
@Suite("CBv2 paged segment binding cache long context", .serialized)
struct CBv2PagedSegmentBindingCacheLongContextTests {
    private let kind = CBv2LayerKind(
        attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
    private let pageSize = 16
    private let pageBytes = 2 * 16 * 1 * 64 * DType.bfloat16.size
    private let maximumUsablePagesPerSegment = 256
    private let segmentPages = 257

    private func requestedLongContextTokens() -> Int {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_SW32_LONG_CONTEXT_TOKENS"],
            let value = Int(raw), value > 0
        {
            return value
        }
        return 131_072
    }

    private func backend(capacity: Int, maxLength: Int) throws -> PagedKVBackend {
        try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: capacity, dtype: .bfloat16, maxPrefillChunk: 512,
                nominalMaxSequenceLength: maxLength, maxBufferLength: capacity,
                segmentSizeBytes: pageBytes * segmentPages))
    }

    private func backend(segmentPages: Int, capacity: Int, maxLength: Int) throws -> PagedKVBackend
    {
        try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: capacity, dtype: .bfloat16, maxPrefillChunk: 512,
                nominalMaxSequenceLength: maxLength, maxBufferLength: capacity,
                segmentSizeBytes: pageBytes * segmentPages))
    }

    private func makeRow(
        _ backend: PagedKVBackend, maxLength: Int, reservedTokens: Int? = nil
    ) throws -> (state: [CBv2SequenceKV?], row: PagedSequenceKV) {
        let state =
            if let reservedTokens {
                try backend.makeSequenceState(
                    layerKinds: [kind], promptLength: 0, maxLength: maxLength,
                    reservedTokens: reservedTokens)
            } else {
                try backend.makeSequenceState(
                    layerKinds: [kind], promptLength: 0, maxLength: maxLength)
            }
        return (state, try #require(state[0] as? PagedSequenceKV))
    }

    private func advance(_ row: PagedSequenceKV, to tokens: Int) {
        precondition(row.absoluteOffset <= tokens && tokens <= row.maxLength)
        while row.absoluteOffset < tokens { _ = row.prepareDecodeWrite() }
    }

    private func pattern(_ shape: [Int], offset: Int, phase: Float) -> MLXArray {
        let count = shape.reduce(1, *)
        let ramp = arange(0, count, dtype: .float32) + Float(offset)
        return (sin(ramp * 0.0007 + phase) * 0.5).asType(.bfloat16)
    }

    private func append(
        _ row: PagedSequenceKV, group: PagedKVGroup, count total: Int, phase: Float,
        chunk: Int = 4096
    ) {
        precondition(chunk > 0 && total > 0)
        let base = row.absoluteOffset
        var written = 0
        while written < total {
            let count = min(chunk, total - written)
            let offset = (base + written) * kind.headDim
            let keys = pattern([1, count, kind.headDim], offset: offset, phase: phase)
            let values = pattern(
                [1, count, kind.valueHeadDim], offset: offset, phase: phase + 0.5)
            eval(keys, values)
            row.write(keys: keys, values: values)
            eval(group.writeFence)
            written += count
        }
        StreamOrDevice.default.stream.synchronize()
    }

    private func fill(
        _ row: PagedSequenceKV, group: PagedKVGroup, tokens: Int, phase: Float,
        chunk: Int = 4096
    ) {
        precondition(row.absoluteOffset == 0)
        append(row, group: group, count: tokens, phase: phase, chunk: chunk)
    }

    private func bytes(_ array: MLXArray) -> Data {
        eval(array)
        return array.asData(access: .copy).data
    }

    private func freshMetadata(
        _ segments: [PagedKVSegment], bindingCount: Int
    ) -> (bounds: [Int32], valueOffsets: [Int64]) {
        var bounds = segments.flatMap { [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)] }
        bounds += Array(repeating: 0, count: 2 * (bindingCount - segments.count))
        var offsets = segments.map { Int64($0.valueOffset) }
        offsets += Array(repeating: 0, count: bindingCount - segments.count)
        return (bounds, offsets)
    }

    private func expectFresh(
        _ metadata: (bounds: MLXArray, valueOffsets: MLXArray),
        segments: [PagedKVSegment], bindingCount: Int, label: String = ""
    ) {
        let expected = freshMetadata(segments, bindingCount: bindingCount)
        #expect(metadata.bounds.asArray(Int32.self) == expected.bounds, "\(label): bounds")
        #expect(
            metadata.valueOffsets.asArray(Int64.self) == expected.valueOffsets,
            "\(label): value offsets")
    }

    private func bindingClass(_ count: Int) -> Int {
        PagedSelectedGather.bindingClasses.first { $0 >= count }!
    }

    @Test func productionLayoutMatchesHarnessLongContextGeometry() throws {
        let large = try PagedKVSegmentLayout(
            pageBytes: 32 << 10, targetBytes: 512 << 20, maximumBufferBytes: 1 << 40)
        #expect(large.maximumUsablePages == 8_192)
        let largePlan = try large.adding(usablePages: 17 * 8_192, excluding: [])
        #expect(largePlan.segmentIDs.count == 17)
        #expect(PagedSelectedGather.bindingBatches(segmentIDs: largePlan.segmentIDs).count == 1)

        let small = try PagedKVSegmentLayout(
            pageBytes: 32 << 10, targetBytes: 64 << 20, maximumBufferBytes: 1 << 40)
        #expect(small.maximumUsablePages == 1_024)

        let proxy = try PagedKVSegmentLayout(
            pageBytes: pageBytes, targetBytes: pageBytes * segmentPages,
            maximumBufferBytes: 64 << 20)
        #expect(proxy.maximumUsablePages == maximumUsablePagesPerSegment)
        let proxyPlan = try proxy.adding(
            usablePages: 32 * maximumUsablePagesPerSegment, excluding: [])
        #expect(proxyPlan.segmentIDs.count == 32)
        #expect(PagedSelectedGather.bindingBatches(segmentIDs: proxyPlan.segmentIDs).count == 2)

        let stress = try PagedKVSegmentLayout(
            pageBytes: pageBytes, targetBytes: pageBytes * 3, maximumBufferBytes: 16 << 20)
        #expect(stress.maximumUsablePages == 2)
        let stressPlan = try stress.adding(usablePages: 8_704, excluding: [])
        #expect(stressPlan.segmentIDs.count == 4_352)
        #expect(PagedSelectedGather.bindingBatches(segmentIDs: stressPlan.segmentIDs).count == 256)
    }

    /// Indices touching every committed segment of the row's page table, plus
    /// the range edges and an invalid index.
    private func segmentCrossingIndices(
        row: PagedSequenceKV, group: PagedKVGroup, length: Int
    ) -> [Int32] {
        let layout = group.segmentLayout!
        var indices: [Int32] = [
            0, 1, 15, 16, Int32(length - 17), Int32(length - 16), Int32(length - 1), -1,
        ]
        var seen = Set<Int>()
        for (logicalPage, page) in row.table.enumerated() {
            let segment = layout.segmentIndex(page: page)
            if seen.insert(segment).inserted {
                indices.append(Int32(min(logicalPage * pageSize + 5, length - 1)))
                if logicalPage + 1 < row.table.count {
                    indices.append(Int32(min((logicalPage + 1) * pageSize - 1, length - 1)))
                }
            }
        }
        return indices
    }

    private func physicalSlotsCrossingSegments(
        row: PagedSequenceKV, group: PagedKVGroup, length: Int
    ) -> [Int32] {
        let layout = group.segmentLayout!
        var positions: [Int32] = [
            0, 1, 15, 16, Int32(length - 17), Int32(length - 16), Int32(length - 1),
        ]
        var seen = Set<Int>()
        for (logicalPage, page) in row.table.enumerated() {
            let segment = layout.segmentIndex(page: page)
            if seen.insert(segment).inserted {
                positions.append(Int32(min(logicalPage * pageSize, length - 1)))
                positions.append(Int32(min((logicalPage + 1) * pageSize - 1, length - 1)))
                positions.append(Int32(min(logicalPage * pageSize + 7, length - 1)))
            }
        }
        return positions.map { position in
            let page = row.table[Int(position) / pageSize]
            return page * Int32(pageSize) + Int32(position % Int32(pageSize))
        }
    }

    @Test func longContextMetadataCoversEveryBatchAt256K() throws {
        let tokens = 262_144
        let backend = try backend(capacity: 128 << 20, maxLength: tokens)
        let (state, row) = try makeRow(backend, maxLength: tokens)
        defer { backend.release(state) }
        advance(row, to: tokens)
        let group = backend.pool.group(row.groupKey)
        #expect(group.segments.count == 64)
        let plan = PagedSelectedGather.prepare(group: group, pages: row.table)
        #expect(plan.segmentIDs.count == 64)
        let batches = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs)
        #expect(batches.count == 4)
        #expect(batches.map(\.count) == [17, 17, 17, 13])

        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        for step in 0 ..< 8 {
            for batch in batches {
                let segments = batch.map { group.segments[$0]! }
                let bindingCount = bindingClass(segments.count)
                let metadata = PagedSegmentBindingCache.metadata(
                    bindingCount: bindingCount, segments: segments)
                expectFresh(
                    metadata, segments: segments, bindingCount: bindingCount,
                    label: "step \(step) batch \(batch.first!)")
            }
        }
        let snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.misses == 4)
        #expect(snapshot.hits == 7 * 4)
        #expect(snapshot.entries == 4)
        #expect(snapshot.evictions == 0)
    }

    @Test func longContextGrowthReusesUnchangedLeadingBatches() throws {
        let backend = try backend(capacity: 64 << 20, maxLength: 131_072)
        let (state, row) = try makeRow(
            backend, maxLength: 131_072, reservedTokens: 69_632)
        defer { backend.release(state) }
        advance(row, to: 69_632)
        let group = backend.pool.group(row.groupKey)
        #expect(group.segments.count == 17)
        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }

        func check(_ label: String) {
            let plan = PagedSelectedGather.prepare(group: group, pages: row.table)
            for batch in PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs) {
                let segments = batch.map { group.segments[$0]! }
                let bindingCount = bindingClass(segments.count)
                let metadata = PagedSegmentBindingCache.metadata(
                    bindingCount: bindingCount, segments: segments)
                expectFresh(metadata, segments: segments, bindingCount: bindingCount, label: label)
            }
        }

        check("17 segments")
        var snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.misses == 1 && snapshot.hits == 0 && snapshot.entries == 1)

        try backend.extendReservation(state, toTokens: 73_728)
        advance(row, to: 73_728)
        #expect(group.segments.count == 18)
        check("18 segments")
        snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.misses == 2)
        #expect(snapshot.hits == 1)
        #expect(snapshot.entries == 2)

        try backend.extendReservation(state, toTokens: 131_072)
        advance(row, to: 131_072)
        #expect(group.segments.count == 32)
        check("32 segments")
        snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.misses == 3)
        #expect(snapshot.hits == 2)
        #expect(snapshot.entries == 3)
        #expect(snapshot.evictions == 0)
    }

    @Test func longContextGatherPathsMatchCacheOffAndOn() throws {
        let tokens = requestedLongContextTokens()
        #expect(tokens % (pageSize * maximumUsablePagesPerSegment) == 0)
        let pages = tokens / pageSize
        let capacity = max(64 << 20, pages * pageBytes * 2)
        let backend = try backend(capacity: capacity, maxLength: tokens)
        let (state, row) = try makeRow(backend, maxLength: tokens)
        defer { backend.release(state) }
        let group = backend.pool.group(row.groupKey)
        fill(row, group: group, tokens: tokens, phase: 0.25)
        let length = row.absoluteOffset
        #expect(length == tokens)
        let expectedSegments = pages / maximumUsablePagesPerSegment
        #expect(group.segments.count == expectedSegments)
        let plan = PagedSelectedGather.prepare(group: group, pages: row.table)
        #expect(plan.segmentIDs.count == expectedSegments)
        let batches = PagedSelectedGather.bindingBatches(segmentIDs: plan.segmentIDs)
        #expect(batches.count == (expectedSegments + 16) / 17)

        let selected = MLXArray(segmentCrossingIndices(row: row, group: group, length: length))
        let blocks: [Int32] = (0 ..< 512).map { index in
            Int32(index * max(length - 1, 1) / 512)
        }
        let blockSelection = MLXArray(blocks, [1, 1, 512])
        let queryOffset = length - 1
        let slots = physicalSlotsCrossingSegments(row: row, group: group, length: length)

        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }

        let (coveringOff, selectedOff, blockOff, boundOff) =
            PagedSegmentBindingCache.$enabledOverride.withValue(false) {
                let covering = PagedCoveringRangeGather.gather(
                    group: group, plan: plan, start: 0, count: length, length: length)
                let selectedGather = PagedSelectedGather.gather(
                    group: group, plan: plan, indices: selected, length: length)
                let blockGather = PagedSelectedBlockGather.gather(
                    group: group, plan: plan, selected: blockSelection,
                    queryOffset: queryOffset, keyTokens: length, length: length,
                    vectorized: true)
                let boundGather = PagedBoundRowsTransfer.gather(
                    group: group, slots: slots, capacity: slots.count + 3)
                return (covering, selectedGather, blockGather, boundGather)
            }
        let offSnapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(
            offSnapshot.hits == 0 && offSnapshot.misses == 0 && offSnapshot.entries == 0
                && offSnapshot.evictions == 0)

        let (coveringOn, selectedOn, blockOn, boundOn) =
            PagedSegmentBindingCache.$enabledOverride.withValue(true) {
                let covering = PagedCoveringRangeGather.gather(
                    group: group, plan: plan, start: 0, count: length, length: length)
                let selectedGather = PagedSelectedGather.gather(
                    group: group, plan: plan, indices: selected, length: length)
                let blockGather = PagedSelectedBlockGather.gather(
                    group: group, plan: plan, selected: blockSelection,
                    queryOffset: queryOffset, keyTokens: length, length: length,
                    vectorized: true)
                let boundGather = PagedBoundRowsTransfer.gather(
                    group: group, slots: slots, capacity: slots.count + 3)
                return (covering, selectedGather, blockGather, boundGather)
            }
        #expect(bytes(coveringOn.keys) == bytes(coveringOff.keys), "covering keys")
        #expect(bytes(coveringOn.values) == bytes(coveringOff.values), "covering values")
        #expect(bytes(selectedOn.keys) == bytes(selectedOff.keys), "selected keys")
        #expect(bytes(selectedOn.values) == bytes(selectedOff.values), "selected values")
        #expect(bytes(blockOn.keys) == bytes(blockOff.keys), "block keys")
        #expect(bytes(blockOn.values) == bytes(blockOff.values), "block values")
        #expect(bytes(boundOn) == bytes(boundOff), "bound rows gather bytes")
        let onSnapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(onSnapshot.misses == batches.count)
        #expect(onSnapshot.hits == 3 * batches.count)
        #expect(onSnapshot.entries == batches.count)
        #expect(onSnapshot.evictions == 0)

        let statsBeforeOff = onSnapshot
        let selectedOffAfter = PagedSegmentBindingCache.$enabledOverride.withValue(false) {
            PagedSelectedGather.gather(
                group: group, plan: plan, indices: selected, length: length)
        }
        let statsAfterOff = PagedSegmentBindingCache.snapshotForTesting()
        #expect(statsAfterOff.hits == statsBeforeOff.hits)
        #expect(statsAfterOff.misses == statsBeforeOff.misses)
        #expect(statsAfterOff.entries == statsBeforeOff.entries)
        #expect(bytes(selectedOffAfter.keys) == bytes(selectedOn.keys))
        #expect(bytes(selectedOffAfter.values) == bytes(selectedOn.values))

        let selectedOnAgain = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedSelectedGather.gather(
                group: group, plan: plan, indices: selected, length: length)
        }
        #expect(bytes(selectedOnAgain.keys) == bytes(selectedOff.keys))
        #expect(bytes(selectedOnAgain.values) == bytes(selectedOff.values))
        #expect(
            PagedSegmentBindingCache.snapshotForTesting().hits
                == onSnapshot.hits + batches.count)
    }

    @Test func longContextGrowthRollbackAndRewriteUseLiveStorage() throws {
        let tokens = 131_072
        let backend = try backend(capacity: 64 << 20, maxLength: tokens)
        let (state, row) = try makeRow(backend, maxLength: tokens, reservedTokens: 65_536)
        defer { backend.release(state) }
        let group = backend.pool.group(row.groupKey)
        fill(row, group: group, tokens: 65_536, phase: 0.1)
        try backend.extendReservation(state, toTokens: tokens)
        append(row, group: group, count: tokens - row.absoluteOffset, phase: 0.35)
        #expect(row.absoluteOffset == tokens)
        #expect(group.segments.count == 32)

        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        let warmIndices = MLXArray(segmentCrossingIndices(row: row, group: group, length: tokens))
        let planBefore = PagedSelectedGather.prepare(group: group, pages: row.table)
        let warm = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedSelectedGather.gather(
                group: group, plan: planBefore, indices: warmIndices, length: tokens)
        }
        let warmedHits = PagedSegmentBindingCache.snapshotForTesting().hits
        let rewound = tokens - 32_768
        row.rollback(tokens - rewound)
        #expect(row.absoluteOffset == rewound)
        append(row, group: group, count: tokens - row.absoluteOffset, phase: 0.75)
        #expect(row.absoluteOffset == tokens)

        let planAfter = PagedSelectedGather.prepare(group: group, pages: row.table)
        let on = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedSelectedGather.gather(
                group: group, plan: planAfter, indices: warmIndices, length: tokens)
        }
        let off = PagedSegmentBindingCache.$enabledOverride.withValue(false) {
            PagedSelectedGather.gather(
                group: group, plan: planAfter, indices: warmIndices, length: tokens)
        }
        #expect(bytes(on.keys) == bytes(off.keys), "rewritten keys")
        #expect(bytes(on.values) == bytes(off.values), "rewritten values")
        // The same segment descriptors are served from the warm cache after
        // rollback and page reuse; only live storage changed.
        let rewarmed = PagedSegmentBindingCache.snapshotForTesting()
        #expect(rewarmed.hits > warmedHits)

        let rewrittenPosition = rewound + 17
        let rewrittenIndices = MLXArray([Int32(rewrittenPosition)])
        let rewrittenOn = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedSelectedGather.gather(
                group: group, plan: planAfter, indices: rewrittenIndices, length: tokens)
        }
        let direct = row.gatherRange(start: rewrittenPosition, count: 1)
        #expect(bytes(rewrittenOn.keys) == bytes(direct.keys), "rewritten direct keys")
        #expect(bytes(rewrittenOn.values) == bytes(direct.values), "rewritten direct values")
        #expect(bytes(warm.keys) != bytes(on.keys), "rewritten data must differ from warm")
    }

    @Test func releasedLongContextSegmentsAreReusedWithoutStaleMetadata() throws {
        let tokens = 65_536
        let segmentPages = 129
        let backend = try backend(
            segmentPages: segmentPages, capacity: 32 << 20, maxLength: tokens)
        let first = try makeRow(backend, maxLength: tokens)
        let firstGroup = backend.pool.group(first.row.groupKey)
        fill(first.row, group: firstGroup, tokens: tokens, phase: 0.05)
        let indices = MLXArray(
            segmentCrossingIndices(row: first.row, group: firstGroup, length: tokens))
        let firstPlan = PagedSelectedGather.prepare(group: firstGroup, pages: first.row.table)
        #expect(
            segmentCrossingIndices(row: first.row, group: firstGroup, length: tokens).count > 30)

        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        let firstOn = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedSelectedGather.gather(
                group: firstGroup, plan: firstPlan, indices: indices, length: tokens)
        }
        let firstBytes = bytes(firstOn.keys)
        backend.release(first.state)

        let second = try makeRow(backend, maxLength: tokens)
        defer { backend.release(second.state) }
        let secondGroup = backend.pool.group(second.row.groupKey)
        fill(second.row, group: secondGroup, tokens: tokens, phase: 0.65)
        #expect(secondGroup.segments.count == 32)
        let secondIndices = MLXArray(
            segmentCrossingIndices(row: second.row, group: secondGroup, length: tokens))
        let plan = PagedSelectedGather.prepare(group: secondGroup, pages: second.row.table)
        let on = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedSelectedGather.gather(
                group: secondGroup, plan: plan, indices: secondIndices, length: tokens)
        }
        let off = PagedSegmentBindingCache.$enabledOverride.withValue(false) {
            PagedSelectedGather.gather(
                group: secondGroup, plan: plan, indices: secondIndices, length: tokens)
        }
        #expect(bytes(on.keys) == bytes(off.keys), "reused segment keys")
        #expect(bytes(on.values) == bytes(off.values), "reused segment values")
        #expect(bytes(on.keys) != firstBytes, "reused segments must carry the new row's bytes")
    }

    @Test func fragmentedLongContextEvictsAtTheEntryBound() throws {
        let segmentPages = 3
        let tokens = 9_600
        let backend = try backend(
            segmentPages: segmentPages, capacity: 16 << 20, maxLength: tokens)
        let (state, row) = try makeRow(backend, maxLength: tokens)
        defer { backend.release(state) }
        advance(row, to: tokens)
        let group = backend.pool.group(row.groupKey)
        #expect(group.segments.count >= 300)
        let segments = group.segments.keys.sorted().map { group.segments[$0]! }
        let selectedSegments = Array(segments.prefix(17))

        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        let count = PagedSegmentBindingCache.maximumEntries + 16
        for step in 0 ..< count {
            let shift = step % selectedSegments.count
            let stride = 1 + (step / selectedSegments.count) % 16
            let chosen = (0 ..< 17).map {
                selectedSegments[(shift + $0 * stride) % selectedSegments.count]
            }
            let metadata = PagedSegmentBindingCache.metadata(bindingCount: 17, segments: chosen)
            expectFresh(
                metadata, segments: chosen, bindingCount: 17, label: "fragmented step \(step)")
        }
        let snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.entries == PagedSegmentBindingCache.maximumEntries)
        #expect(snapshot.evictions == 16)
        let cachedPayloadBytes =
            snapshot.entries * 17
            * (2 * MemoryLayout<Int32>.size + MemoryLayout<Int64>.size)
        #expect(cachedPayloadBytes == 69_632)
    }

    @Test func concurrentFragmentedBindingLookupsStayBounded() throws {
        let segmentPages = 3
        let tokens = 9_600
        let backend = try backend(
            segmentPages: segmentPages, capacity: 16 << 20, maxLength: tokens)
        let (state, row) = try makeRow(backend, maxLength: tokens)
        defer { backend.release(state) }
        advance(row, to: tokens)
        let group = backend.pool.group(row.groupKey)
        let segments = group.segments.keys.sorted().map { group.segments[$0]! }
        #expect(segments.count >= 300)
        let requested = 300
        let batches = (0 ..< requested).map { step in
            (0 ..< 17).map { segments[(step + $0) % segments.count] }
        }
        final class Fixture: @unchecked Sendable {
            let batches: [[PagedKVSegment]]
            init(_ batches: [[PagedKVSegment]]) { self.batches = batches }
        }
        let fixture = Fixture(batches)
        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        let iterations = 8
        DispatchQueue.concurrentPerform(iterations: iterations) { _ in
            for batch in fixture.batches {
                _ = PagedSegmentBindingCache.metadata(bindingCount: 17, segments: batch)
            }
        }
        let snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.hits + snapshot.misses == iterations * requested)
        #expect(snapshot.entries == PagedSegmentBindingCache.maximumEntries)
        #expect(snapshot.evictions >= requested - PagedSegmentBindingCache.maximumEntries)
    }
}
