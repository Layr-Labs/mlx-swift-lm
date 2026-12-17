// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// `PagedSegmentBindingCache` (`DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE=1`):
/// the opt-in metadata cache returns byte-identical `bounds` and
/// `value_offsets` arrays for every binding class, padding, growth and
/// eviction, and every hooked segmented gather/scatter path is bit-identical
/// with the cache forced on and off. Default off: none of these hooks touch
/// the cache.
@Suite("CBv2 paged segment binding cache", .serialized)
struct CBv2PagedSegmentBindingCacheTests {
    private let kind = CBv2LayerKind(
        attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)

    private func backend(
        segmentPages: Int = 3, capacity: Int = 64 << 20, maxLength: Int = 2048
    ) throws -> PagedKVBackend {
        try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: capacity, dtype: .bfloat16, maxPrefillChunk: 512,
                nominalMaxSequenceLength: maxLength, maxBufferLength: capacity,
                segmentSizeBytes: 2 * 16 * kind.kvHeads * kind.headDim * DType.bfloat16.size
                    * segmentPages))
    }

    private func makeRow(
        _ backend: PagedKVBackend, maxLength: Int = 2048, reservedTokens: Int? = nil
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

    private func tensor(_ shape: [Int], seed: UInt64) -> MLXArray {
        let count = shape.reduce(1, *)
        let ramp = arange(0, count, dtype: .float32).reshaped(shape)
        return (sin(ramp * Float(0.013) + Float(seed % 7)) * Float(0.5)).asType(.bfloat16)
    }

    private func bytes(_ a: MLXArray) -> Data {
        eval(a)
        return a.asData(access: .copy).data
    }

    private func fresh(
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
        segments: [PagedKVSegment], bindingCount: Int,
        label: String = ""
    ) {
        let expected = fresh(segments, bindingCount: bindingCount)
        #expect(metadata.bounds.asArray(Int32.self) == expected.bounds, "\(label): bounds")
        #expect(
            metadata.valueOffsets.asArray(Int64.self) == expected.valueOffsets,
            "\(label): value offsets")
    }

    @Test func switchDefaultsOnAndHonorsKillSwitch() {
        let key = PagedSegmentBindingCache.environmentKey
        #expect(PagedSegmentBindingCache.enabled(environment: [:]))
        for value in ["", " ", "1", "true", "yes", "on", " 1 ", "TRUE"] {
            #expect(
                PagedSegmentBindingCache.enabled(environment: [key: value]),
                "value \(value.debugDescription)")
        }
        for value in ["0", "false", "no", "off", " FALSE ", "Off\n"] {
            #expect(
                !PagedSegmentBindingCache.enabled(environment: [key: value]),
                "value \(value.debugDescription)")
        }
    }

    @Test func metadataMatchesFreshPaddingAcrossBindingClassesAndGrowth() throws {
        let backend = try backend()
        let (state, row) = try makeRow(backend, reservedTokens: 300)
        defer { backend.release(state) }
        for _ in 0 ..< 300 { _ = row.prepareDecodeWrite() }
        let group = backend.pool.group(row.groupKey)
        let segments = group.segments.keys.sorted().map { group.segments[$0]! }
        #expect(segments.count >= 9)
        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        for (bindingCount, count) in [(1, 1), (4, 2), (4, 4), (8, 6), (17, 9)] {
            let chosen = Array(segments.prefix(count))
            let first = PagedSegmentBindingCache.metadata(
                bindingCount: bindingCount, segments: chosen)
            expectFresh(first, segments: chosen, bindingCount: bindingCount)
            let second = PagedSegmentBindingCache.metadata(
                bindingCount: bindingCount, segments: chosen)
            expectFresh(second, segments: chosen, bindingCount: bindingCount)
        }
        let snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.misses == 5)
        #expect(snapshot.hits == 5)
        #expect(snapshot.entries == 5)
        #expect(snapshot.evictions == 0)
        let subset = Array(segments.prefix(2))
        _ = PagedSegmentBindingCache.metadata(bindingCount: 8, segments: subset)
        _ = PagedSegmentBindingCache.metadata(
            bindingCount: 8, segments: subset.reversed())
        let after = PagedSegmentBindingCache.snapshotForTesting()
        #expect(after.misses == 7 && after.hits == 5)
        #expect(after.entries == 7)
        try backend.extendReservation(state, toTokens: 460)
        for _ in 0 ..< 160 { _ = row.prepareDecodeWrite() }
        let grown = group.segments.keys.sorted().map { group.segments[$0]! }
        #expect(grown.count > segments.count)
        let added = Array(grown.suffix(grown.count - segments.count))
        let addedChosen = Array(added.prefix(2))
        let addedMetadata = PagedSegmentBindingCache.metadata(
            bindingCount: 4, segments: addedChosen)
        expectFresh(addedMetadata, segments: addedChosen, bindingCount: 4)
        let oldAgain = PagedSegmentBindingCache.metadata(
            bindingCount: 4, segments: Array(segments.prefix(2)))
        expectFresh(oldAgain, segments: Array(segments.prefix(2)), bindingCount: 4)
        let final = PagedSegmentBindingCache.snapshotForTesting()
        #expect(final.misses == 8 && final.hits == 6)
        #expect(final.entries == 8)
    }

    @Test func cacheEvictsTheOldestEntryPastItsBound() throws {
        let backend = try backend()
        let (state, row) = try makeRow(backend)
        defer { backend.release(state) }
        for _ in 0 ..< 600 { _ = row.prepareDecodeWrite() }
        let group = backend.pool.group(row.groupKey)
        let segments = group.segments.keys.sorted().map { group.segments[$0]! }
        #expect(segments.count >= 17)
        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        var chosen: [[PagedKVSegment]] = []
        for step in 0 ..< (PagedSegmentBindingCache.maximumEntries + 16) {
            let shift = step % 17
            let stride = 1 + (step / 17) % 16
            let picked = (0 ..< 8).map { segments[(shift + $0 * stride) % 17] }
            chosen.append(picked)
            let metadata = PagedSegmentBindingCache.metadata(bindingCount: 8, segments: picked)
            expectFresh(metadata, segments: picked, bindingCount: 8, label: "step \(step)")
        }
        let snapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(snapshot.misses == PagedSegmentBindingCache.maximumEntries + 16)
        #expect(snapshot.hits == 0)
        #expect(snapshot.evictions == 16)
        #expect(snapshot.entries == PagedSegmentBindingCache.maximumEntries)
        _ = PagedSegmentBindingCache.metadata(bindingCount: 8, segments: chosen.last!)
        #expect(PagedSegmentBindingCache.snapshotForTesting().hits == 1)
    }

    @Test func coveringAndSelectedGathersMatchWithCacheForcedOn() throws {
        let backend = try backend(segmentPages: 3)
        let (state, row) = try makeRow(backend)
        defer { backend.release(state) }
        let count = 300
        let keys = tensor([1, count, kind.headDim], seed: 10)
        let values = tensor([1, count, kind.valueHeadDim], seed: 11)
        eval(keys, values)
        row.write(keys: keys, values: values)
        let group = backend.pool.group(row.groupKey)
        let plan = PagedSelectedGather.prepare(group: group, pages: row.table)
        let length = row.absoluteOffset
        let selected = MLXArray([Int32(0), 15, 16, 299, 150, -1])
        let blocks: [Int32] = (0 ..< 512).map { index in
            Int32(index * max(length / 4, 1) / 512)
        }
        let blockSelection = MLXArray(blocks, [1, 1, 512])
        let offset = length - 1

        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }

        let (coveringOff, selectedOff, blockOff) =
            PagedSegmentBindingCache.$enabledOverride.withValue(false) {
                let covering = PagedCoveringRangeGather.gather(
                    group: group, plan: plan, start: 20, count: length - 20, length: length)
                let selectedGather = PagedSelectedGather.gather(
                    group: group, plan: plan, indices: selected, length: length)
                let blockGather = PagedSelectedBlockGather.gather(
                    group: group, plan: plan, selected: blockSelection,
                    queryOffset: offset, keyTokens: length, length: length,
                    vectorized: true)
                return (covering, selectedGather, blockGather)
            }
        let offSnapshot = PagedSegmentBindingCache.snapshotForTesting()
        #expect(offSnapshot.hits == 0 && offSnapshot.misses == 0 && offSnapshot.entries == 0)

        let (coveringOn, selectedOn, blockOn) =
            PagedSegmentBindingCache.$enabledOverride.withValue(true) {
                let covering = PagedCoveringRangeGather.gather(
                    group: group, plan: plan, start: 20, count: length - 20, length: length)
                let selectedGather = PagedSelectedGather.gather(
                    group: group, plan: plan, indices: selected, length: length)
                let blockGather = PagedSelectedBlockGather.gather(
                    group: group, plan: plan, selected: blockSelection,
                    queryOffset: offset, keyTokens: length, length: length,
                    vectorized: true)
                return (covering, selectedGather, blockGather)
            }
        #expect(bytes(coveringOn.keys) == bytes(coveringOff.keys), "covering keys")
        #expect(bytes(coveringOn.values) == bytes(coveringOff.values), "covering values")
        #expect(bytes(selectedOn.keys) == bytes(selectedOff.keys), "selected keys")
        #expect(bytes(selectedOn.values) == bytes(selectedOff.values), "selected values")
        #expect(bytes(blockOn.keys) == bytes(blockOff.keys), "block keys")
        #expect(bytes(blockOn.values) == bytes(blockOff.values), "block values")
        #expect(PagedSegmentBindingCache.snapshotForTesting().hits > 0)

        let statsBeforeOffBatch = PagedSegmentBindingCache.snapshotForTesting()
        let batchOff = PagedSegmentBindingCache.$enabledOverride.withValue(false) {
            let off = PagedSelectedBlockBatch(capacity: 1)
            let offSlot = PagedSelectedBlockGather.gather(
                group: group, plan: plan, selected: blockSelection,
                queryOffset: offset, keyTokens: length, length: length,
                into: off, vectorized: true)
            #expect(offSlot == 0)
            return off.gathered()!
        }
        let statsAfterOffBatch = PagedSegmentBindingCache.snapshotForTesting()
        #expect(statsAfterOffBatch.hits == statsBeforeOffBatch.hits)
        #expect(statsAfterOffBatch.misses == statsBeforeOffBatch.misses)
        let batchOn = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            let on = PagedSelectedBlockBatch(capacity: 1)
            let onSlot = PagedSelectedBlockGather.gather(
                group: group, plan: plan, selected: blockSelection,
                queryOffset: offset, keyTokens: length, length: length,
                into: on, vectorized: true)
            #expect(onSlot == 0)
            return on.gathered()!
        }
        #expect(bytes(batchOn.keys) == bytes(batchOff.keys), "batch keys")
        #expect(bytes(batchOn.values) == bytes(batchOff.values), "batch values")
    }

    @Test func boundRowsWriteAndGatherMatchWithCacheForcedOn() throws {
        let prompts = [40, 70, 25, 15]
        let today = try backend(segmentPages: 3)
        let cached = try backend(segmentPages: 3)
        var todayStates: [[CBv2SequenceKV?]] = []
        var cachedStates: [[CBv2SequenceKV?]] = []
        var todayRows: [PagedSequenceKV] = []
        var cachedRows: [PagedSequenceKV] = []
        for prompt in prompts {
            let a = try makeRow(today)
            let b = try makeRow(cached)
            for (target, seed) in [(a.row, UInt64(1)), (b.row, UInt64(1))] {
                let keys = tensor([1, prompt, kind.headDim], seed: seed)
                let values = tensor([1, prompt, kind.valueHeadDim], seed: seed + 1)
                eval(keys, values)
                target.write(keys: keys, values: values)
            }
            todayStates.append(a.state)
            cachedStates.append(b.state)
            todayRows.append(a.row)
            cachedRows.append(b.row)
        }
        defer {
            for state in todayStates { today.release(state) }
            for state in cachedStates { cached.release(state) }
        }
        let todayGroup = today.pool.group(todayRows[0].groupKey)
        let cachedGroup = cached.pool.group(cachedRows[0].groupKey)
        let writeKeys = tensor([prompts.count, 1, 1, kind.headDim], seed: 21)
        let writeValues = tensor([prompts.count, 1, 1, kind.valueHeadDim], seed: 22)
        eval(writeKeys, writeValues)
        var todaySlots: [Int32] = []
        var cachedSlots: [Int32] = []
        for r in todayRows { todaySlots += try #require(r.reserveNativeWriteSlots(count: 1)) }
        for r in cachedRows { cachedSlots += try #require(r.reserveNativeWriteSlots(count: 1)) }
        #expect(todaySlots == cachedSlots)
        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        PagedSegmentBindingCache.$enabledOverride.withValue(false) {
            PagedBoundRowsTransfer.write(
                group: todayGroup, slots: todaySlots, keys: writeKeys, values: writeValues)
        }
        PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedBoundRowsTransfer.write(
                group: cachedGroup, slots: cachedSlots, keys: writeKeys, values: writeValues)
        }
        eval(todayGroup.writeFence, cachedGroup.writeFence)
        #expect(todayGroup.segments.keys.sorted() == cachedGroup.segments.keys.sorted())
        for index in todayGroup.segments.keys.sorted() {
            #expect(
                bytes(todayGroup.segments[index]!.storage)
                    == bytes(cachedGroup.segments[index]!.storage),
                "segment \(index)")
        }
        var todayReadSlots: [Int32] = []
        var cachedReadSlots: [Int32] = []
        for r in todayRows {
            let range = r.decodeAttendRange
            todayReadSlots += try #require(
                r.nativeGatherSlots(start: range.start, count: range.length))
        }
        for r in cachedRows {
            let range = r.decodeAttendRange
            cachedReadSlots += try #require(
                r.nativeGatherSlots(start: range.start, count: range.length))
        }
        #expect(todayReadSlots == cachedReadSlots)
        let off = PagedSegmentBindingCache.$enabledOverride.withValue(false) {
            PagedBoundRowsTransfer.gather(
                group: todayGroup, slots: todayReadSlots, capacity: todayReadSlots.count + 5)
        }
        let on = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedBoundRowsTransfer.gather(
                group: cachedGroup, slots: cachedReadSlots, capacity: cachedReadSlots.count + 5)
        }
        #expect(bytes(on) == bytes(off), "bound gather bytes")
        let onAgain = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            PagedBoundRowsTransfer.gather(
                group: cachedGroup, slots: cachedReadSlots, capacity: cachedReadSlots.count + 5)
        }
        #expect(bytes(onAgain) == bytes(off), "bound gather cached bytes")
        #expect(PagedSegmentBindingCache.snapshotForTesting().hits > 0)
    }

    @Test func quantizedSelectedGatherMatchesWithCacheForcedOn() throws {
        let quantizedKind = CBv2LayerKind(
            attention: .full, headDim: 64, kvHeads: 2, queryHeads: 24)
        let backend = try PagedKVBackend(
            layerKinds: [quantizedKind],
            config: .init(
                capacityBytes: 64 << 20, dtype: .bfloat16, maxPrefillChunk: 512,
                nominalMaxSequenceLength: 1024, maxBufferLength: 64 << 20,
                segmentSizeBytes: 32 << 10, quantization: .init()))
        let state = try backend.makeSequenceState(
            layerKinds: [quantizedKind], promptLength: 0, maxLength: 1024)
        let row = try #require(state[0] as? PagedSequenceKV)
        defer { backend.release(state) }
        let length = 600
        for start in stride(from: 0, to: length, by: 256) {
            let size = min(256, length - start)
            let keys = tensor([2, size, 64], seed: UInt64(start) + 3)
            let values = tensor([2, size, 64], seed: UInt64(start) + 4)
            eval(keys, values)
            row.write(keys: keys, values: values)
            try backend.pool.writeValidation.check()
            eval([backend.pool.group(row.groupKey).writeFence] + row.nativeRecentEvaluationRoots)
            StreamOrDevice.default.stream.synchronize()
            try backend.pool.finishQuantizedStorageStep()
        }
        let indices = MLXArray([Int32(0), 15, 16, 299, 300, 599, -1])
        PagedSegmentBindingCache.resetForTesting()
        defer { PagedSegmentBindingCache.resetForTesting() }
        let off = PagedSegmentBindingCache.$enabledOverride.withValue(false) {
            row.gatherSelected(indices)
        }
        try backend.pool.finishQuantizedStorageStep()
        let onFirst = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            row.gatherSelected(indices)
        }
        try backend.pool.finishQuantizedStorageStep()
        let onSecond = PagedSegmentBindingCache.$enabledOverride.withValue(true) {
            row.gatherSelected(indices)
        }
        try backend.pool.finishQuantizedStorageStep()
        #expect(bytes(onFirst.keys) == bytes(off.keys), "quantized keys")
        #expect(bytes(onFirst.values) == bytes(off.values), "quantized values")
        #expect(bytes(onSecond.keys) == bytes(off.keys), "quantized cached keys")
        #expect(bytes(onSecond.values) == bytes(off.values), "quantized cached values")
        #expect(PagedSegmentBindingCache.snapshotForTesting().hits > 0)
    }
}
