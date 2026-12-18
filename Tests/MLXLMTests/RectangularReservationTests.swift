import MLX
import Testing

@_spi(Benchmarking) @testable import MLXLMCommon

@Suite(.serialized)
struct RectangularReservationTests {
    @Test func rectangularShadowReferences() throws {
        let group = PagedKVGroupKey(kvHeads: 1, headDim: 64)
        let source = PagedKVPageHandle(group: group, page: 1, generation: 1)
        let other = PagedKVPageHandle(group: group, page: 2, generation: 1)
        for references in [2, 3] {
            var plan = PagedSequenceKV.RectangularCopyPlan()
            let first = try plan.needsCopy(source, references: references)
            let second = try plan.needsCopy(source, references: references)
            #expect(first)
            #expect(second == (references == 3))
            #expect(plan.copies == references - 1)
            let independent = try plan.needsCopy(other, references: 2)
            #expect(independent)
            #expect(plan.copies == references)
        }
    }

    enum Route: CaseIterable { case serial, batched, columnsAsRows }

    @Test(arguments: Route.allCases, [false, true])
    func sharedPageRollbackAndRetry(route: Route, retained: Bool) throws {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                pageSize: 16, capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512, segmentSizeBytes: 16384))
        let pool = backend.pool
        pool.memoryAdmission = AdmissionV2(
            layerKinds: [kind], bytesCapacity: 64 << 20, config: .init(watermarkFraction: 0))
        let a = try backend.makeSequenceState(layerKinds: [kind], promptLength: 3, maxLength: 16)
        defer { backend.release(a) }
        let first = try #require(a[0] as? PagedSequenceKV)
        let prefix = MLXArray.ones([1, 3, 64], dtype: .float32)
        first.write(keys: prefix, values: prefix)
        var snapshot: PagedImmutableSnapshot? = try first.immutableSnapshot(through: 3)
        defer { snapshot = nil }
        let b = try backend.makeSequenceState(layerKinds: [kind], promptLength: 3, maxLength: 16)
        defer { backend.release(b) }
        let last = try #require(b[0] as? PagedSequenceKV)
        try last.adoptImmutableSnapshot(try #require(snapshot))
        if !retained { snapshot = nil }
        let group = pool.group(first.groupKey)
        let original = first.table
        let free = retained ? 2 : 1
        try #require(group.freeList.count == free)
        let cache = backend.makeLayerCaches()[0]
        cache.setRows([first, last])
        cache.mtpSerializesRectangularAttention = true
        cache.mtpBatchesRectangularAttention = route == .batched
        cache.mtpBatchesRectangularColumnsAsRows = route == .columnsAsRows
        let q = MLXArray.ones([2, 2, 2, 64], dtype: .float32)
        let k = MLXArray.ones([2, 1, 2, 64], dtype: .float32)
        let offsets = cache.positionOffsets
        let fence = group.writeFence
        cache.beforeRectangularReservationForTesting = { index in
            if index == 1 {
                #expect(group.freeList.count == free - 1)
                throw PagedImmutableSnapshotError.stale
            }
        }
        let failed = cache.updateAndAttend(queries: q, keys: k, values: k, scale: 0.125, sinks: nil)
        #expect(failed === q && pool.writeValidation.isFaulted)
        #expect(first.absoluteOffset == 3 && last.absoluteOffset == 3)
        #expect(first.table == original && last.table == original)
        #expect(group.freeList.count == free)
        #expect(group.writeFence === fence)
        #expect(cache.positionOffsets === offsets)
        #expect(cache.mtpBatchedAttentionCalls == 0 && cache.mtpColumnsAsRowsCalls == 0)
        pool.writeValidation.clearAfterRetirement()
        cache.beforeRectangularReservationForTesting = nil
        let out = cache.updateAndAttend(queries: q, keys: k, values: k, scale: 0.125, sinks: nil)
        try pool.writeValidation.check()
        eval(out)
        #expect(first.absoluteOffset == 5 && last.absoluteOffset == 5)
        #expect(first.table != last.table && first.table != original)
        #expect((last.table != original) == retained)
        #expect(group.freeList.isEmpty)
        if route == .batched { #expect(cache.mtpBatchedAttentionCalls == 2) }
        if route == .columnsAsRows { #expect(cache.mtpColumnsAsRowsCalls == 1) }
        withExtendedLifetime(snapshot) {}
    }
}
