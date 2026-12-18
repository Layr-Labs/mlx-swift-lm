import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Mixed prefill page lifetime", .serialized)
struct CBv2MixedPrefillPageTests {
    private let pageBytes = 2 * 16 * 64 * 2
    private var kind: CBv2LayerKind {
        .init(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
    }
    private func nativeFixture() throws -> (PagedKVBackend, AdmissionV2) {
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 100 * pageBytes, dtype: .bfloat16, maxPrefillChunk: 64,
                nominalMaxSequenceLength: 2048, maxBufferLength: 1 << 20,
                segmentSizeBytes: 9 * pageBytes))
        let admission = AdmissionV2(
            layerKinds: [kind],
            bytesCapacity: 2 * (try Memory.allocationFootprintUpperBound(byteCount: 5 * pageBytes)),
            config: .init(watermarkFraction: 0, elementBytes: 2), residency: backend.kvResidency)
        backend.pool.bindAdmission(admission)
        return (backend, admission)
    }

    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1",
            "Run the allocator check alone"))
    func cancelledQSASliceReleasesStorageAndReusesPagesWithoutVerify() throws {
        try checkLifetime(indexV2: true)
        try checkLifetime(indexV2: false)
    }

    private func checkLifetime(indexV2: Bool) throws {
        let (backend, admission) = try nativeFixture()
        let scheduler = SchedulerV2(config: .init())
        let request = CBv2SchedFixtures.request(
            prompt: Array(repeating: 7, count: 16), maxTokens: 8)
        let cache = try #require(backend.makeLayerCaches().first)
        weak var storage: MLXArray?
        var pages: [Int32] = []
        for pass in 0 ..< 3 {
            if pass != 2 { try scheduler.enqueue(request) }
            scheduler.mixedPrefillLayers = pass == 1 ? 0 : 2
            _ = scheduler.plan()
            let rec = try #require(scheduler.record(for: request.id))
            let neighborID = CBv2RequestID(UInt64.max)
            try admission.reserve(id: neighborID, additionalTokens: 16)
            let neighbor = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 1, maxLength: 16)
            try admission.reserve(id: request.id, additionalTokens: 32)
            let state = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 16, maxLength: 32)
            let row = try #require(state[0] as? PagedSequenceKV)
            do {
                cache.setRows([try #require(neighbor[0])])
                let token = MLXArray.ones([1, 1, 1, 64], dtype: .bfloat16)
                let decoded = cache.updateAndAttend(
                    queries: MLXArray.ones([1, 2, 1, 64], dtype: .bfloat16),
                    keys: token, values: token, scale: 0.125, sinks: nil)
                var roots = cache.innerState()
                roots.append(decoded)
                cache.setRows([row])
                cache.configureQwen4Cache(
                    .init(
                        modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                        environment: indexV2 ? [:] : [Qwen4CachePolicy.indexFlag: "0"]))
                #expect(cache.qwen4IndexCapacityV2 == indexV2)
                let keys = MLXArray.ones([1, 1, 16, 64], dtype: .bfloat16) * (pass + 1)
                _ = cache.updateKVAndAdvanceOffsets(keys: keys, values: keys)
                let sidecar = keys.reshaped([1, 16, 64]) + 1
                let positions = MLXArray(0 ..< 16).reshaped([1, 16]) + pass
                let pooled = sidecar[0..., 0 ..< 4, 0...] + 1
                cache.qwen4IndexKeys = sidecar
                cache.qwen4IndexPositionIds = positions
                cache.qwen4PooledIndexKeys = pooled
                let ordinary = cache.innerState()
                let fence = backend.pool.group(row.groupKey).writeFence
                #expect(!roots.contains { $0 === fence })
                let slice = CBv2PrefillLayerSlice(width: 16)
                // Use the small page fixture as a synthetic suspended cell only on opt-in passes.
                if scheduler.mixedPrefillLayers > 0 { rec.prefillSlice = slice }
                let seed = MLXArray([Int32(7)]) + 1
                slice.pending = (seed, seed, seed)
                if rec.prefillSlice != nil {
                    slice.appendSubmissionRoots(
                        (seed, seed, seed), recurrent: [], caches: [cache], to: &roots)
                    #expect(roots.contains { $0 === fence })
                } else {
                    roots += ordinary
                }
                for root in [sidecar, positions, pooled] {
                    #expect(ordinary.contains { $0 === root } == indexV2)
                    if rec.prefillSlice != nil { #expect(roots.filter { $0 === root }.count == 1) }
                }
                asyncEval(roots)
                #expect(decoded[0, 0, 0, 0].item(Float.self) == 1)
                StreamOrDevice.default.stream.synchronize()
            }
            #expect(!row.table.isEmpty)
            if pass == 0 { pages = row.table } else { #expect(row.table == pages) }
            storage = backend.pool.group(row.groupKey).segments.values.first?.storage
            #expect(storage != nil)
            if pass == 1 {
                #expect(rec.prefillSlice == nil)
                #expect(scheduler.requeueOnCapacity(request.id))
                #expect(rec.numComputedTokens == 0 && rec.preemptionCount == 1)
            } else {
                let cursor = try #require(rec.prefillSlice)
                #expect(!scheduler.requeueOnCapacity(request.id))
                #expect(rec.prefillSlice === cursor && rec.preemptionCount == (pass == 0 ? 0 : 1))
                #expect(scheduler.record(for: request.id) === rec && row.table == pages)
                scheduler.requestCancel(request.id)
                scheduler.finish(id: request.id, reason: .cancelled)
            }
            #expect(rec.prefillSlice == nil)
            cache.setRows([])
            admission.releaseAll(id: neighborID)
            backend.release(neighbor)
            admission.releaseAll(id: request.id)
            let before = Memory.activeMemory
            let physical = backend.bytesWired
            backend.release(state)
            #expect(physical > 0 && Memory.activeMemory <= before - physical)
            #expect(storage == nil && backend.bytesWired == 0 && admission.bytesReserved == 0)
        }
    }
}
