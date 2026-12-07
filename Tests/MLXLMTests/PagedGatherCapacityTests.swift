import Foundation
import MLX
import MLXFast
import Testing

@testable import MLXLMCommon

/// `PagedGatherCapacity` (`DARKBLOOM_QWEN4_GATHER_CAPACITY`): the shared
/// multirow gather allocated at a stepped capacity keeps the gathered values
/// in its first `total` columns (zeros after), and every row's decode output
/// and pages equal today's exact-size gather and the row decoded alone,
/// across capacity boundaries and a row crossing 1,024 keys; only the Qwen4
/// scope takes it.
@Suite(.serialized)
struct PagedGatherCapacityTests {
    private let headDim = 256
    private let kvHeads = 2
    private let queryHeads = 16
    private var scale: Float { 1.0 / Float(headDim).squareRoot() }

    private var layer: CBv2LayerKind {
        CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads,
            qwen4IndexerCompressRatio: 4)
    }

    /// 256 KiB segments (eight 16-token pages): rows cross several segments.
    private func backend() throws -> PagedKVBackend {
        try PagedKVBackend(
            layerKinds: [layer],
            config: PagedKVPoolConfig(
                capacityBytes: 128 << 20, dtype: .bfloat16, maxPrefillChunk: 256,
                nominalMaxSequenceLength: 2048, segmentSizeBytes: 256 << 10))
    }

    private func input(_ shape: [Int], seed: UInt64) -> MLXArray {
        let x = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        eval(x)
        return x
    }

    private func bits(_ x: MLXArray) -> [UInt32] {
        x.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    private func rows(_ backend: PagedKVBackend, _ prompts: [Int]) throws -> [PagedSequenceKV] {
        try prompts.map {
            try #require(
                backend.makeSequenceState(layerKinds: [layer], promptLength: $0, maxLength: 2048)[0]
                    as? PagedSequenceKV)
        }
    }

    private func prefill(
        _ cache: PagedLayerCache, _ rows: [PagedSequenceKV], _ prompts: [Int], seed: UInt64
    ) {
        for (index, prompt) in prompts.enumerated() {
            let q = input([1, queryHeads, prompt, headDim], seed: seed + UInt64(index))
            let k = input([1, kvHeads, prompt, headDim], seed: seed + 100 + UInt64(index))
            let v = input([1, kvHeads, prompt, headDim], seed: seed + 200 + UInt64(index))
            cache.setRows([rows[index]])
            eval(cache.updateAndAttend(queries: q, keys: k, values: v, scale: scale, sinks: nil))
            eval(cache.innerState())
        }
    }

    /// The stepped gather against the exact one over the same slots: the
    /// same values in the first `total` columns, zeros after them.
    @Test func steppedGatherKeepsTheExactColumns() throws {
        let prompts = [300, 17, 129, 700]
        let backend = try backend()
        let owned = try rows(backend, prompts)
        defer { for row in owned { backend.release([row]) } }
        prefill(backend.makeLayerCaches()[0], owned, prompts, seed: 10)
        let group = backend.pool.group(owned[0].groupKey)
        var slots: [Int32] = []
        for (index, row) in owned.enumerated() {
            let rowSlots = try #require(row.nativeGatherSlots(start: 0, count: prompts[index]))
            slots += rowSlots
        }
        let total = slots.count
        let exact = PagedSegmentTransfers.gatherCombined(group: group, slots: slots)
        for capacity in [total, total + 1, 1152, 2048] {
            let stepped = PagedSegmentTransfers.gatherCombined(
                group: group, slots: slots, capacity: capacity)
            eval(exact, stepped)
            #expect(stepped.shape == [2, 1, kvHeads, capacity, headDim])
            #expect(
                bits(stepped[0..., 0..., 0..., 0 ..< total, 0...]) == bits(exact), "\(capacity)")
            if capacity > total {
                let padding = stepped[0..., 0..., 0..., total ..< capacity, 0...]
                #expect(bits(padding).allSatisfy { $0 == 0 }, "padding at \(capacity)")
            }
        }
        // A capacity below the slot count keeps the exact size.
        let small = PagedSegmentTransfers.gatherCombined(
            group: group, slots: slots, capacity: total - 1)
        #expect(small.shape == exact.shape)
    }

    /// Decode steps of several rows through the shared transfers inside the
    /// Qwen4 scope with a 64-key step (the capacity grows several times; one
    /// row crosses 1,024 keys, so the rows move from the one-launch rows SDPA
    /// to the per-row views mid-test), against the exact-size gather and the
    /// rows decoded alone: the same outputs and pages.
    @Test func steppedStepsMatchTheExactGatherAndRowsAlone() throws {
        let prompts = [1019, 400, 300, 60]
        let steps = 24
        let stepped = try backend()
        let exact = try backend()
        let alone = try backend()
        let steppedRows = try rows(stepped, prompts)
        let exactRows = try rows(exact, prompts)
        let aloneRows = try rows(alone, prompts)
        defer {
            for row in steppedRows { stepped.release([row]) }
            for row in exactRows { exact.release([row]) }
            for row in aloneRows { alone.release([row]) }
        }
        let steppedCache = stepped.makeLayerCaches()[0]
        let exactCache = exact.makeLayerCaches()[0]
        let aloneCache = alone.makeLayerCaches()[0]
        prefill(steppedCache, steppedRows, prompts, seed: 30)
        prefill(exactCache, exactRows, prompts, seed: 30)
        prefill(aloneCache, aloneRows, prompts, seed: 30)
        for step in 0 ..< steps {
            let count = prompts.count
            let q = input([count, queryHeads, 1, headDim], seed: UInt64(5000 + step))
            let k = input([count, kvHeads, 1, headDim], seed: UInt64(6000 + step))
            let v = input([count, kvHeads, 1, headDim], seed: UInt64(7000 + step))
            steppedCache.setRows(steppedRows)
            let together = PagedGatherCapacity.$enabledOverride.withValue(true) {
                PagedGatherCapacity.$stepOverride.withValue(64) {
                    PagedGatherCapacity.$qwen4Scope.withValue(true) {
                        steppedCache.updateAndAttend(
                            queries: q, keys: k, values: v, scale: scale, sinks: nil)
                    }
                }
            }
            eval(together)
            eval(steppedCache.innerState())
            exactCache.setRows(exactRows)
            let today = PagedGatherCapacity.$enabledOverride.withValue(false) {
                PagedGatherCapacity.$qwen4Scope.withValue(true) {
                    exactCache.updateAndAttend(
                        queries: q, keys: k, values: v, scale: scale, sinks: nil)
                }
            }
            eval(today)
            eval(exactCache.innerState())
            for row in 0 ..< count {
                let r = row ..< row + 1
                aloneCache.setRows([aloneRows[row]])
                let one = aloneCache.updateAndAttend(
                    queries: q[r], keys: k[r], values: v[r], scale: scale, sinks: nil)
                eval(one)
                eval(aloneCache.innerState())
                #expect(bits(together[r]) == bits(one), "stepped step=\(step) row=\(row)")
                #expect(bits(today[r]) == bits(one), "exact step=\(step) row=\(row)")
            }
        }
        #expect(steppedCache.sharedGatherCapacityForTesting == steps)
        #expect(exactCache.sharedGatherCapacityForTesting == 0)
        for (steppedRow, aloneRow) in zip(steppedRows, aloneRows) {
            #expect(steppedRow.absoluteOffset == aloneRow.absoluteOffset)
            let a = steppedRow.gatherRange(start: 0, count: steppedRow.absoluteOffset)
            let b = aloneRow.gatherRange(start: 0, count: aloneRow.absoluteOffset)
            eval(a.keys, a.values, b.keys, b.values)
            #expect(bits(a.keys) == bits(b.keys))
            #expect(bits(a.values) == bits(b.values))
        }
    }

    /// MTP cohort verify windows (rectangular, serialized per column) inside
    /// the scope: every column of every row equals the row's window verified
    /// alone.
    @Test func steppedVerifyWindowsMatchWindowsAlone() throws {
        let prompts = [59, 200, 31]
        let width = 5
        let stepped = try backend()
        let alone = try backend()
        let steppedRows = try rows(stepped, prompts)
        let aloneRows = try rows(alone, prompts)
        defer {
            for row in steppedRows { stepped.release([row]) }
            for row in aloneRows { alone.release([row]) }
        }
        let steppedCache = stepped.makeLayerCaches()[0]
        let aloneCache = alone.makeLayerCaches()[0]
        prefill(steppedCache, steppedRows, prompts, seed: 50)
        prefill(aloneCache, aloneRows, prompts, seed: 50)
        steppedCache.mtpSerializesRectangularAttention = true
        aloneCache.mtpSerializesRectangularAttention = true
        for round in 0 ..< 3 {
            let count = prompts.count
            let q = input([count, queryHeads, width, headDim], seed: UInt64(8000 + round))
            let k = input([count, kvHeads, width, headDim], seed: UInt64(8100 + round))
            let v = input([count, kvHeads, width, headDim], seed: UInt64(8200 + round))
            steppedCache.setRows(steppedRows)
            let together = PagedGatherCapacity.$enabledOverride.withValue(true) {
                PagedGatherCapacity.$stepOverride.withValue(64) {
                    PagedGatherCapacity.$qwen4Scope.withValue(true) {
                        steppedCache.updateAndAttend(
                            queries: q, keys: k, values: v, scale: scale, sinks: nil)
                    }
                }
            }
            eval(together)
            eval(steppedCache.innerState())
            for row in 0 ..< count {
                let r = row ..< row + 1
                aloneCache.setRows([aloneRows[row]])
                let one = aloneCache.updateAndAttend(
                    queries: q[r], keys: k[r], values: v[r], scale: scale, sinks: nil)
                eval(one)
                eval(aloneCache.innerState())
                #expect(bits(together[r]) == bits(one), "round=\(round) row=\(row)")
            }
        }
        #expect(steppedCache.sharedGatherCapacityForTesting == 3)
        #expect(aloneCache.sharedGatherCapacityForTesting == 0)
    }

    @Test func switchScopeAndRounding() {
        #expect(PagedGatherCapacity.environmentKey == "DARKBLOOM_QWEN4_GATHER_CAPACITY")
        #expect(PagedGatherCapacity.enabled(environment: [:]))
        for value in ["0", "false", "no", "off", " OFF "] {
            #expect(
                !PagedGatherCapacity.enabled(environment: [
                    PagedGatherCapacity.environmentKey: value
                ]))
        }
        // Outside the Qwen4 scope: the exact size, switch on or off.
        #expect(!PagedGatherCapacity.qwen4Scope)
        PagedGatherCapacity.$enabledOverride.withValue(true) {
            #expect(PagedGatherCapacity.capacity(forTotal: 1000) == nil)
        }
        PagedGatherCapacity.$qwen4Scope.withValue(true) {
            PagedGatherCapacity.$enabledOverride.withValue(false) {
                #expect(PagedGatherCapacity.capacity(forTotal: 1000) == nil)
            }
            PagedGatherCapacity.$enabledOverride.withValue(true) {
                #expect(PagedGatherCapacity.capacity(forTotal: 0) == nil)
                PagedGatherCapacity.$stepOverride.withValue(1024) {
                    #expect(PagedGatherCapacity.capacity(forTotal: 1) == 1024)
                    #expect(PagedGatherCapacity.capacity(forTotal: 1024) == 1024)
                    #expect(PagedGatherCapacity.capacity(forTotal: 1025) == 2048)
                    #expect(PagedGatherCapacity.capacity(forTotal: 12_001) == 12_288)
                }
            }
        }
    }
}
